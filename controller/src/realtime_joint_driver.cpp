#include "cr35/controller/realtime_joint_driver.hpp"
#include "cr35/controller/latest_command_mailbox.hpp"
#include "cr35/controller/latest_state_mailbox.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace cr35::controller {
namespace {
constexpr auto kCommandSnapshotTimeout = std::chrono::milliseconds(50);
}

void RealtimeJointPositionDriver::run(
    rokae::xMateRobot &robot, const SafetySupervisor &supervisor,
    LatestTargetMailbox &mailbox, const std::atomic_bool &stop_requested,
    RuckigJointTrajectory &trajectory) {
  run(robot, supervisor, [&mailbox](JointTarget &target) {
    return mailbox.tryReadLatest(target);
  }, stop_requested, trajectory);
}

void RealtimeJointPositionDriver::run(
    rokae::xMateRobot &robot, const SafetySupervisor &supervisor,
    LatestTargetReader read_latest_target, const std::atomic_bool &stop_requested,
    RuckigJointTrajectory &trajectory) {
  run_session(robot, supervisor, std::move(read_latest_target), nullptr, stop_requested, trajectory);
}

void RealtimeJointPositionDriver::run(
    rokae::xMateRobot &robot, const SafetySupervisor &supervisor, SharedControl &channels,
    const std::atomic_bool &stop_requested, RuckigJointTrajectory &trajectory) {
  run_session(robot, supervisor, {}, &channels, stop_requested, trajectory);
}

void RealtimeJointPositionDriver::run_session(
    rokae::xMateRobot &robot, const SafetySupervisor &supervisor, LatestTargetReader read_latest_target,
    SharedControl *channels, const std::atomic_bool &stop_requested, RuckigJointTrajectory &trajectory) {
  using namespace std::chrono_literals;
  using namespace rokae::RtSupportedFields;
  if (!channels && !read_latest_target) throw std::invalid_argument("missing target reader");
  if (stop_requested.load()) return;

  error_code error;
  const auto info = robot.robotInfo(error);
  if (error || info.joint_num != 6 || info.type.find("CR35-35") == std::string::npos)
    throw std::runtime_error("verify the connected CR35-35 model and axis count");
  std::array<double[2], 6> limits{};
  if (!robot.getSoftLimit(limits, error) || error)
    throw std::runtime_error("enabled controller soft limits required");
  for (std::size_t i = 0; i < 6; ++i) {
    if (!std::isfinite(limits[i][0]) || !std::isfinite(limits[i][1]) ||
        supervisor.config().joints.lower_rad[i] < limits[i][0] ||
        supervisor.config().joints.upper_rad[i] > limits[i][1])
      throw std::runtime_error("configured joint range exceeds controller soft limits");
  }
  if (robot.operationState(error) != rokae::OperationState::idle || error)
    throw std::runtime_error("robot must be idle before starting the session");
  if (robot.operateMode(error) != rokae::OperateMode::automatic || error)
    throw std::runtime_error("automatic mode has not been confirmed");
  if (robot.powerState(error) != rokae::PowerState::on || error)
    throw std::runtime_error("drive power has not been confirmed");
  Joints fallback = robot.jointPos(error);
  if (error) throw std::system_error(error, "initial joint read");
  JointState initial{Clock::now(), fallback, {}, true};
  if (!supervisor.check_feedback(initial, initial.received_at, nullptr).empty())
    throw std::runtime_error("invalid initial robot position");
  JointTarget initial_target{};
  if (channels) {
    // The planner needs a state before it can issue the first action. Poll only before RT.
    const auto deadline = Clock::now() + supervisor.config().target_timeout;
    while (true) {
      if (stop_requested.load()) return;
      initial.position_rad = robot.jointPos(error);
      if (error) throw std::system_error(error, "waiting for planner");
      initial.velocity_rad_s = robot.jointVel(error);
      if (error) throw std::system_error(error, "initial joint velocity");
      initial.received_at = Clock::now();
      if (!supervisor.check_feedback(initial, initial.received_at, nullptr).empty())
        throw std::runtime_error("invalid waiting state");
      channels->publish(initial, {}, Phase::waiting);
      if (channels->receive(initial.position_rad, initial_target)) break;
      if (channels->should_brake() || Clock::now() >= deadline)
        throw std::runtime_error("no fresh action and human state before startup");
      std::this_thread::sleep_for(5ms);
    }
    fallback = initial.position_rad;
  } else if (!read_latest_target(initial_target)) {
    throw std::runtime_error("no initial target");
  }
  if (!supervisor.validate(initial_target, initial, Clock::now()).accepted)
    throw std::runtime_error("invalid initial target or robot position");

  struct Session {
    rokae::xMateRobot &robot;
    std::shared_ptr<rokae::RtMotionControlCobot<6>> rt;
    bool moving = false;
    ~Session() {
      if (moving) {
        try { rt->stopMove(); } catch (...) { /* Preserve the original SDK failure. */ }
      }
      robot.stopReceiveRobotState();
      error_code ignored;
      robot.setMotionControlMode(rokae::MotionControlMode::Idle, ignored);
    }
  };
  robot.setMotionControlMode(rokae::MotionControlMode::RtCommand, error);
  if (error) throw std::system_error(error, "select RtCommand");
  Session session{robot};
  session.rt = robot.getRtMotionController().lock();
  if (!session.rt) throw std::runtime_error("missing realtime controller");
  robot.startReceiveRobotState(10ms, {jointPos_m, jointVel_m, jointAcc_m});
  JointControlCycle cycle(supervisor, trajectory);
  LatestCommandMailbox command_mailbox;
  LatestStateMailbox state_mailbox;
  std::atomic_bool worker_finished{false};
  std::atomic_bool worker_failed{false};
  std::atomic_bool worker_stop{false};
  std::atomic_bool receiver_stop{false};
  std::atomic<int> current_phase{static_cast<int>(Phase::tracking)};
  std::string_view failure;
  bool completed = false;
  std::uint64_t command_sequence = 0;
  command_mailbox.publish({command_sequence, Clock::now(), fallback, false, true});

  std::thread state_receiver([&] {
    std::uint64_t state_sequence = 0;
    try {
      while (!receiver_stop.load(std::memory_order_acquire)) {
        if (robot.updateRobotState(50ms) == 0) {
          worker_failed.store(true, std::memory_order_release);
          receiver_stop.store(true, std::memory_order_release);
          break;
        }
        StateSnapshot snapshot;
        snapshot.sequence = ++state_sequence;
        snapshot.received_at = Clock::now();
        snapshot.valid = robot.getStateData(jointPos_m, snapshot.position_rad) == 0 &&
                         robot.getStateData(jointVel_m, snapshot.velocity_rad_s) == 0 &&
                         robot.getStateData(jointAcc_m, snapshot.acceleration_rad_s2) == 0 &&
                         std::all_of(snapshot.position_rad.begin(), snapshot.position_rad.end(), [](double x){return std::isfinite(x);}) &&
                         std::all_of(snapshot.velocity_rad_s.begin(), snapshot.velocity_rad_s.end(), [](double x){return std::isfinite(x);}) &&
                         std::all_of(snapshot.acceleration_rad_s2.begin(), snapshot.acceleration_rad_s2.end(), [](double x){return std::isfinite(x);});
        state_mailbox.publish(snapshot);
        if (channels) {
          JointState state{snapshot.received_at, snapshot.position_rad, snapshot.velocity_rad_s, snapshot.valid, snapshot.sequence};
          channels->publish(state, snapshot.acceleration_rad_s2, static_cast<Phase>(current_phase.load(std::memory_order_acquire)));
        }
      }
    } catch (...) {
      worker_failed.store(true, std::memory_order_release);
    }
  });

  // The control worker advances the 1 ms trajectory independently of the
  // 10 ms-ish SDK feedback arrival cadence, consuming the latest state snapshot.
  std::thread control_worker([&] {
    try {
      auto next_tick = Clock::now();
      bool first = true;
      while (!worker_stop.load(std::memory_order_acquire)) {
        next_tick += 1ms;
        if (worker_failed.load(std::memory_order_acquire)) {
          failure = "robot_state_receiver_failed";
          command_mailbox.publish({++command_sequence, Clock::now(), fallback, true, false});
          break;
        }
        StateSnapshot snapshot;
        if (!state_mailbox.read(snapshot) || !snapshot.sequence) {
          std::this_thread::sleep_until(next_tick);
          continue;
        }
        JointState measured{snapshot.received_at, snapshot.position_rad, snapshot.velocity_rad_s,
                            snapshot.valid, snapshot.sequence};
        if (first && measured.valid) {
          for (std::size_t i = 0; i < 6; ++i) {
            if (!std::isfinite(measured.position_rad[i]) ||
                std::abs(measured.position_rad[i] - fallback[i]) >
                    supervisor.config().max_tracking_error_rad[i]) measured.valid = false;
          }
          if (measured.valid && supervisor.check_feedback(measured, Clock::now(), nullptr).empty())
            fallback = measured.position_rad;
        }
        JointTarget target;
        bool available = measured.valid && (channels ? channels->receive(measured.position_rad, target)
                                                     : read_latest_target(target));
        if (first && !available) {
          target = initial_target;
          available = true;
        }
        first = false;
        const auto result = cycle.tick(measured, available ? &target : nullptr, Clock::now(),
                                       stop_requested.load(std::memory_order_acquire) ||
                                           (channels && channels->should_brake()));
        current_phase.store(static_cast<int>(result.phase), std::memory_order_release);
        if (result.phase == Phase::fault) {
          failure = result.reason;
          worker_failed.store(true, std::memory_order_release);
        } else {
          fallback = result.sample.position_rad;
          completed = result.phase == Phase::stopped;
        }
        command_mailbox.publish({++command_sequence, Clock::now(), fallback,
                                 completed || !failure.empty(), measured.valid});
        if (completed || !failure.empty()) break;
        std::this_thread::sleep_until(next_tick);
        if (Clock::now() - next_tick > 5ms) {
          failure = "control_cycle_deadline_missed";
          worker_failed.store(true, std::memory_order_release);
          command_mailbox.publish({++command_sequence, Clock::now(), fallback, true, false});
          break;
        }
      }
    } catch (...) {
      failure = "exception in asynchronous control worker";
      worker_failed.store(true, std::memory_order_release);
      command_mailbox.publish({++command_sequence, Clock::now(), fallback, true, false});
      current_phase.store(static_cast<int>(Phase::fault), std::memory_order_release);
    }
    worker_finished.store(true, std::memory_order_release);
  });

  // The SDK callback only reads a pre-published command snapshot.
  CommandSnapshot callback_snapshot{command_sequence, Clock::now(), fallback, false, true};
  std::function<rokae::JointPosition()> callback = [&]() {
    rokae::JointPosition command(6);
    CommandSnapshot latest;
    if (command_mailbox.read(latest)) callback_snapshot = latest;
    std::copy(callback_snapshot.position_rad.begin(), callback_snapshot.position_rad.end(),
              command.joints.begin());
    if (!callback_snapshot.valid ||
        Clock::now() - callback_snapshot.published_at > kCommandSnapshotTimeout) {
      worker_failed.store(true, std::memory_order_release);
      command.setFinished();
      return command;
    }
    if (callback_snapshot.finished || worker_finished.load(std::memory_order_acquire) ||
        worker_failed.load(std::memory_order_acquire)) command.setFinished();
    return command;
  };

  session.rt->setControlLoop(callback, 0, false);
  try {
    if (stop_requested.load()) {
      worker_stop.store(true, std::memory_order_release);
      receiver_stop.store(true, std::memory_order_release);
      control_worker.join();
      state_receiver.join();
      return;
    }
    session.rt->startMove(rokae::RtControllerMode::jointPosition);
    session.moving = true;
    session.rt->startLoop(true);
  } catch (...) {
    worker_stop.store(true, std::memory_order_release);
    if (control_worker.joinable()) control_worker.join();
    receiver_stop.store(true, std::memory_order_release);
    if (state_receiver.joinable()) state_receiver.join();
    throw;
  }
  worker_stop.store(true, std::memory_order_release);
  if (control_worker.joinable()) control_worker.join();
  receiver_stop.store(true, std::memory_order_release);
  if (state_receiver.joinable()) state_receiver.join();
  // setFinished requests an SDK stop. A premature return still needs stopMove.
  if (!completed && failure.empty()) throw std::runtime_error("unexpected end of SDK loop");
  session.moving = false;
  if (!failure.empty()) throw std::runtime_error(std::string(failure));
}

}  // namespace cr35::controller
