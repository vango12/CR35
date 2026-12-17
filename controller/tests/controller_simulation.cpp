#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "cr35/controller/latest_target_mailbox.hpp"
#include "cr35/controller/latest_command_mailbox.hpp"
#include "cr35/controller/safety_supervisor.hpp"
#include "cr35/controller/realtime_joint_driver.hpp"

using namespace cr35::controller;
using namespace std::chrono_literals;

namespace {
void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
Joints fill(double x) {
  Joints result;
  result.fill(x);
  return result;
}
}

int main() try {
  // Require the linker to resolve the actual SDK adapter without connecting.
  RealtimeJointPositionDriver driver;
  if (std::getenv("CR35_TEST_EARLY_RETURN")) {
    rokae::xMateRobot disconnected;
    std::atomic_bool stop{true};
    LatestTargetMailbox empty;
    RuckigJointTrajectory unused({fill(1),fill(2),fill(10)});
    SafetySupervisor guard({{fill(-3),fill(3)},fill(.001),fill(.003),150ms,50ms});
    driver.run(disconnected,guard,empty,stop,unused);
  }
  const SupervisionConfig cfg{{fill(-3),fill(3)},fill(.001),fill(.003),150ms,50ms};
  const RuckigLimits limits{fill(1),fill(2),fill(10)};
  SafetySupervisor supervisor(cfg);
  RuckigJointTrajectory generator(limits);
  JointControlCycle cycle(supervisor, generator);
  const auto start = Clock::now();
  JointState state{start,fill(1),{},true};
  JointTarget goal{1,start,fill(1.03)};
  LatestTargetMailbox mailbox;
  mailbox.publish(goal);
  JointTarget read;
  require(mailbox.tryReadLatest(read) && read.position_rad == goal.position_rad, "mailbox");
  LatestCommandMailbox command_mailbox;
  const CommandSnapshot command_snapshot{7, start, fill(1.25), false, true};
  command_mailbox.publish(command_snapshot);
  CommandSnapshot command_copy;
  require(command_mailbox.read(command_copy) && command_copy.sequence == 7 &&
              command_copy.position_rad == command_snapshot.position_rad &&
              command_copy.valid && !command_copy.finished,
          "asynchronous command snapshot");
  require(supervisor.validate(goal,state,start).target_rad == goal.position_rad,"goal truncated");
  int replans = 0;
  for (int k = 0; k < 150; ++k) {
    const auto out = cycle.tick(state,k == 49 ? nullptr : &read,state.received_at);
    require(out.phase == Phase::tracking,"premature stop");
    replans += generator.replanned();
    state.position_rad = out.sample.position_rad;
    state.velocity_rad_s = out.sample.velocity_rad_s;
    state.received_at += 1ms;
  }
  std::cout << "replans=" << replans << " v_before_brake=" << state.velocity_rad_s[0] << '\n';
  require(replans == 1,"replanned unchanged goal");
  require(state.velocity_rad_s[0] > 0 && state.position_rad[0] > 1,"no forward motion");
  int braking_ticks = 0;
  for (; braking_ticks < 1500; ++braking_ticks) {
    const auto out = cycle.tick(state,&read,state.received_at);
    require(out.reason == "target_stale","wrong brake reason");
    if (out.phase == Phase::stopped) break;
    require(out.phase == Phase::braking,"expected braking");
    state.position_rad = out.sample.position_rad;
    state.velocity_rad_s = out.sample.velocity_rad_s;
    state.received_at += 1ms;
    read = {2,state.received_at,fill(2)};
  }
  require(braking_ticks > 0 && braking_ticks < 1500,"brake completion");
  require(std::abs(cycle.last_accepted().velocity_rad_s[0]) < 1e-8,"nonzero final velocity");
  require(std::abs(cycle.last_accepted().acceleration_rad_s2[0]) < 1e-8,"nonzero final acceleration");
  require(cycle.tick(state,&read,state.received_at).phase == Phase::stopped,"automatic restart");

  JointControlCycle tracking(supervisor,generator);
  state = {start,fill(1),{},true};
  auto first = tracking.tick(state,&goal,start);
  state.position_rad[2] += .01;
  auto fault = tracking.tick(state,&goal,start+1ms);
  require(fault.phase == Phase::fault && fault.reason == "tracking_error" &&
          fault.sample.position_rad == first.sample.position_rad,"tracking fault fallback");
  state.position_rad = fill(1);
  require(tracking.tick(state,&goal,start+2ms).phase == Phase::fault,"fault not latched");
  require(!supervisor.validate(goal,state,start+51ms).accepted,"old state accepted");
  goal.issued_at = start+1ms;
  require(!supervisor.validate(goal,state,start).accepted,"future target");
  goal.issued_at = start;
  goal.position_rad[3] = 4;
  require(!supervisor.validate(goal,state,start).accepted,"joint limit");
  goal.position_rad[3] = std::numeric_limits<double>::quiet_NaN();
  require(!supervisor.validate(goal,state,start).accepted,"non-finite target");
  RuckigSample s{}, prev{};
  s.position_rad[1] = .002;
  require(supervisor.check_output(s,prev,limits) == "output_step","step");
  s = {}; s.acceleration_rad_s2[5] = .011;
  require(supervisor.check_output(s,prev,limits) == "output_jerk","jerk");
  s = {}; s.velocity_rad_s[0] = .003;
  require(supervisor.check_output(s,prev,limits) == "output_acceleration","acceleration");
  s = {}; s.velocity_rad_s[4] = 2;
  require(supervisor.check_output(s,prev,limits) == "output_velocity","velocity");
  s = {}; s.position_rad[3] = -4;
  require(supervisor.check_output(s,prev,limits) == "output_position","position");
  JointControlCycle overshoot(supervisor, generator);
  state = {start,fill(2.999),fill(.4),true};
  goal = {1,start,fill(2.9)};
  auto edge = overshoot.tick(state,&goal,start);
  require(edge.reason == "trajectory_position_extrema" && edge.phase == Phase::fault,
          "intermediate trajectory overshoot missed");
  JointControlCycle lost(supervisor, generator);
  state = {start,fill(1),{},true};
  goal = {1,start,fill(1.01)};
  first = lost.tick(state,&goal,start);
  state.valid = false;
  fault = lost.tick(state,nullptr,start+1ms);
  require(fault.phase == Phase::fault && fault.sample.position_rad == first.sample.position_rad,
          "lost state generated a zero command");
  JointControlCycle delayed(supervisor,generator);
  state.valid = true;
  delayed.tick(state,&goal,start);
  state.received_at = start + 51ms;
  require(delayed.tick(state,&goal,state.received_at).reason == "cycle_gap", "callback gap");
  std::cout << "PASS complete_goal replans=" << replans << " brake_ticks=" << braking_ticks
            << " tracking_latch state_age output_limits\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
