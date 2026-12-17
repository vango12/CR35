#include "cr35/controller/shared_control.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cr35::controller {
namespace {
template <class Values>
bool finite(const Values &values) {
  return std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); });
}
}

SharedControl::SharedControl(const std::string &session, const DsacJointDeltaAdapter &adapter,
                             std::chrono::milliseconds human_timeout, bool create)
    : adapter_(adapter), human_timeout_(human_timeout) {
  if (human_timeout.count() <= 0) throw std::invalid_argument("human timeout");
  const auto &contract = adapter.contract();
  if (contract.observation_dimension != 95) throw std::invalid_argument("expected v5 observations");
  for (std::size_t i = 0; i < 6; ++i) {
    if (contract.action_low[i] != -1 || contract.action_high[i] != 1 ||
        std::abs(contract.action_scale_rad[i] - .03) > 1e-8) throw std::invalid_argument("v5 scaling");
  }
  action_map_ = cr35_open(session.c_str(), static_cast<int>(Channel::action), create, false);
  human_map_ = cr35_open(session.c_str(), static_cast<int>(Channel::human), create, false);
  robot_map_ = cr35_open(session.c_str(), static_cast<int>(Channel::robot), create, true);
  if (!action_map_ || !robot_map_ || !human_map_) {
    close();
    throw std::runtime_error("cannot open all three CR35 channels");
  }
}
void SharedControl::close() noexcept {
  cr35_close(action_map_);
  cr35_close(human_map_);
  cr35_close(robot_map_);
}
SharedControl::~SharedControl() { close(); }

bool SharedControl::receive(const Joints &measured, JointTarget &out) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (brake_) return false;
  HumanFrame h;
  if (cr35_read(human_map_, &h, sizeof h) == 1 && h.sequence > human_.sequence) {
    if (h.time_ns < human_.time_ns || h.valid != 1 || !finite(h.xyz_m) || !finite(h.velocity_m_s))
      brake_ = true;
    human_ = h;
  }
  ActionFrame a;
  const bool fresh = cr35_read(action_map_, &a, sizeof a) == 1 && a.sequence > action_sequence_;
  const auto now = cr35_now_ns();
  const auto timeout_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(human_timeout_).count();
  if (!human_.sequence && !action_sequence_) return false;
  if (!human_.sequence || !human_.time_ns || human_.time_ns > now ||
      now - human_.time_ns >= static_cast<std::uint64_t>(timeout_ns)) brake_ = true;
  if (fresh && !brake_) {
    if (a.valid != 1 || !a.time_ns || a.time_ns > now || !finite(a.normalized) ||
        std::any_of(a.normalized.begin(), a.normalized.end(), [](double x) { return std::abs(x) > 1; })) {
      brake_ = true;
      return false;
    }
    const auto issued = Clock::time_point(std::chrono::nanoseconds(a.time_ns));
    if (action_sequence_ && issued < target_.issued_at) {
      brake_ = true;
      return false;
    }
    target_ = adapter_.to_joint_target(a.sequence, issued, measured, a.normalized);
    action_sequence_ = a.sequence;
  }
  if (!action_sequence_ || brake_) return false;
  out = target_;
  return true;
}

void SharedControl::publish(const JointState &state, const Joints &acceleration, Phase phase) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(state.received_at.time_since_epoch());
  const bool valid = phase != Phase::fault && state.valid && finite(state.position_rad) &&
                     finite(state.velocity_rad_s) && finite(acceleration);
  const RobotFrame frame{++robot_sequence_, static_cast<std::uint64_t>(ns.count()),
                         state.position_rad, state.velocity_rad_s, acceleration,
                         static_cast<std::uint64_t>(phase), action_sequence_, valid};
  if (cr35_write(robot_map_, &frame, sizeof frame) != 1) brake_ = true;
}
}  // namespace cr35::controller
