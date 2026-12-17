#include "cr35/controller/safety_supervisor.hpp"

#include <cmath>
#include <stdexcept>

namespace cr35::controller {
namespace {
constexpr double dt = 0.001;
constexpr double tolerance = 1e-9;
bool positive(double value) { return std::isfinite(value) && value > 0; }
bool inside(double q, const JointLimits &limits, std::size_t i) {
  return std::isfinite(q) && q >= limits.lower_rad[i] && q <= limits.upper_rad[i];
}
}  // namespace

SafetySupervisor::SafetySupervisor(SupervisionConfig config) : config_(config) {
  if (config.target_timeout.count() <= 0 || config.state_timeout.count() <= 0)
    throw std::invalid_argument("timeouts must be positive");
  for (std::size_t i = 0; i < 6; ++i) {
    if (!std::isfinite(config.joints.lower_rad[i]) ||
        !std::isfinite(config.joints.upper_rad[i]) ||
        config.joints.lower_rad[i] >= config.joints.upper_rad[i] ||
        !positive(config.max_step_rad[i]) || !positive(config.max_tracking_error_rad[i]))
      throw std::invalid_argument("invalid joint limits, step or tracking tolerance");
  }
}

std::string_view SafetySupervisor::check_feedback(const JointState &state, Clock::time_point now,
                                                   const RuckigSample *previous) const {
  if (!state.valid) return "robot_state_invalid";
  if (state.received_at > now || now - state.received_at > config_.state_timeout)
    return "robot_state_stale";
  for (std::size_t i = 0; i < 6; ++i) {
    if (!inside(state.position_rad[i], config_.joints, i) ||
        !std::isfinite(state.velocity_rad_s[i])) return "robot_state_out_of_range";
    if (previous && std::abs(state.position_rad[i] - previous->position_rad[i]) >
                        config_.max_tracking_error_rad[i]) return "tracking_error";
  }
  return {};
}

SafetyDecision SafetySupervisor::validate(const JointTarget &target, const JointState &measured,
                                           Clock::time_point now) const {
  const auto error = check_feedback(measured, now, nullptr);
  if (!error.empty()) return {false, error};
  if (target.issued_at > now) return {false, "target_timestamp_in_future"};
  if (now - target.issued_at >= config_.target_timeout) return {false, "target_stale"};
  for (std::size_t i = 0; i < 6; ++i) {
    if (!inside(target.position_rad[i], config_.joints, i))
      return {false, "target_outside_joint_limits"};
  }
  return {true, "accepted", target.position_rad};
}

std::string_view SafetySupervisor::check_output(const RuckigSample &s, const RuckigSample &prev,
                                               const RuckigLimits &limits) const {
  for (std::size_t i = 0; i < 6; ++i) {
    const double v = s.velocity_rad_s[i], a = s.acceleration_rad_s2[i], j = s.jerk_rad_s3[i];
    if (!inside(s.position_rad[i], config_.joints, i)) return "output_position";
    if (!std::isfinite(v) || !std::isfinite(a) || !std::isfinite(j)) return "output_non_finite";
    const double step = std::abs(s.position_rad[i] - prev.position_rad[i]);
    if (step > config_.max_step_rad[i] + tolerance) return "output_step";
    if (std::abs(v) > limits.max_velocity_rad_s[i] + tolerance ||
        step > limits.max_velocity_rad_s[i] * dt + tolerance) return "output_velocity";
    if (std::abs(a) > limits.max_acceleration_rad_s2[i] + tolerance ||
        std::abs(v - prev.velocity_rad_s[i]) > limits.max_acceleration_rad_s2[i] * dt + tolerance)
      return "output_acceleration";
    if (std::abs(j) > limits.max_jerk_rad_s3[i] + tolerance ||
        std::abs(a - prev.acceleration_rad_s2[i]) > limits.max_jerk_rad_s3[i] * dt + tolerance)
      return "output_jerk";
  }
  return {};
}

JointControlCycle::JointControlCycle(const SafetySupervisor &supervisor, RuckigJointTrajectory &trajectory)
    : supervisor_(supervisor), trajectory_(trajectory) {
  trajectory_.reset();
}

CycleResult JointControlCycle::fault(std::string_view reason) {
  phase_ = Phase::fault;
  reason_ = reason;
  return {phase_, reason_, previous_};
}

CycleResult JointControlCycle::tick(const JointState &measured, const JointTarget *incoming,
                                    Clock::time_point now, bool request_stop) {
  if (phase_ == Phase::fault || phase_ == Phase::stopped) return {phase_, reason_, previous_};
  const bool fresh_feedback = measured.sequence == 0 || measured.sequence != last_feedback_sequence_;
  const auto error = supervisor_.check_feedback(measured, now,
      last_tick_ && fresh_feedback ? &previous_ : nullptr);
  if (!error.empty()) return fault(error);
  if (last_tick_ && (now <= *last_tick_ || now - *last_tick_ > supervisor_.config().state_timeout))
    return fault("cycle_gap");
  if (!last_tick_) {
    previous_.position_rad = measured.position_rad;
    previous_.velocity_rad_s = measured.velocity_rad_s;
  }
  last_tick_ = now;
  if (fresh_feedback) last_feedback_sequence_ = measured.sequence;
  for (std::size_t i = 0; i < 6; ++i)
    if (std::abs(measured.velocity_rad_s[i]) > trajectory_.limits().max_velocity_rad_s[i] + tolerance)
      return fault("measured_velocity");

  // A missed snapshot can reuse a still-valid target. Duplicate packets never refresh its time.
  if (phase_ != Phase::braking) {
    if (request_stop) {
      phase_ = Phase::braking;
      reason_ = "stop_requested";
    } else {
      if (incoming && (!active_ || incoming->sequence > active_->sequence)) {
        if (active_ && incoming->issued_at < active_->issued_at) return fault("timestamp_regression");
        active_ = *incoming;
      }
      if (!active_) {
        phase_ = Phase::braking;
        reason_ = "target_missing";
      } else {
        const auto decision = supervisor_.validate(*active_, measured, now);
        if (!decision.accepted && decision.reason != "target_stale") return fault(decision.reason);
        phase_ = decision.accepted ? Phase::tracking : Phase::braking;
        reason_ = decision.reason;
      }
    }
  }
  RuckigSample sample;
  const bool braking = phase_ == Phase::braking;
  const bool ok = braking ? trajectory_.brake(measured, sample)
                          : trajectory_.update(measured, &*active_, sample);
  if (!ok) return fault(trajectory_.last_error());
  if (trajectory_.replanned() && !trajectory_.within_limits(supervisor_.config().joints))
    return fault("trajectory_position_extrema");
  const auto rejection = supervisor_.check_output(sample, previous_, trajectory_.limits());
  if (!rejection.empty()) return fault(rejection);
  previous_ = sample;
  if (braking && trajectory_.finished()) phase_ = Phase::stopped;
  return {phase_, reason_, sample};
}

}  // namespace cr35::controller
