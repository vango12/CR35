#include "cr35/controller/ruckig_joint_trajectory.hpp"

#include <cmath>
#include <stdexcept>

namespace cr35::controller {

RuckigJointTrajectory::RuckigJointTrajectory(RuckigLimits limits)
    : ruckig_(kControlPeriodSeconds), input_(), output_(), limits_(limits) {
  for (std::size_t joint = 0; joint < 6; ++joint) {
    if (!std::isfinite(limits_.max_velocity_rad_s[joint]) ||
        !std::isfinite(limits_.max_acceleration_rad_s2[joint]) ||
        !std::isfinite(limits_.max_jerk_rad_s3[joint]) ||
        limits_.max_velocity_rad_s[joint] <= 0.0 ||
        limits_.max_acceleration_rad_s2[joint] <= 0.0 ||
        limits_.max_jerk_rad_s3[joint] <= 0.0) {
      throw std::invalid_argument("Ruckig limits must be finite and positive");
    }
  }
  input_.max_velocity = limits_.max_velocity_rad_s;
  input_.max_acceleration = limits_.max_acceleration_rad_s2;
  input_.max_jerk = limits_.max_jerk_rad_s3;
  input_.duration_discretization = ruckig::DurationDiscretization::Discrete;
}

bool RuckigJointTrajectory::update(const JointState &measured,
                                   const JointTarget *target,
                                   std::array<double, 6> &position_out) {
  RuckigSample sample;
  if (!update(measured, target, sample)) {
    return false;
  }
  position_out = sample.position_rad;
  return true;
}

bool RuckigJointTrajectory::update(const JointState &measured,
                                   const JointTarget *target,
                                   RuckigSample &sample_out) {
  return advance(measured, target, false, sample_out);
}

void RuckigJointTrajectory::reset() noexcept {
  ruckig_.reset();
  finished_ = false;
  initialized_ = false;
  last_error_ = "none";
}

bool RuckigJointTrajectory::brake(const JointState &measured, RuckigSample &sample) {
  return advance(measured, nullptr, true, sample);
}

bool RuckigJointTrajectory::within_limits(const JointLimits &limits) {
  const auto bounds = output_.trajectory.get_position_extrema();
  for (std::size_t i = 0; i < bounds.size(); ++i) {
    if (!std::isfinite(bounds[i].min) || !std::isfinite(bounds[i].max) ||
        bounds[i].min < limits.lower_rad[i] || bounds[i].max > limits.upper_rad[i])
      return false;
  }
  return true;
}

bool RuckigJointTrajectory::advance(const JointState &measured, const JointTarget *target,
                                    bool braking, RuckigSample &sample_out) {
  if (!measured.valid) {
    last_error_ = "measured_state_invalid";
    return false;
  }
  for (std::size_t joint = 0; joint < 6; ++joint) {
    if (!std::isfinite(measured.position_rad[joint]) ||
        !std::isfinite(measured.velocity_rad_s[joint])) {
      last_error_ = "measured_state_non_finite";
      return false;
    }
  }

  if (!initialized_) {
    input_.current_position = measured.position_rad;
    input_.current_velocity = measured.velocity_rad_s;
    input_.current_acceleration = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    input_.target_position = measured.position_rad;
    input_.target_velocity = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    input_.target_acceleration = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    initialized_ = true;
  }

  input_.control_interface = braking ? ruckig::ControlInterface::Velocity
                                     : ruckig::ControlInterface::Position;
  input_.synchronization = braking ? ruckig::Synchronization::None
                                    : ruckig::Synchronization::Time;
  if (target != nullptr) {
    for (double value : target->position_rad) {
      if (!std::isfinite(value)) {
        last_error_ = "target_non_finite";
        return false;
      }
    }
    input_.target_position = target->position_rad;
    input_.target_velocity = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    input_.target_acceleration = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  }

  // Ruckig advances its internal reference state. The measured state is used
  // to detect invalid feedback, while the output state is used for continuity.
  const auto result = ruckig_.update(input_, output_);
  finished_ = result == ruckig::Result::Finished;
  if (result < 0) {
    last_error_ = "ruckig_update_failed";
    return false;
  }

  for (std::size_t joint = 0; joint < 6; ++joint) {
    sample_out.position_rad[joint] = output_.new_position[joint];
    sample_out.velocity_rad_s[joint] = output_.new_velocity[joint];
    sample_out.acceleration_rad_s2[joint] = output_.new_acceleration[joint];
    sample_out.jerk_rad_s3[joint] = output_.new_jerk[joint];
  }
  output_.pass_to_input(input_);
  last_error_ = "none";
  return true;
}

}  // namespace cr35::controller
