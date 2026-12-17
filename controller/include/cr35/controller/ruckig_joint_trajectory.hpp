#pragma once

#include <array>
#include <cstddef>

#include <ruckig/ruckig.hpp>

#include "cr35/controller/joint_target.hpp"

namespace cr35::controller {

struct RuckigLimits {
  std::array<double, 6> max_velocity_rad_s{};
  std::array<double, 6> max_acceleration_rad_s2{};
  std::array<double, 6> max_jerk_rad_s3{};
};

struct RuckigSample {
  std::array<double, 6> position_rad{};
  std::array<double, 6> velocity_rad_s{};
  std::array<double, 6> acceleration_rad_s2{};
  std::array<double, 6> jerk_rad_s3{};
};

class RuckigJointTrajectory {
 public:
  explicit RuckigJointTrajectory(RuckigLimits limits);

  // Initializes from measured state and generates one 1 ms output sample.
  bool update(const JointState &measured, const JointTarget *target,
              std::array<double, 6> &position_out);

  bool update(const JointState &measured, const JointTarget *target,
              RuckigSample &sample_out);

  void reset() noexcept;
  bool brake(const JointState &measured, RuckigSample &sample_out);
  const RuckigLimits &limits() const noexcept { return limits_; }
  bool replanned() const noexcept { return output_.new_calculation; }
  bool finished() const noexcept { return finished_; }
  bool within_limits(const JointLimits &limits);

  bool initialized() const noexcept { return initialized_; }
  const char *last_error() const noexcept { return last_error_; }

 private:
  bool advance(const JointState &, const JointTarget *, bool braking, RuckigSample &);
  static constexpr double kControlPeriodSeconds = 0.001;
  ruckig::Ruckig<6> ruckig_;
  ruckig::InputParameter<6> input_;
  ruckig::OutputParameter<6> output_;
  RuckigLimits limits_;
  bool initialized_{false};
  bool finished_{false};
  const char *last_error_{"none"};
};

}  // namespace cr35::controller
