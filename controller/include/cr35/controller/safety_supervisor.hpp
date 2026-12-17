#pragma once

#include <chrono>
#include <optional>
#include <string_view>
#include "cr35/controller/ruckig_joint_trajectory.hpp"

namespace cr35::controller {

struct SafetyDecision {
  bool accepted{};
  std::string_view reason;
  Joints target_rad{};
};

struct SupervisionConfig {
  JointLimits joints;
  Joints max_step_rad;
  Joints max_tracking_error_rad;
  std::chrono::milliseconds target_timeout;
  std::chrono::milliseconds state_timeout;
};

class SafetySupervisor {
 public:
  explicit SafetySupervisor(SupervisionConfig config);
  SafetyDecision validate(const JointTarget &, const JointState &, Clock::time_point) const;
  std::string_view check_feedback(const JointState &, Clock::time_point,
                                  const RuckigSample *previous) const;
  std::string_view check_output(const RuckigSample &, const RuckigSample &previous,
                                const RuckigLimits &) const;
  const SupervisionConfig &config() const noexcept { return config_; }

 private:
  SupervisionConfig config_;
};

enum class Phase : int { waiting, tracking, braking, stopped, fault };

struct CycleResult {
  Phase phase;
  std::string_view reason;
  RuckigSample sample;
  bool terminal() const { return phase == Phase::fault || phase == Phase::stopped; }
};

// One instance per session. Only the servo thread mutates it.
class JointControlCycle {
 public:
  JointControlCycle(const SafetySupervisor &supervisor, RuckigJointTrajectory &trajectory);
  CycleResult tick(const JointState &measured, const JointTarget *incoming,
                   Clock::time_point now, bool request_stop = false);
  const RuckigSample &last_accepted() const noexcept { return previous_; }

 private:
  CycleResult fault(std::string_view reason);
  const SafetySupervisor &supervisor_;
  RuckigJointTrajectory &trajectory_;
  std::optional<JointTarget> active_;
  std::optional<Clock::time_point> last_tick_;
  std::uint64_t last_feedback_sequence_{};
  RuckigSample previous_{};
  Phase phase_{Phase::waiting};
  std::string_view reason_{"waiting"};
};

}  // namespace cr35::controller
