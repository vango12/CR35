#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "cr35/controller/joint_target.hpp"

namespace cr35::controller {

struct DsacPolicyContract {
  std::string policy_id;
  std::string robot_model;
  std::string action_mode;
  std::string action_unit;
  std::size_t observation_dimension{};
  std::size_t action_dimension{};
  std::array<double, 6> action_low{};
  std::array<double, 6> action_high{};
  std::array<double, 6> action_scale_rad{};
};

class DsacJointDeltaAdapter {
 public:
  explicit DsacJointDeltaAdapter(DsacPolicyContract contract);

  JointTarget to_joint_target(std::uint64_t sequence,
                              Clock::time_point received_at,
                              const std::array<double, 6> &measured_position_rad,
                              const std::array<double, 6> &action) const;

  const DsacPolicyContract &contract() const noexcept { return contract_; }

 private:
  DsacPolicyContract contract_;
};

}  // namespace cr35::controller
