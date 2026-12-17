#include "cr35/controller/dsac_action_adapter.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace cr35::controller {

DsacJointDeltaAdapter::DsacJointDeltaAdapter(DsacPolicyContract contract)
    : contract_(std::move(contract)) {
  if (contract_.policy_id.empty()) {
    throw std::invalid_argument("policy_id is required");
  }
  if (contract_.robot_model != "CR35-35/2.2C") {
    throw std::invalid_argument(
        "policy robot model must be verified for CR35-35/2.2C before actuation");
  }
  if (contract_.action_mode != "joint_delta") {
    throw std::invalid_argument(
        "only direct six-axis joint_delta policies are accepted; convert other modes with a robot-specific validated kinematic adapter");
  }
  if (contract_.action_unit != "normalized") {
    throw std::invalid_argument("joint delta action_unit must be normalized");
  }
  if (contract_.observation_dimension == 0 || contract_.action_dimension != 6) {
    throw std::invalid_argument("policy dimensions do not match this adapter");
  }
  for (std::size_t joint = 0; joint < contract_.action_low.size(); ++joint) {
    if (!std::isfinite(contract_.action_low[joint]) ||
        !std::isfinite(contract_.action_high[joint]) ||
        contract_.action_low[joint] >= contract_.action_high[joint] ||
        !std::isfinite(contract_.action_scale_rad[joint]) ||
        contract_.action_scale_rad[joint] <= 0.0) {
      throw std::invalid_argument("action bounds must be finite and ordered");
    }
  }
}

JointTarget DsacJointDeltaAdapter::to_joint_target(
    std::uint64_t sequence, Clock::time_point received_at,
    const std::array<double, 6> &measured_position_rad,
    const std::array<double, 6> &action) const {
  JointTarget target;
  target.sequence = sequence;
  target.issued_at = received_at;
  for (std::size_t joint = 0; joint < action.size(); ++joint) {
    if (!std::isfinite(measured_position_rad[joint]) ||
        !std::isfinite(action[joint])) {
      throw std::invalid_argument("policy action or measured state is non-finite");
    }
    if (action[joint] < contract_.action_low[joint] ||
        action[joint] > contract_.action_high[joint]) {
      throw std::out_of_range("policy action is outside checkpoint action bounds");
    }
    target.position_rad[joint] = measured_position_rad[joint] +
                                 action[joint] * contract_.action_scale_rad[joint];
  }
  return target;
}

}  // namespace cr35::controller
