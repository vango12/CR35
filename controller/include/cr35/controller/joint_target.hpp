#pragma once

#include <array>
#include <chrono>
#include <cstdint>

namespace cr35::controller {

using Clock = std::chrono::steady_clock;
using Joints = std::array<double, 6>;

struct JointTarget {
  std::uint64_t sequence{};
  Clock::time_point issued_at{};
  std::array<double, 6> position_rad{};
};

struct JointLimits {
  std::array<double, 6> lower_rad{};
  std::array<double, 6> upper_rad{};
};

struct JointState {
  Clock::time_point received_at{};
  std::array<double, 6> position_rad{};
  std::array<double, 6> velocity_rad_s{};
  bool valid{};
  std::uint64_t sequence{};  // local SDK receive sequence, not a robot source sequence
};

}  // namespace cr35::controller
