#pragma once

#include <cstdint>
#include "cr35/controller/joint_target.hpp"

#ifdef CR35_IPC_BUILD
#define CR35_IPC __declspec(dllexport)
#else
#define CR35_IPC __declspec(dllimport)
#endif

namespace cr35::controller {
enum class Channel : int { action, robot, human };
struct ActionFrame {
  std::uint64_t sequence, time_ns;
  Joints normalized;
  std::uint64_t valid;
};
struct RobotFrame {
  std::uint64_t sequence, time_ns;
  Joints position, velocity, acceleration;
  std::uint64_t phase, action_sequence, valid;
};
struct HumanFrame {
  std::uint64_t sequence, time_ns;
  std::array<double, 21> xyz_m, velocity_m_s;
  std::uint64_t valid;
};
static_assert(sizeof(ActionFrame) == 72 && sizeof(RobotFrame) == 184 && sizeof(HumanFrame) == 360);
extern "C" {
CR35_IPC std::uint64_t cr35_now_ns() noexcept;
CR35_IPC void *cr35_open(const char *session, int channel, int create, int writer) noexcept;
CR35_IPC void cr35_close(void *handle) noexcept;
CR35_IPC int cr35_read(void *handle, void *data, int size) noexcept;
CR35_IPC int cr35_write(void *handle, const void *data, int size) noexcept;
}
}  // namespace cr35::controller
