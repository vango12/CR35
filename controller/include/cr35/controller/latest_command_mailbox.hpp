#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>

#include "cr35/controller/joint_target.hpp"

namespace cr35::controller {

struct CommandSnapshot {
  std::uint64_t sequence{};
  Clock::time_point published_at{};
  Joints position_rad{};
  bool finished{};
  bool valid{};
};

// Single producer (control worker), single consumer (SDK callback).
// The callback uses bounded lock-free atomic accesses only.
class LatestCommandMailbox {
 public:
  void publish(const CommandSnapshot &snapshot) noexcept {
    const auto current = version_.load(std::memory_order_relaxed);
    version_.store(current + 1, std::memory_order_seq_cst);
    sequence_.store(snapshot.sequence, std::memory_order_relaxed);
    published_ns_.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            snapshot.published_at.time_since_epoch()).count(),
                        std::memory_order_relaxed);
    for (std::size_t i = 0; i < snapshot.position_rad.size(); ++i)
      position_[i].store(snapshot.position_rad[i], std::memory_order_relaxed);
    flags_.store((snapshot.finished ? 1U : 0U) | (snapshot.valid ? 2U : 0U),
                 std::memory_order_relaxed);
    version_.store(current + 2, std::memory_order_release);
  }

  bool read(CommandSnapshot &snapshot) const noexcept {
    const auto before = version_.load(std::memory_order_acquire);
    if (!before || (before & 1U)) return false;
    CommandSnapshot copy;
    copy.sequence = sequence_.load(std::memory_order_relaxed);
    copy.published_at = Clock::time_point(std::chrono::nanoseconds(
        published_ns_.load(std::memory_order_relaxed)));
    for (std::size_t i = 0; i < copy.position_rad.size(); ++i)
      copy.position_rad[i] = position_[i].load(std::memory_order_relaxed);
    const auto flags = flags_.load(std::memory_order_relaxed);
    copy.finished = (flags & 1U) != 0;
    copy.valid = (flags & 2U) != 0;
    if (version_.load(std::memory_order_acquire) != before) return false;
    snapshot = copy;
    return true;
  }

 private:
  static_assert(std::atomic<double>::is_always_lock_free);
  static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
  std::atomic<std::uint64_t> version_{0}, sequence_{0};
  std::atomic<std::int64_t> published_ns_{0};
  std::array<std::atomic<double>, 6> position_{};
  std::atomic<std::uint64_t> flags_{0};
};

}  // namespace cr35::controller
