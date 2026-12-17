#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>

#include "cr35/controller/joint_target.hpp"

namespace cr35::controller {

static_assert(std::atomic<double>::is_always_lock_free,
              "Realtime target mailbox requires lock-free double atomics");
static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
              "Realtime target mailbox requires lock-free 64-bit atomics");

// Single producer, single consumer mailbox. The producer publishes a complete
// target. The realtime callback only performs bounded atomic loads and stores.
class LatestTargetMailbox {
 public:
  void publish(const JointTarget &target) noexcept {
    const std::uint64_t current = version_.load(std::memory_order_relaxed);
    version_.store(current + 1, std::memory_order_seq_cst);  // write in progress
    std::atomic_thread_fence(std::memory_order_release);

    sequence_.store(target.sequence, std::memory_order_relaxed);
    issued_at_ns_.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            target.issued_at.time_since_epoch()).count(),
        std::memory_order_relaxed);
    for (std::size_t joint = 0; joint < target.position_rad.size(); ++joint) {
      position_rad_[joint].store(target.position_rad[joint],
                                 std::memory_order_relaxed);
    }

    version_.store(current + 2, std::memory_order_release);  // snapshot ready
  }

  bool tryReadLatest(JointTarget &target) const noexcept {
    const std::uint64_t before = version_.load(std::memory_order_acquire);
    if (before == 0 || (before & 1U) != 0U) {
      return false;
    }

    JointTarget snapshot;
    snapshot.sequence = sequence_.load(std::memory_order_relaxed);
    const auto issued_at_ns = issued_at_ns_.load(std::memory_order_relaxed);
    snapshot.issued_at = Clock::time_point(std::chrono::nanoseconds(issued_at_ns));
    for (std::size_t joint = 0; joint < snapshot.position_rad.size(); ++joint) {
      snapshot.position_rad[joint] =
          position_rad_[joint].load(std::memory_order_relaxed);
    }

    std::atomic_thread_fence(std::memory_order_acq_rel);
    const std::uint64_t after = version_.load(std::memory_order_acquire);
    if (before != after || (after & 1U) != 0U) {
      return false;
    }

    target = snapshot;
    return true;
  }

 private:
  std::atomic<std::uint64_t> version_{0};
  std::atomic<std::uint64_t> sequence_{0};
  std::atomic<std::int64_t> issued_at_ns_{0};
  std::array<std::atomic<double>, 6> position_rad_{};
};

}  // namespace cr35::controller
