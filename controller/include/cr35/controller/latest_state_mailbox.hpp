#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>

#include "cr35/controller/joint_target.hpp"

namespace cr35::controller {

struct StateSnapshot {
  std::uint64_t sequence{};
  Clock::time_point received_at{};
  Joints position_rad{};
  Joints velocity_rad_s{};
  Joints acceleration_rad_s2{};
  bool valid{};
};

class LatestStateMailbox {
 public:
  void publish(const StateSnapshot &s) noexcept {
    const auto v = version_.load(std::memory_order_relaxed);
    version_.store(v + 1, std::memory_order_seq_cst);
    sequence_.store(s.sequence, std::memory_order_relaxed);
    received_ns_.store(std::chrono::duration_cast<std::chrono::nanoseconds>(s.received_at.time_since_epoch()).count(), std::memory_order_relaxed);
    for (std::size_t i=0;i<6;++i) {
      q_[i].store(s.position_rad[i],std::memory_order_relaxed);
      dq_[i].store(s.velocity_rad_s[i],std::memory_order_relaxed);
      ddq_[i].store(s.acceleration_rad_s2[i],std::memory_order_relaxed);
    }
    valid_.store(s.valid,std::memory_order_relaxed);
    version_.store(v+2,std::memory_order_release);
  }
  bool read(StateSnapshot &s) const noexcept {
    const auto before=version_.load(std::memory_order_acquire);
    if (!before || (before&1U)) return false;
    StateSnapshot x;
    x.sequence=sequence_.load(std::memory_order_relaxed);
    x.received_at=Clock::time_point(std::chrono::nanoseconds(received_ns_.load(std::memory_order_relaxed)));
    for(std::size_t i=0;i<6;++i){x.position_rad[i]=q_[i].load(std::memory_order_relaxed);x.velocity_rad_s[i]=dq_[i].load(std::memory_order_relaxed);x.acceleration_rad_s2[i]=ddq_[i].load(std::memory_order_relaxed);}
    x.valid=valid_.load(std::memory_order_relaxed);
    if(version_.load(std::memory_order_acquire)!=before)return false;
    s=x;return true;
  }
 private:
  static_assert(std::atomic<double>::is_always_lock_free);
  std::atomic<std::uint64_t> version_{0},sequence_{0};
  std::atomic<std::int64_t> received_ns_{0};
  std::array<std::atomic<double>,6> q_{},dq_{},ddq_{};
  std::atomic_bool valid_{false};
};
}
