#pragma once
#include "cr35_next/core.hpp"
#include <cstddef>
#include <cstdint>

namespace cr35::next {
#ifdef CR35_NEXT_BUILD
#define CR35_NEXT_API __declspec(dllexport)
#else
#define CR35_NEXT_API __declspec(dllimport)
#endif
constexpr int safe_window=100;
// Offline Task-2 input freshness budget requested for long-tail evaluation.
constexpr std::int64_t input_ttl_ns=1000000000LL;
struct SafeFrame {
  std::uint64_t plan_seq{},feedback_seq{},action_seq{},human_seq{};
  std::int64_t feedback_ns{},human_ns{},observed_ns{},issued_ns{},approved_ns{},expires_ns{};
  std::uint64_t verdict{},phase{},count{},terminal_end{},backup_phase{},reason{};
  double start[18]{};
  double block[safe_window*24]{};
  std::uint64_t backup_count{};
  double backup[horizon*24]{};
};
static_assert(sizeof(SafeFrame)%8==0);
static_assert(sizeof(SafeFrame)==326680,"Task-2 protocol v2 ABI changed");
static_assert(offsetof(SafeFrame,start)==128,"Task-2 v2 start offset changed");
static_assert(offsetof(SafeFrame,block)==272,"Task-2 v2 block offset changed");
extern "C" {
CR35_NEXT_API void* next_safe_open(const char*,int,int) noexcept;
CR35_NEXT_API void next_safe_close(void*) noexcept;
CR35_NEXT_API int next_safe_publish(void*,const SafeFrame*) noexcept;
CR35_NEXT_API int next_safe_read(void*,std::uint64_t,SafeFrame*) noexcept;
CR35_NEXT_API int next_safe_peek(void*,std::uint64_t,std::uint64_t*) noexcept;
}
#undef CR35_NEXT_API
}
