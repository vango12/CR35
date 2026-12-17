// Python harness ABI for the offline, ideal-plant comparison only.
// One session per episode. All pointer dimensions are enforced in motion.py.
#include "cr35_next/core.hpp"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace {
using namespace cr35::next;
using namespace std::chrono_literals;

Joints six(const double *v) {
  Joints result;
  std::copy_n(v, 6, result.data());
  return result;
}
void serialize(const Sample &s, double *y) {
  for (const auto *row : {&s.position_rad, &s.velocity_rad_s,
                          &s.acceleration_rad_s2, &s.jerk_rad_s3})
    y = std::copy(row->begin(), row->end(), y);
}

struct Session {
  Planner planner;
  Cursor cursor;
  Block block{};
  Clock::time_point time{};
  explicit Session(const Model &m, const Sample &initial)
      : planner(m), cursor(m.bounds, initial) {}
};
} // namespace

#define API extern "C" __declspec(dllexport)
API void *next_create(const double *chain, const double *bounds,
                      const double *goal, const double *initial) noexcept {
  if (!chain || !bounds || !goal || !initial)
    return nullptr;
  try {
    Model m{};
    for (int i = 0; i < 7; ++i)
      std::copy_n(chain + 7 * i, 7, m.chain[i].data());
    m.bounds = {six(bounds), six(bounds + 6)};
    std::copy_n(goal, 7, m.goal.data());
    return new Session(m,
                       {six(initial), six(initial + 6), six(initial + 12), {}});
  } catch (...) {
    return nullptr;
  }
}
API void next_destroy(Session *session) noexcept { delete session; }

API int next_preview(Session *s, std::uint64_t seq, const double *ref,
                     const double *feedback, const double *action, double *diag,
                     double *final, double *brake, int *info) noexcept {
  if (!s || !ref || !feedback || !action || !diag || !final || !brake || !info)
    return -1;
  try {
    const auto now = s->time;
    Sample start{six(ref), six(ref + 6), six(ref + 12), {}};
    JointState measured{now, six(feedback), six(feedback + 6), true};
    const auto status =
        s->planner.preview({seq, now, now, six(action)}, measured, start, now);
    if (status != Status::ok)
      return int(status);
    const Proposal &p = *s->planner.pending();
    std::copy(p.diagnostics.begin(), p.diagnostics.end(), diag);
    for (int i = 0; i < p.final_size; ++i)
      serialize(p.final[i], final + 24 * i);
    for (int i = 0; i < p.stop_size; ++i)
      serialize(p.stop[i], brake + 24 * i);
    info[0] = p.final_size;
    info[1] = p.stop_size;
    info[2] = p.continuing;
    info[3] = p.backup_size;
    for (int i = 0; i < p.backup_size; ++i)
      serialize(p.backup[i], final + 1600 * 24 + i * 24);
    return 0;
  } catch (...) {
    return -2;
  }
}

// Task-2 asynchronous preview. The reference is the scheduled state at the
// next block boundary, while feedback is the latest measurement used to anchor
// the DSAC delta. No cursor is advanced by this planning-side call.
API int next_preview_v2(Session *s, std::uint64_t seq, std::int64_t observed_ns,
                        std::int64_t issued_ns, std::int64_t received_ns,
                        std::int64_t feedback_ns, const double *ref,
                        const double *feedback, const double *action,
                        double *track, double *final, double *brake,
                        double *diag, int *info) noexcept {
  if (!s || !seq || !ref || !feedback || !action || !track || !final ||
      !brake || !diag || !info || observed_ns > issued_ns ||
      issued_ns > received_ns || feedback_ns > received_ns)
    return -1;
  try {
    s->time = Clock::time_point(std::chrono::nanoseconds(received_ns));
    Sample start{six(ref), six(ref + 6), six(ref + 12), {}};
    JointState measured{Clock::time_point(std::chrono::nanoseconds(feedback_ns)),
                        six(feedback), six(feedback + 6), true};
    auto status = s->planner.preview(
        {seq, Clock::time_point(std::chrono::nanoseconds(observed_ns)),
         Clock::time_point(std::chrono::nanoseconds(issued_ns)), six(action)},
        measured, start, s->time);
    if (status != Status::ok)
      return int(status);
    const Proposal &p = *s->planner.pending();
    for (int i = 0; i < window; ++i)
      serialize(p.track[i], track + 24 * i);
    for (int i = 0; i < p.final_size; ++i)
      serialize(p.final[i], final + 24 * i);
    for (int i = 0; i < p.stop_size; ++i)
      serialize(p.stop[i], brake + 24 * i);
    std::copy(p.diagnostics.begin(), p.diagnostics.end(), diag);
    info[0] = p.final_size;
    info[1] = p.stop_size;
    info[2] = p.continuing;
    info[3] = p.backup_size;
    info[4] = int(p.backup_phase);
    return 0;
  } catch (...) {
    return -2;
  }
}

// Resolve only creates an immutable proposal block. The independent 1 kHz
// consumer performs the final live-state and expiry checks before activation.
API int next_resolve_v2(Session *s, std::uint64_t seq, int veto,
                        std::int64_t now_ns, const double *latest_ref,
                        double *batch, int *info) noexcept {
  if (!s || !seq || veto < 0 || veto > 1 || !latest_ref || !batch || !info)
    return -1;
  try {
    s->time = Clock::time_point(std::chrono::nanoseconds(now_ns));
    Sample current{six(latest_ref), six(latest_ref + 6), six(latest_ref + 12),
                   {}};
    Block block{};
    auto status = s->planner.resolve(seq, veto ? Verdict::veto : Verdict::accept,
                                     current, s->time, block);
    if (status != Status::ok)
      return 100 + int(status);
    info[0] = block.count;
    info[1] = int(block.phase);
    info[2] = block.terminal_end;
    for (int i = 0; i < block.count; ++i)
      serialize(block.samples[i], batch + 24 * i);
    return 0;
  } catch (...) {
    return -2;
  }
}

API int next_resolve(Session *s, std::uint64_t seq, int veto,
                     const double *latest_ref, double *batch,
                     int *info) noexcept {
  if (!s || !latest_ref || !batch || !info || veto < 0 || veto > 1)
    return -1;
  try {
    Sample current{
        six(latest_ref), six(latest_ref + 6), six(latest_ref + 12), {}};
    auto status =
        s->planner.resolve(seq, veto ? Verdict::veto : Verdict::accept, current,
                           s->time, s->block);
    if (status != Status::ok)
      return 100 + int(status);
    status = s->cursor.activate(s->block, s->time);
    if (status != Status::ok)
      return 200 + int(status);
    info[0] = s->block.count;
    info[1] = int(s->block.phase);
    info[2] = s->block.terminal_end;
    for (int i = 0; i < s->block.count; ++i)
      serialize(s->block.samples[i], batch + 24 * i);
    return 0;
  } catch (...) {
    return -2;
  }
}
// Explicit, repeatable 100 ms brake blocks for a missing or invalid planner
// result. Every block is anchored at the caller's latest reference state.
API int next_brake(Session *s, std::uint64_t seq, const double *latest_ref,
                   double *batch) noexcept {
  if (!s || !seq || !latest_ref || !batch)
    return -1;
  try {
    Sample current{
        six(latest_ref), six(latest_ref + 6), six(latest_ref + 12), {}};
    const auto status =
        s->planner.brake_block(seq, current, s->time, s->time, s->block);
    if (status != Status::ok)
      return int(status);
    const auto active = s->cursor.activate(s->block, s->time);
    if (active != Status::ok)
      return 200 + int(active);
    for (int i = 0; i < s->block.count; ++i)
      serialize(s->block.samples[i], batch + 24 * i);
    return 0;
  } catch (...) {
    return -2;
  }
}

API int next_brake_from(Session *s, const double *state, double *out,
                        int *count) noexcept {
  if (!s || !state || !out || !count)
    return -1;
  try {
    Sample initial{six(state), six(state + 6), six(state + 12), {}};
    std::array<Sample, horizon> trajectory{};
    *count = s->planner.brake(initial, trajectory);
    if (*count <= 0 || *count > horizon)
      return -2;
    for (int i = 0; i < *count; ++i)
      serialize(trajectory[i], out + 24 * i);
    return 0;
  } catch (...) {
    return -3;
  }
}

// One bounded step. No integration, search or geometry here.
API int next_tick(Session *s, const double *feedback, double *out) noexcept {
  if (!s || !feedback || !out)
    return -1;
  Sample y{};
  const auto status = s->cursor.tick(
      {s->time, six(feedback), six(feedback + 6), true}, s->time, y);
  if (status != Status::ok)
    return int(status);
  serialize(y, out);
  s->time += 1ms;
  return 0;
}
