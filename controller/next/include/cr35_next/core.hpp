#pragma once

#include "cr35/controller/safety_supervisor.hpp"
#include <cstdint>
#include <memory>

namespace cr35::next {
using controller::Clock;
using controller::JointLimits;
using controller::Joints;
using controller::JointState;
using controller::RuckigSample;
using controller::SafetySupervisor;
using Sample = RuckigSample;
constexpr int window = 100;
constexpr int horizon = 1600;
using Pose7 = std::array<double, 7>; // m, xyzw
struct Model {
  std::array<Pose7, 7> chain;
  JointLimits bounds;
  Pose7 goal;
};
struct Action {
  std::uint64_t sequence;
  Clock::time_point observed, issued;
  Joints normalized;
};
enum class Status : int {
  ok,
  duplicate,
  out_of_order,
  expired,
  invalid,
  tracking_error,
  wrong_version,
  busy,
  empty,
  wrong_state,
  planning_failed,
  holding,
  fault
};
enum class Phase : int { tracking, positioning, braking };
enum class Verdict : int { accept, veto };
struct Proposal {
  std::uint64_t sequence{};
  Clock::time_point observed{}, issued{}, received{};
  Sample initial{};
  std::array<Sample, window> track{};
  std::array<Sample, horizon> stop{}, final{}, backup{};
  int stop_size{}, final_size{}, backup_size{};
  Phase backup_phase{Phase::braking};
  std::array<double, 26> diagnostics{};
  bool continuing{};
};
struct Block {
  std::uint64_t sequence{};
  std::uint64_t action_sequence{};
  Clock::time_point observed{}, issued{}, received{}, approved{};
  Sample initial{};
  Phase phase{};
  int count{};
  std::array<Sample, window> samples{};
  bool terminal_end{};
};

// One planning owner. preview() computes candidate motion, resolve() applies
// the external geometry verdict. The returned view is valid until the next
// preview.
class Planner {
public:
  explicit Planner(const Model &);
  ~Planner();
  Planner(const Planner &) = delete;
  Planner &operator=(const Planner &) = delete;
  Status preview(const Action &, const JointState &measurement,
                 const Sample &reference, Clock::time_point received);
  const Proposal *pending() const noexcept;
  Status resolve(std::uint64_t, Verdict, const Sample &latest_reference,
                 Clock::time_point now, Block &);
  // Independent stop from the current reference, including nonzero
  // acceleration.
  int brake(const Sample &, std::array<Sample, horizon> &) const;
  Status brake_block(std::uint64_t sequence, const Sample &latest_reference,
                     Clock::time_point observed, Clock::time_point now,
                     Block &) const;

private:
  struct Data;
  std::unique_ptr<Data> data_;
};

// Single-owner consumer, fixed storage. Never calls the planner, geometry or
// Python.
class Cursor {
public:
  Cursor(JointLimits bounds, Sample start);
  Status activate(const Block &, Clock::time_point now) noexcept;
  Status tick(const JointState &, Clock::time_point now, Sample &out) noexcept;
  Status rearm_for_emergency_stop(const Sample &latest) noexcept;
  const Sample &reference() const noexcept { return reference_; }
  int remaining() const noexcept { return block_.count - index_; }

private:
  SafetySupervisor checker_;
  Sample reference_;
  Block block_{};
  int index_{};
  bool fault_{};
  std::optional<Clock::time_point> last_;
  Clock::time_point activated_{};
};
} // namespace cr35::next
