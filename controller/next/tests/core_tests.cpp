#include "cr35_next/core.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace cr35::next;
using namespace std::chrono_literals;
namespace {
int checks = 0;
void check(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
  ++checks;
  std::cout << "PASS " << what << "\n";
}
Model model() {
  Model m{};
  for (auto &p : m.chain)
    p[6] = 1.;
  m.goal = {1., 0., 0., 0., 0., 0., 1.};
  m.bounds.lower_rad.fill(-3.);
  m.bounds.upper_rad.fill(3.);
  return m;
}
JointState feedback(const Sample &s, Clock::time_point t) {
  return {t, s.position_rad, s.velocity_rad_s, true};
}
} // namespace
int main() try {
  const auto m = model();
  Planner p(m);
  const auto t = Clock::time_point{} + 1s;
  Sample x{}, y{};
  Action a{10, t - 2ms, t - 1ms, {1., -.2, .4, -.5, .9, 0.}};
  auto measure = feedback(x, t);
  measure.position_rad[0] = .002;
  check(p.preview(a, measure, x, t) == Status::ok, "valid action");
  const auto *prep = p.pending();
  check(prep && prep->diagnostics[8] == .032 && prep->diagnostics[14] == .15,
        "reception anchor and velocity scale");
  auto copy = a;
  copy.normalized.fill(.5);
  copy.issued = t + 1ms;
  check(p.preview(copy, feedback(x, t + 1ms), x, t + 1ms) ==
                Status::duplicate &&
            p.pending()->issued == a.issued &&
            p.pending()->diagnostics[8] == .032,
        "duplicate cannot move target or refresh age");
  copy.sequence = 9;
  check(p.preview(copy, measure, x, t + 1ms) == Status::out_of_order,
        "old sequence");
  Block b{};
  check(p.resolve(11, Verdict::accept, x, t, b) == Status::wrong_version,
        "mismatched verdict");
  check(p.resolve(10, Verdict::accept, x, t, b) == Status::ok && b.count == 100,
        "approved prefix");
  check(p.resolve(10, Verdict::accept, x, t, b) == Status::wrong_version,
        "cannot approve twice");
  Cursor c(m.bounds, x);
  check(c.activate(b, t) == Status::ok, "activate approved prefix");
  check(c.activate(b, t) == Status::wrong_version, "no duplicate activation");
  bool identical = true;
  for (int k = 0; k < 100; ++k) {
    auto now = t + k * 1ms;
    auto status = c.tick(feedback(x, now), now, y);
    const auto &s = b.samples[k];
    identical &= status == Status::ok && y.position_rad == s.position_rad &&
                 y.velocity_rad_s == s.velocity_rad_s &&
                 y.acceleration_rad_s2 == s.acceleration_rad_s2 &&
                 y.jerk_rad_s3 == s.jerk_rad_s3;
    x = y;
  }
  check(identical, "100 ticks equal approved batch");
  check(c.tick(feedback(x, t + 100ms), t + 100ms, y) == Status::empty,
        "no extrapolation after prefix");
  Block running{};
  running.sequence = 1;
  running.observed = running.issued = running.received = running.approved = t;
  running.initial = Sample{};
  running.count = 100;
  for (auto &sample : running.samples)
    sample = Sample{};
  Cursor interrupted(m.bounds, Sample{});
  std::array<Sample, horizon> interrupted_stop{};
  check(interrupted.activate(running, t) == Status::ok &&
            interrupted.tick(feedback(Sample{}, t), t, y) == Status::ok &&
            interrupted.tick(feedback(Sample{}, t + 6ms), t + 6ms, y) ==
                Status::expired &&
            interrupted.rearm_for_emergency_stop(Sample{}) == Status::ok &&
            p.brake(Sample{}, interrupted_stop) > 0,
        "active feedback gap latches and requires validated stop rearm");
  Block delayed = b;
  delayed.sequence = 2;
  delayed.received = t + 100ms;
  delayed.approved = t + 100ms;
  Cursor delayed_cursor(m.bounds, Sample{});
  check(delayed_cursor.activate(delayed, t + 100ms) == Status::ok,
        "fresh approval activates before deadline");
  Sample delayed_state{};
  bool delayed_block_ok = true;
  for (int k = 0; k < 100; ++k) {
    auto now = t + 100ms + k * 1ms;
    auto status = delayed_cursor.tick(feedback(delayed_state, now), now, y);
    delayed_block_ok &= status == Status::ok;
    delayed_state = y;
  }
  check(delayed_block_ok,
        "activated block completes after action freshness deadline");
  check(p.preview(a, feedback(x, t + 100ms), x, t + 100ms) == Status::duplicate,
        "consumed packet cannot be reused");
  auto t2 = t + 100ms;
  a.sequence = 11;
  a.observed = t2;
  a.issued = t2;
  a.normalized[0] = -1.;
  check(p.preview(a, feedback(x, t2), x, t2) == Status::ok,
        "reverse in motion");
  const auto reverse_diag = p.pending()->diagnostics;
  check(p.resolve(11, Verdict::accept, x, t2, b) == Status::ok &&
            reverse_diag[8] < x.position_rad[0] && reverse_diag[14] < 0.,
        "reverse command changes local target and velocity");
  check(c.activate(b, t2) == Status::ok,
        "reverse starts at previous reference");
  auto wrong = feedback(x, t2);
  wrong.position_rad[2] += .02;
  check(c.tick(wrong, t2, y) == Status::tracking_error &&
            c.tick(feedback(x, t2), t2, y) == Status::fault,
        "tracking error latches");
  auto moving = b.samples[6];
  check(std::abs(moving.velocity_rad_s[0]) > 1.e-4 &&
            std::abs(moving.acceleration_rad_s2[0]) > 1.e-4,
        "moving initial condition");
  auto stop = std::make_unique<std::array<Sample, horizon>>();
  int n = p.brake(moving, *stop);
  bool still = n > 0;
  for (int j = 0; j < 6; ++j)
    still &= std::abs((*stop)[n - 1].velocity_rad_s[j]) < 1.e-7 &&
             std::abs((*stop)[n - 1].acceleration_rad_s2[j]) < 1.e-7;
  check(still, "stop from nonzero velocity and acceleration");
  a.sequence = 12;
  check(p.preview(a, feedback(moving, t2), moving, t2) == Status::ok,
        "new candidate during motion");
  Sample drift = moving;
  drift.position_rad[1] += .002;
  auto fresh_stop = std::make_unique<std::array<Sample, horizon>>();
  const int fresh_n = p.brake(drift, *fresh_stop);
  check(p.resolve(12, Verdict::veto, drift, t2 + 50ms, b) == Status::ok &&
            b.phase == Phase::braking &&
            b.initial.position_rad == drift.position_rad &&
            b.samples[0].position_rad == (*fresh_stop)[0].position_rad,
        "delayed veto stops from latest reference");
  Cursor veto_cursor(m.bounds, drift);
  check(veto_cursor.activate(b, t2 + 50ms) == Status::ok,
        "activate current-state veto block");
  auto veto_state = drift;
  bool hold_ok = true;
  for (int k = 0; k < 100; ++k) {
    auto now = t2 + 50ms + k * 1ms;
    auto status = veto_cursor.tick(feedback(veto_state, now), now, y);
    hold_ok &= status == Status::ok;
    veto_state = y;
  }
  if (fresh_n > 100) {
    check(p.brake_block(13, veto_state, t2 + 150ms, t2 + 150ms, b) ==
                  Status::ok &&
              veto_cursor.activate(b, t2 + 150ms) == Status::ok,
          "continue brake from latest servo reference");
    for (int k = 0; k < 100; ++k) {
      auto now = t2 + 150ms + k * 1ms;
      auto status = veto_cursor.tick(feedback(veto_state, now), now, y);
      hold_ok &= status == Status::ok;
      veto_state = y;
    }
  }
  for (int j = 0; j < 6; ++j)
    hold_ok &= std::abs(veto_state.velocity_rad_s[j]) < 1.e-7 &&
               std::abs(veto_state.acceleration_rad_s2[j]) < 1.e-7;
  check(hold_ok && fresh_n > 100,
        "brake over multiple approved windows then hold at rest");
  a.sequence = 13;
  check(p.preview(a, feedback(x, t2 + 1001ms), x, t2 + 1001ms) == Status::expired,
        "stale packet");
  Planner delayed_measurement(m);
  Action delayed_action{1, t, t + 1ms, {}};
  Sample future_reference{};
  future_reference.position_rad[0] = .01;
  check(delayed_measurement.preview(delayed_action, feedback(x, t), future_reference,
                                    t + 20ms) == Status::ok,
        "action measurement and scheduled handoff reference stay distinct");
  Planner ttl_test(m);
  Action ttl_action{1, t, t, {}};
  check(ttl_test.preview(ttl_action, feedback(Sample{}, t), Sample{},
                         t + 999ms) == Status::ok,
        "input remains fresh before one-second expiry");
  Planner expired_ttl_test(m);
  check(expired_ttl_test.preview(ttl_action, feedback(Sample{}, t), Sample{},
                                 t + 1000ms) == Status::expired,
        "input expires at one second");
  check(p.preview(a, feedback(x, t2), x, t2 - 1ms) == Status::out_of_order,
        "regressing clock");
  a.issued = t2 + 1ms;
  check(p.preview(a, feedback(x, t2), x, t2) == Status::expired,
        "future packet");
  a.issued = t2;
  check(p.preview(a, feedback(x, t2 - 1001ms), x, t2) == Status::tracking_error,
        "stale feedback");
  for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity(), 1.1}) {
    copy = a;
    copy.sequence = 14;
    copy.normalized[5] = bad;
    check(p.preview(copy, feedback(x, t2), x, t2) == Status::invalid,
          "invalid input");
  }
  check(p.preview(a, feedback(x, t2 + 51ms), x, t2 + 51ms) == Status::ok &&
            p.resolve(13, Verdict::accept, x, t2 + 1001ms, b) == Status::expired,
        "late verdict");
  Cursor detached(m.bounds, x);
  check(detached.activate(b, t2 + 1001ms) == Status::wrong_state,
        "reject mismatched handoff");
  Planner wait(m);
  Cursor idle(m.bounds, {});
  check(wait.preview({1, t, t, {}}, feedback({}, t), {}, t) == Status::ok &&
            wait.resolve(1, Verdict::accept, Sample{}, t, b) == Status::ok &&
            idle.activate(b, t) == Status::ok,
        "active wait");
  check(idle.tick(feedback({}, t), t, y) == Status::ok &&
            y.position_rad == Joints{},
        "wait remains stationary");
  check(idle.tick(feedback({}, t + 6ms), t + 6ms, y) == Status::expired,
        "cycle gap rejection");
  Sample seated_start{};
  seated_start.position_rad[0] = .25;
  Cursor seated(m.bounds, seated_start);
  Block terminal{};
  terminal.sequence = 1;
  terminal.observed = terminal.issued = terminal.received = terminal.approved =
      t;
  terminal.phase = Phase::positioning;
  terminal.count = 1;
  terminal.initial = seated_start;
  terminal.samples[0] = seated_start;
  terminal.terminal_end = true;
  check(seated.activate(terminal, t) == Status::ok &&
            seated.tick(feedback(seated_start, t), t, y) == Status::ok &&
            seated.tick(feedback(y, t + 1ms), t + 1ms, y) == Status::holding &&
            y.position_rad[0] == .25 && y.velocity_rad_s == Joints{} &&
            y.acceleration_rad_s2 == Joints{},
        "hold terminal position at rest");
  Cursor held_error(m.bounds, seated_start);
  check(held_error.activate(terminal, t) == Status::ok &&
            held_error.tick(feedback(seated_start, t), t, y) == Status::ok,
        "start terminal hold monitor");
  auto disturbed = feedback(y, t + 1ms);
  disturbed.position_rad[1] += .02;
  check(held_error.tick(disturbed, t + 1ms, y) == Status::tracking_error &&
            held_error.tick(feedback(seated_start, t + 2ms), t + 2ms, y) ==
                Status::fault,
        "hold monitors feedback and latches error");
  Cursor held_gap(m.bounds, seated_start);
  check(held_gap.activate(terminal, t) == Status::ok &&
            held_gap.tick(feedback(seated_start, t), t, y) == Status::ok &&
            held_gap.tick(feedback(seated_start, t + 6ms), t + 6ms, y) ==
                Status::expired,
        "hold rejects stale servo cycle");
  check(held_gap.rearm_for_emergency_stop(seated_start) == Status::ok &&
            p.brake(seated_start, *stop) > 0,
        "latched cursor can rearm at validated stop state");
  std::cout << checks << " checks passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAILED " << e.what() << "\n";
  return 1;
}
