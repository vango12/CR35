// Task-2 Windows ideal-plant feedback loop. No xCore SDK or hardware call.
#include "cr35/controller/shared_memory_bridge.hpp"
#include "cr35_next/safe_mailbox.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <intrin.h>
#include <windows.h>
#include <mmsystem.h>
#include <thread>
#include <vector>
using namespace cr35::next;
using namespace cr35::controller;
using Mono = std::chrono::steady_clock;
using namespace std::chrono_literals;
namespace {
Joints six(const double *p) {
  Joints a;
  std::copy_n(p, 6, a.begin());
  return a;
}
Sample dec(const double *p) {
  return {six(p), six(p + 6), six(p + 12), six(p + 18)};
}
bool at_rest(const Sample &sample) {
  return std::all_of(sample.velocity_rad_s.begin(), sample.velocity_rad_s.end(),
                     [](double x) { return std::abs(x) < 1.e-7; }) &&
         std::all_of(sample.acceleration_rad_s2.begin(), sample.acceleration_rad_s2.end(),
                     [](double x) { return std::abs(x) < 1.e-7; });
}
struct Tick {
  std::int64_t ns, exec_ns;
  std::uint64_t fb, act, human, plan;
  int phase, fault, remaining;
  Sample x;
};
struct Event {
  std::int64_t ns;
  std::uint64_t fb, act, human, plan;
  int kind;
};
// Large protocol and horizon buffers live outside the default Windows stack.
SafeFrame incoming_storage{};
SafeFrame pending_storage{};
std::array<Sample, horizon> backup_storage{};
} // namespace
int main(int argc, char **argv) try {
  timeBeginPeriod(1);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  if (argc != 6)
    throw std::runtime_error("session seconds fault prefix fault_after_s; model on stdin");
  std::string session = argv[1], fault = argv[3], prefix = argv[4];
  double seconds = std::stod(argv[2]);
  double fault_after_s = std::stod(argv[5]);
  // Keep the existing simulator input layout for older launcher scripts.
  double unused{};
  for (int i = 0; i < 49; ++i)
    if (!(std::cin >> unused))
      throw std::runtime_error("chain");
  JointLimits bounds{};
  for (auto &v : bounds.lower_rad)
    if (!(std::cin >> v))
      throw std::runtime_error("lower");
  for (auto &v : bounds.upper_rad)
    if (!(std::cin >> v))
      throw std::runtime_error("upper");
  for (int i = 0; i < 7; ++i)
    if (!(std::cin >> unused))
      throw std::runtime_error("goal");
  Sample initial{};
  for (auto &v : initial.position_rad)
    if (!(std::cin >> v))
      throw std::runtime_error("q");
  auto *am = cr35_open(session.c_str(), 0, 0, 0);
  auto *hm = cr35_open(session.c_str(), 2, 0, 0);
  auto *rm = cr35_open(session.c_str(), 1, 0, 1);
  auto *sm = next_safe_open(session.c_str(), 0, 0);
  if (!am || !hm || !rm || !sm)
    throw std::runtime_error("IPC open");
  struct Guard {
    void *a, *h, *r, *s;
    ~Guard() {
      cr35_close(a);
      cr35_close(h);
      cr35_close(r);
      next_safe_close(s);
    }
  } guard{am, hm, rm, sm};
  Cursor cursor(bounds, initial);
  ActionFrame action{};
  HumanFrame human{};
  std::uint64_t as = 0, active_action_seq = 0, hs = 0, fs = 0, seen = 0,
                accepted = 0, block_seq = 0;
  bool have_action = false, have_human = false, active = false, stop = false,
       faulted = false, feedback_drop = false, emergency = false,
       finished = false;
  bool action_drop_logged = false, human_drop_logged = false;
  bool recoverable_stop = false, waiting_for_fresh = false;
  std::uint64_t resume_after_action = 0, resume_after_human = 0;
  bool backup_valid = false, backup_terminal = false;
  bool backup_matches_reference = false;
  bool active_terminal_end = false;
  std::uint64_t backup_i = 0, backup_n = 0;
  cr35::next::Phase backup_phase = cr35::next::Phase::braking;
  cr35::next::Phase active_phase = cr35::next::Phase::tracking;
  auto &backup = backup_storage;
  bool pending = false;
  bool was_holding = false;
  auto &incoming = incoming_storage;
  auto &pending_frame = pending_storage;
  std::vector<Tick> ticks;
  ticks.reserve(std::size_t(seconds * 1000));
  std::vector<Event> events;
  events.reserve(ticks.capacity() * 2 + 8);
  auto start = Mono::now(), deadline = start;
  const auto end = start + std::chrono::duration_cast<Mono::duration>(
                               std::chrono::duration<double>(seconds));
  auto debug_at = start;
  auto log = [&](int kind) {
    events.push_back({std::int64_t(cr35_now_ns()), fs, as, hs, accepted, kind});
  };
  std::cerr << "FRAME_BYTES " << sizeof(SafeFrame) << " WINDOW " << window
            << " HORIZON " << horizon << std::endl;
  std::cout << "READY" << std::endl;
  while (Mono::now() < end || (stop && !finished)) {
    auto now = Mono::now();
    const auto tick_begin = now;
    if (now - debug_at >= 500ms) {
      std::cerr << "STATUS t_ms="
                << std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                         start)
                       .count()
                << " stop=" << stop << " emergency=" << emergency
                << " active=" << active << " remaining=" << cursor.remaining()
                << " backup=" << backup_i << "/" << backup_n
                << " done=" << finished << " fault=" << faulted << std::endl;
      debug_at = now;
    }
    auto ns = std::int64_t(cr35_now_ns());
    if (fault == "feedback_interruption" && !feedback_drop &&
        active && now - start >= std::chrono::duration<double>(fault_after_s)) {
      feedback_drop = true;
      stop = true;
      faulted = true;
      log(1);
    }
    bool lost_action = fault == "action_loss" &&
        now - start >= std::chrono::duration<double>(fault_after_s) &&
        now - start < std::chrono::duration<double>(fault_after_s + 2.);
    bool lost_human = fault == "human_timeout" &&
        now - start >= std::chrono::duration<double>(fault_after_s) &&
        now - start < std::chrono::duration<double>(fault_after_s + 2.);
    if (lost_action && !action_drop_logged) {
      action_drop_logged = true;
      log(13);
    }
    if (lost_human && !human_drop_logged) {
      human_drop_logged = true;
      log(14);
    }
    ActionFrame received_action{};
    HumanFrame received_human{};
    if (!stop && !lost_action &&
        cr35_read(am, &received_action, sizeof received_action) == 1 &&
        received_action.sequence > as && received_action.valid &&
        received_action.time_ns <= std::uint64_t(ns) &&
        ns - std::int64_t(received_action.time_ns) < input_ttl_ns) {
      action = received_action;
      as = action.sequence;
      have_action = true;
    }
    if (!stop && !lost_human &&
        cr35_read(hm, &received_human, sizeof received_human) == 1 &&
        received_human.sequence > hs && received_human.valid &&
        received_human.time_ns <= std::uint64_t(ns) &&
        ns - std::int64_t(received_human.time_ns) < input_ttl_ns) {
      human = received_human;
      hs = human.sequence;
      have_human = true;
    }
    auto age_action =
        have_action ? ns - std::int64_t(action.time_ns) : INT64_MAX;
    auto age_human = have_human ? ns - std::int64_t(human.time_ns) : INT64_MAX;
    if (!stop && !waiting_for_fresh && ((have_action && have_human &&
                   (age_action >= input_ttl_ns || age_human >= input_ttl_ns)) ||
                  ((!have_action || !have_human) && now - start >= 300ms))) {
      stop = true;
      recoverable_stop = true;
      resume_after_action = as;
      resume_after_human = hs;
      log(2);
    }
    auto ref = cursor.reference();
    if (!stop) {
      if (fs < 3)
        std::cerr << "TICK " << fs << " entering read approval" << std::endl;
      int got = next_safe_read(sm, seen, &incoming);
      if (fs < 3)
        std::cerr << "TICK " << fs << " approval read=" << got
                  << " seq=" << incoming.plan_seq << std::endl;
      if (got < 0)
        throw std::runtime_error("safe mailbox read");
      if (got == 1 && incoming.plan_seq > seen) {
        seen = incoming.plan_seq;
        pending_frame = incoming;
        pending = true;
      }
    } else
      pending = false;
    // Keep the latest proposal while the current 100 ms block finishes.
    // At the boundary, check its state/time snapshot before it can run.
    // Input snapshots and approval publication can race within a tick.
    // Defer the newer snapshot until its input metadata has been observed.
    if (pending && !active && !cursor.remaining() && !stop &&
        pending_frame.action_seq <= as && pending_frame.human_seq <= hs &&
        pending_frame.approved_ns <= ns) {
      const auto &p = pending_frame;
      const bool order = p.plan_seq > accepted && p.action_seq == as &&
                         p.feedback_seq <= fs &&
                         p.human_seq == hs &&
                         p.human_ns == std::int64_t(human.time_ns) &&
                         (!waiting_for_fresh ||
                          (p.action_seq > resume_after_action &&
                           p.human_seq > resume_after_human));
      const bool time_ok =
          p.feedback_ns <= p.observed_ns &&
          p.observed_ns <= p.issued_ns && p.issued_ns <= p.approved_ns &&
          p.approved_ns <= ns && p.feedback_ns <= ns && ns < p.expires_ns &&
          p.issued_ns == std::int64_t(action.time_ns) &&
          ns - p.observed_ns < input_ttl_ns && age_action < input_ttl_ns &&
          age_human < input_ttl_ns;
      const bool shape = p.verdict == 1 && p.count == window &&
                         p.backup_count > 0 && p.backup_count <= horizon &&
                         p.phase <= 2 &&
                         p.backup_phase == std::uint64_t(cr35::next::Phase::braking) &&
                         at_rest(dec(p.backup + (p.backup_count - 1) * 24));
      const bool anchor =
          std::equal(ref.position_rad.begin(), ref.position_rad.end(),
                     p.start) &&
          std::equal(ref.velocity_rad_s.begin(), ref.velocity_rad_s.end(),
                     p.start + 6) &&
          std::equal(ref.acceleration_rad_s2.begin(),
                     ref.acceleration_rad_s2.end(), p.start + 12);
      if (order && time_ok && shape && anchor) {
        Block b{};
        b.sequence = ++block_seq;
        b.action_sequence = as;
        b.observed = Clock::time_point(std::chrono::nanoseconds(p.observed_ns));
        b.issued = Clock::time_point(std::chrono::nanoseconds(p.issued_ns));
        b.received = b.approved =
            Clock::time_point(std::chrono::nanoseconds(p.approved_ns));
        b.initial = ref;
        b.phase = static_cast<cr35::next::Phase>(p.phase);
        b.count = window;
        b.terminal_end = p.terminal_end != 0;
        for (int i = 0; i < window; i++)
          b.samples[i] = dec(p.block + 24 * i);
        if (cursor.activate(b, now) == Status::ok) {
          for (std::uint64_t i = 0; i < p.backup_count; i++)
            backup[i] = dec(p.backup + 24 * i);
          backup_n = p.backup_count;
          backup_i = 0;
          backup_phase = static_cast<cr35::next::Phase>(p.backup_phase);
          active_phase = static_cast<cr35::next::Phase>(p.phase);
          auto z = backup[backup_n - 1];
          backup_terminal = true;
          for (int j = 0; j < 6; j++)
            backup_terminal &= std::abs(z.velocity_rad_s[j]) < 1.e-7 &&
                               std::abs(z.acceleration_rad_s2[j]) < 1.e-7;
          backup_valid = true;
          backup_matches_reference = false;
          active_terminal_end = p.terminal_end != 0;
          active = true;
          emergency = false;
          waiting_for_fresh = false;
          accepted = p.plan_seq;
          active_action_seq = p.action_seq;
          log(3);
        } else {
          stop = true;
          faulted = true;
          log(4);
        }
      } else {
        pending = false;
        const bool superseded = p.action_seq < as || p.human_seq < hs;
        const bool recovery_replan = waiting_for_fresh;
        if (superseded || recovery_replan) {
          // A newer sensor/action snapshot supersedes this proposal. In idle
          // or during recovery from a bounded stop, discard a mismatched
          // snapshot and await a newer, matching version. No stale trajectory
          // is activated and the controller remains stationary.
          log(12);
        } else {
          stop = true;
          faulted = true;
          recoverable_stop = false;
          log(5);
        }
      }
      pending = false;
    }
    if (!stop && !active && !cursor.remaining() && backup_valid &&
        !active_terminal_end) {
      stop = true;
      recoverable_stop = true;
      resume_after_action = as;
      resume_after_human = hs;
      log(11);
    }
    if (stop && !emergency && !cursor.remaining()) {
      if (!backup_valid || !backup_matches_reference) {
        backup_valid = false;
        // The executor can hold an already stationary reference. A moving
        // state without a matching approved stop must enter protection.
        if (!at_rest(ref)) {
          faulted = true;
          finished = true;
          log(16);
        } else if (recoverable_stop) {
          stop = false;
          recoverable_stop = false;
          waiting_for_fresh = true;
          log(15);
        } else {
          finished = true;
        }
      } else {
        active = false;
        emergency = true;
        log(6);
      }
    }
    if (emergency && !finished && !cursor.remaining() && !active &&
        backup_valid && backup_i < backup_n) {
      Block b{};
      b.sequence = ++block_seq;
      b.action_sequence = as;
      b.observed = b.issued = b.received = b.approved = now;
      b.initial = ref;
      b.phase = backup_phase;
      b.count = int(std::min<std::uint64_t>(window, backup_n - backup_i));
      b.terminal_end =
          backup_i + std::uint64_t(b.count) >= backup_n && backup_terminal;
      std::copy_n(backup.begin() + backup_i, b.count, b.samples.begin());
      if (cursor.activate(b, now) != Status::ok)
        throw std::runtime_error("backup block activation");
      active_phase = backup_phase;
      backup_i += b.count;
      active = true;
      log(7);
    }
    Sample y = cursor.reference();
    auto status = finished ? Status::empty :
        cursor.tick({now, y.position_rad, y.velocity_rad_s, true}, now, y);
    if (status == Status::holding) {
      active = false;
      backup_valid = false;
      if (stop && recoverable_stop) {
        stop = false;
        emergency = false;
        recoverable_stop = false;
        waiting_for_fresh = true;
        log(15); // braked to rest, waiting for a new action and human frame
      } else if (stop) {
        finished = true;
      }
      if (!was_holding || finished)
        log(8);
    } else if (status == Status::ok && !cursor.remaining()) {
      active = false;
      if (!emergency && backup_valid)
        backup_matches_reference = true;
    } else if (status != Status::empty && status != Status::ok) {
      stop = true;
      faulted = true;
      recoverable_stop = false;
      active = false;
      log(9);
      finished = true;
      if (!at_rest(y))
        log(16);
    }
    was_holding = status == Status::holding;
    auto phase =
        status == Status::holding
            ? 3ULL
            : (active
                   ? (active_phase == cr35::next::Phase::braking ? 2ULL : 1ULL)
                   : 0ULL);
    ++fs;
    RobotFrame f{fs,
                 std::uint64_t(ns),
                 y.position_rad,
                 y.velocity_rad_s,
                 y.acceleration_rad_s2,
                 phase,
                 active_action_seq,
                 faulted ? 0ULL : 1ULL};
    const bool omit_feedback = fault == "feedback_interruption" &&
        feedback_drop && now - start <
                             std::chrono::duration<double>(fault_after_s + .5);
    if (!omit_feedback && cr35_write(rm, &f, sizeof f) != 1)
      throw std::runtime_error("ROBOT_STATE write");
    ticks.push_back({ns, std::chrono::duration_cast<std::chrono::nanoseconds>(
                             Mono::now() - tick_begin).count(),
                     fs, as, hs, accepted, int(phase), int(faulted),
                     cursor.remaining(), y});
    if (finished)
      break;
    deadline += 1ms;
    while (Mono::now() < deadline)
      YieldProcessor();
    if (Mono::now() > deadline + 1ms)
      deadline = Mono::now();
  }
  std::ofstream f(prefix + "_ticks.csv");
  f << "wall_ns,exec_ns,feedback_seq,action_seq,human_seq,plan_seq,phase,fault,"
       "remaining,q1,q2,q3,q4,q5,q6,dq1,dq2,dq3,dq4,dq5,dq6,ddq1,ddq2,ddq3,"
       "ddq4,ddq5,ddq6\n";
  for (const auto &r : ticks) {
    f << r.ns << "," << r.exec_ns << "," << r.fb << "," << r.act << "," << r.human << "," << r.plan
      << "," << r.phase << "," << r.fault << "," << r.remaining;
    for (double x : r.x.position_rad)
      f << "," << x;
    for (double x : r.x.velocity_rad_s)
      f << "," << x;
    for (double x : r.x.acceleration_rad_s2)
      f << "," << x;
    f << "\n";
  }
  std::ofstream e(prefix + "_events.csv");
  e << "wall_ns,feedback_seq,action_seq,human_seq,plan_seq,event\n";
  for (const auto &r : events)
    e << r.ns << "," << r.fb << "," << r.act << "," << r.human << "," << r.plan
      << "," << r.kind << "\n";
  const double hz = ticks.size() > 1
                        ? 1e9 * (ticks.size() - 1) /
                              double(ticks.back().ns - ticks.front().ns)
                        : 0;
  std::cout << "DONE ticks=" << ticks.size() << " Hz=" << hz
            << " actions=" << as << " humans=" << hs << " plans=" << accepted
            << " fault=" << faulted << " stopped=" << finished << "\n";
  return faulted && !finished ? 2 : 0;
} catch (const std::exception &e) {
  std::cerr << "ERROR " << e.what() << "\n";
  return 1;
}
