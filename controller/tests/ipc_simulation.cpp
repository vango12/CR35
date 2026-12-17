// Offline Windows loopback. The command path ends at an ideal simulated arm.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include <stdexcept>
#include "cr35/controller/shared_control.hpp"

using namespace cr35::controller;
using namespace std::chrono_literals;
namespace {
Joints fill(double x) {
  Joints a;
  a.fill(x);
  return a;
}
}

int main(int argc, char **argv) try {
  if (argc != 2 && argc != 8) throw std::invalid_argument("provide a session name and optional six starting angles");
  DsacJointDeltaAdapter adapter({"simulation", "CR35-35/2.2C", "joint_delta", "normalized",
                                  95, 6, fill(-1),fill(1),fill(.03)});
  SharedControl bridge(argv[1], adapter, 500ms, true);
  RuckigJointTrajectory generator({fill(1),fill(2),fill(10)});
  SafetySupervisor supervisor({{fill(-3),fill(3)},fill(.001),fill(.003),250ms,50ms});
  JointControlCycle cycle(supervisor,generator);
  JointState state{Clock::now(),fill(.4),{},true};
  if (argc == 8) {
    for (int i = 0; i < 6; ++i) state.position_rad[i] = std::stod(argv[i+2]);
  }
  Joints acceleration{};
  bridge.publish(state, acceleration, Phase::waiting);
  std::cout << "READY" << std::endl;
  const auto deadline = Clock::now() + 25s;
  JointTarget goal;
  std::uint64_t previous_sequence = 0;
  Joints previous_goal{};
  int updates = 0, ticks = 0, missed = 0;
  auto last_tick = Clock::time_point{};
  auto first_tick = Clock::time_point{};
  double max_command_age_ms = 0.0;
  std::chrono::nanoseconds longest{};
  auto next = Clock::now();
  while (Clock::now() < deadline) {
    if (!updates) {
      // Wait for the Python producer before arming the simulated clock.
      const auto stamp = Clock::now();
      state.received_at = stamp;
      if (!bridge.receive(state.position_rad, goal)) {
        std::this_thread::sleep_for(1ms);
        continue;
      }
      next = Clock::now();
    }
    const auto now = Clock::now();
    if (!ticks) first_tick = now;
    if (ticks) longest = std::max(longest, std::chrono::duration_cast<std::chrono::nanoseconds>(now-last_tick));
    last_tick = now;
    state.received_at = now;
    const bool available = bridge.receive(state.position_rad, goal);
    if (available && goal.sequence != previous_sequence) {
      ++updates;
      previous_sequence = goal.sequence;
      previous_goal = goal.position_rad;
      const double age_ms = std::chrono::duration<double,std::milli>(Clock::now()-goal.issued_at).count();
      max_command_age_ms = std::max(max_command_age_ms, age_ms);
    } else if (available && previous_goal != goal.position_rad) {
      throw std::runtime_error("same action applied twice");
    }
    const auto result = cycle.tick(state,available ? &goal : nullptr,Clock::now(),bridge.should_brake());
    if (result.phase == Phase::fault) throw std::runtime_error(std::string(result.reason));
    state.position_rad = result.sample.position_rad;
    state.velocity_rad_s = result.sample.velocity_rad_s;
    acceleration = result.sample.acceleration_rad_s2;
    bridge.publish(state,acceleration,result.phase);
    ++ticks;
    if (result.terminal()) {
      std::cout << "STOP " << result.reason << " actions=" << updates << " ticks=" << ticks
                << " human_seq=" << bridge.human().sequence << " human_z=" << bridge.human().xyz_m[20]
                << " human_v=" << bridge.human().velocity_m_s[20] << " late_slots=" << missed
                << " longest_us=" << longest.count()/1000.0
                << " max_command_age_ms=" << max_command_age_ms
                << " interval_ns=" << std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          last_tick-first_tick).count() << '\n';
      return 0;
    }
    next += 1ms;
    if (Clock::now() > next) {
      ++missed;
      next = Clock::now() + 1ms;
    }
    while (Clock::now() < next) std::this_thread::yield();
  }
  throw std::runtime_error("IPC simulation deadline expired");
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
