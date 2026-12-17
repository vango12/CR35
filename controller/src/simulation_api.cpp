// In-process kinematic simulator. No robot object or SDK connection.
#include <algorithm>
#include <chrono>
#include <memory>
#include "cr35/controller/dsac_action_adapter.hpp"
#include "cr35/controller/safety_supervisor.hpp"

using namespace cr35::controller;
using namespace std::chrono_literals;
namespace {
Joints six(const double *p) {
  Joints out;
  std::copy_n(p, 6, out.begin());
  return out;
}

class Simulation {
 public:
  Simulation(const double *q, const double *lo, const double *hi,
             const double *velocity, const double *acceleration, const double *jerk)
      : trajectory({six(velocity), six(acceleration), six(jerk)}),
        supervisor(make_config(lo, hi, velocity)), cycle(supervisor, trajectory) {
    state.position_rad = six(q);
    state.valid = true;
  }

  static SupervisionConfig make_config(const double *lo, const double *hi, const double *v) {
    SupervisionConfig config{{six(lo), six(hi)}, {}, {}, 150ms, 50ms};
    for (std::size_t i = 0; i < 6; ++i) {
      config.max_step_rad[i] = v[i] * 0.001;
      config.max_tracking_error_rad[i] = 0.01;
    }
    return config;
  }

  const char *advance(const double *action, double *out) {
    const auto target = adapter.to_joint_target(++sequence, state.received_at, state.position_rad, six(action));
    for (int sample = 0; sample < 100; ++sample) {
      const auto result = cycle.tick(state, sample == 0 ? &target : nullptr, state.received_at);
      if (result.phase != Phase::tracking) return result.reason.data();
      const auto &s = result.sample;
      for (const auto *values : {&s.position_rad, &s.velocity_rad_s, &s.acceleration_rad_s2, &s.jerk_rad_s3})
        out = std::copy(values->begin(), values->end(), out);
      state.position_rad = s.position_rad;
      state.velocity_rad_s = s.velocity_rad_s;
      state.received_at += 1ms;
    }
    return nullptr;
  }

 private:
  RuckigJointTrajectory trajectory;
  SafetySupervisor supervisor;
  JointControlCycle cycle;
  JointState state{};
  std::uint64_t sequence{};
  const DsacJointDeltaAdapter adapter{{"offline-v5", "CR35-35/2.2C", "joint_delta", "normalized",
      95, 6, {-1,-1,-1,-1,-1,-1}, {1,1,1,1,1,1}, {.03,.03,.03,.03,.03,.03}}};
};
}  // namespace

extern "C" __declspec(dllexport) void *cr35_create(const double *q, const double *lo, const double *hi,
    const double *v, const double *a, const double *j) noexcept {
  if (!q || !lo || !hi || !v || !a || !j) return nullptr;
  try {
    return new Simulation(q, lo, hi, v, a, j);
  } catch (...) {
    return nullptr;
  }
}
extern "C" __declspec(dllexport) const char *cr35_advance(void *handle, const double *action,
                                                         double *out) noexcept {
  if (!handle || !action || !out) return "missing argument";
  try {
    return static_cast<Simulation *>(handle)->advance(action, out);
  } catch (...) {
    return "invalid action or trajectory error";
  }
}
extern "C" __declspec(dllexport) void cr35_destroy(void *handle) noexcept {
  delete static_cast<Simulation *>(handle);
}
