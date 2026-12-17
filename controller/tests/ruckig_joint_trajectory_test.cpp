#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

#include "cr35/controller/ruckig_joint_trajectory.hpp"

namespace {
constexpr int kControlHz = 1000;
constexpr int kPlannerHz = 10;
constexpr int kCyclesPerPlannerUpdate = kControlHz / kPlannerHz;
constexpr int kSimulationSeconds = 12;

void write_array(std::ofstream &log, const std::array<double, 6> &values) {
  for (double value : values) {
    log << ',' << std::setprecision(12) << value;
  }
}
}  // namespace

int main(int argc, char **argv) {
  const std::string output_path = argc > 1
      ? argv[1] : "ruckig_10hz_to_1khz_simulation.csv";
  cr35::controller::RuckigLimits limits{
      {1.0, 1.0, 1.0, 1.0, 1.0, 1.0},
      {2.0, 2.0, 2.0, 2.0, 2.0, 2.0},
      {10.0, 10.0, 10.0, 10.0, 10.0, 10.0},
  };
  cr35::controller::RuckigJointTrajectory trajectory(limits);
  std::ofstream log(output_path, std::ios::out | std::ios::trunc);
  if (!log) {
    std::cerr << "cannot open output file: " << output_path << "\n";
    return 1;
  }
  log << "cycle,time_s,planner_update,planner_sequence,target_time_s";
  log << ",target_q1,target_q2,target_q3,target_q4,target_q5,target_q6";
  log << ",position_q1,position_q2,position_q3,position_q4,position_q5,position_q6";
  log << ",velocity_q1,velocity_q2,velocity_q3,velocity_q4,velocity_q5,velocity_q6";
  log << ",acceleration_q1,acceleration_q2,acceleration_q3,acceleration_q4,acceleration_q5,acceleration_q6";
  log << ",jerk_q1,jerk_q2,jerk_q3,jerk_q4,jerk_q5,jerk_q6,calculation_us\n";

  cr35::controller::JointState measured;
  measured.valid = true;
  measured.received_at = cr35::controller::Clock::now();
  measured.position_rad.fill(0.0);
  measured.velocity_rad_s.fill(0.0);
  cr35::controller::JointTarget target;
  target.issued_at = measured.received_at;
  target.position_rad.fill(0.0);

  std::mt19937 generator(20261207);
  std::normal_distribution<double> target_step(0.0, 0.055);
  std::uniform_real_distribution<double> target_bias(-0.025, 0.025);
  std::array<double, 6> previous_target{};
  std::array<double, 6> target_drift{};
  std::array<double, 6> measured_position{};
  std::array<double, 6> measured_velocity{};
  double maximum_calculation_us = 0.0;
  double maximum_abs_jerk = 0.0;
  int planner_updates = 0;

  for (int cycle = 0; cycle < kSimulationSeconds * kControlHz; ++cycle) {
    const bool planner_update = cycle % kCyclesPerPlannerUpdate == 0;
    if (planner_update) {
      ++planner_updates;
      ++target.sequence;
      target.issued_at = cr35::controller::Clock::now();
      for (std::size_t joint = 0; joint < 6; ++joint) {
        target_drift[joint] = 0.78 * target_drift[joint] + target_step(generator);
        const double candidate = previous_target[joint] + target_drift[joint]
            + target_bias(generator);
        target.position_rad[joint] = std::clamp(candidate, -0.9, 0.9);
        previous_target[joint] = target.position_rad[joint];
      }
    }

    measured.position_rad = measured_position;
    measured.velocity_rad_s = measured_velocity;
    measured.received_at = cr35::controller::Clock::now();
    const auto update_start = std::chrono::steady_clock::now();
    cr35::controller::RuckigSample sample;
    if (!trajectory.update(measured, &target, sample)) {
      std::cerr << "trajectory update failed: " << trajectory.last_error()
                << " at cycle " << cycle << "\n";
      return 2;
    }
    const auto update_end = std::chrono::steady_clock::now();
    const double calculation_us = std::chrono::duration<double, std::micro>(
        update_end - update_start).count();
    maximum_calculation_us = std::max(maximum_calculation_us, calculation_us);
    for (std::size_t joint = 0; joint < 6; ++joint) {
      if (!std::isfinite(sample.position_rad[joint]) ||
          !std::isfinite(sample.velocity_rad_s[joint]) ||
          !std::isfinite(sample.acceleration_rad_s2[joint]) ||
          !std::isfinite(sample.jerk_rad_s3[joint])) {
        std::cerr << "non-finite output at cycle " << cycle << "\n";
        return 3;
      }
      if (std::abs(sample.velocity_rad_s[joint]) > limits.max_velocity_rad_s[joint] + 1e-8 ||
          std::abs(sample.acceleration_rad_s2[joint]) > limits.max_acceleration_rad_s2[joint] + 1e-8 ||
          std::abs(sample.jerk_rad_s3[joint]) > limits.max_jerk_rad_s3[joint] + 1e-8) {
        std::cerr << "limit exceeded at cycle " << cycle << " joint " << joint + 1 << '\n';
        return 4;
      }
      maximum_abs_jerk = std::max(maximum_abs_jerk,
                                  std::abs(sample.jerk_rad_s3[joint]));
    }

    log << cycle << ',' << std::setprecision(12)
        << static_cast<double>(cycle + 1) / kControlHz << ','
        << (planner_update ? 1 : 0) << ',' << target.sequence << ','
        << static_cast<double>(cycle / kCyclesPerPlannerUpdate) / kPlannerHz;
    write_array(log, target.position_rad);
    write_array(log, sample.position_rad);
    write_array(log, sample.velocity_rad_s);
    write_array(log, sample.acceleration_rad_s2);
    write_array(log, sample.jerk_rad_s3);
    log << ',' << calculation_us << '\n';

    measured_position = sample.position_rad;
    measured_velocity = sample.velocity_rad_s;
  }
  log.close();
  if (!log || planner_updates != kSimulationSeconds * kPlannerHz) return 5;
  std::cout << "PASS ruckig_10hz_to_1khz_simulation\n"
            << "planner_updates=" << planner_updates << "\n"
            << "control_cycles=" << kSimulationSeconds * kControlHz << "\n"
            << "max_calculation_us=" << maximum_calculation_us << "\n"
            << "max_abs_jerk=" << maximum_abs_jerk << "\n"
            << "csv=" << output_path << "\n";
  return 0;
}
