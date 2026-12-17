#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include "cr35/controller/joint_target.hpp"
#include "rokae/robot.h"

int main(int argc, char **argv) {
  const std::string robot_ip = argc > 1 ? argv[1] : "192.168.0.160";
  const std::string local_ip = argc > 2 ? argv[2] : "";
  const int duration_seconds = argc > 3 ? std::stoi(argv[3]) : 10;

  if (duration_seconds <= 0) {
    std::cerr << "duration_seconds must be positive\n";
    return 2;
  }

  try {
    std::unique_ptr<rokae::xMateRobot> robot;
    if (local_ip.empty()) {
      robot = std::make_unique<rokae::xMateRobot>(robot_ip);
    } else {
      robot = std::make_unique<rokae::xMateRobot>(robot_ip, local_ip);
    }

    error_code error;
    const auto info = robot->robotInfo(error);
    if (error) {
      std::cerr << "robotInfo failed: " << error.message() << "\n";
      return 3;
    }
    if (info.joint_num != 6) {
      std::cerr << "Expected six axes, robot reports " << info.joint_num << "\n";
      return 4;
    }

    std::array<double[2], 6> raw_limits{};
    const bool soft_limits_enabled = robot->getSoftLimit(raw_limits, error);
    if (error) {
      std::cerr << "getSoftLimit failed: " << error.message() << "\n";
      return 5;
    }

    cr35::controller::JointLimits limits;
    for (std::size_t joint = 0; joint < limits.lower_rad.size(); ++joint) {
      limits.lower_rad[joint] = raw_limits[joint][0];
      limits.upper_rad[joint] = raw_limits[joint][1];
    }

    std::cout << "SDK=" << rokae::BaseRobot::sdkVersion() << "\n"
              << "controller=" << info.version << "\n"
              << "robot=" << info.type << " axes=" << info.joint_num << "\n"
              << "soft_limits_enabled=" << std::boolalpha << soft_limits_enabled
              << "\n";
    for (std::size_t joint = 0; joint < limits.lower_rad.size(); ++joint) {
      std::cout << "J" << joint + 1 << " soft_limit_rad=["
                << limits.lower_rad[joint] << ", " << limits.upper_rad[joint]
                << "]\n";
    }

    using namespace rokae::RtSupportedFields;
    robot->startReceiveRobotState(std::chrono::milliseconds(1),
                                  {jointPos_m, jointVel_m});

    const auto end_time = std::chrono::steady_clock::now() +
                          std::chrono::seconds(duration_seconds);
    auto next_report = std::chrono::steady_clock::now();
    std::uint64_t received_samples = 0;
    std::array<double, 6> position{};
    std::array<double, 6> velocity{};

    while (std::chrono::steady_clock::now() < end_time) {
      if (robot->updateRobotState(std::chrono::milliseconds(1)) == 0) {
        continue;
      }
      if (robot->getStateData(jointPos_m, position) != 0 ||
          robot->getStateData(jointVel_m, velocity) != 0) {
        std::cerr << "Realtime state field unavailable\n";
        robot->stopReceiveRobotState();
        return 6;
      }
      ++received_samples;

      const auto now = std::chrono::steady_clock::now();
      if (now >= next_report) {
        std::cout << "samples=" << received_samples << " q_rad=[";
        for (std::size_t joint = 0; joint < position.size(); ++joint) {
          std::cout << std::setprecision(8) << position[joint]
                    << (joint + 1 == position.size() ? "" : ", ");
        }
        std::cout << "] dq_rad_s=[";
        for (std::size_t joint = 0; joint < velocity.size(); ++joint) {
          std::cout << std::setprecision(8) << velocity[joint]
                    << (joint + 1 == velocity.size() ? "" : ", ");
        }
        std::cout << "]\n";
        next_report = now + std::chrono::seconds(1);
      }
    }

    robot->stopReceiveRobotState();
    std::cout << "monitor_complete samples=" << received_samples << "\n";
    return 0;
  } catch (const rokae::Exception &exception) {
    std::cerr << "SDK exception: " << exception.what() << "\n";
    return 10;
  } catch (const std::exception &exception) {
    std::cerr << "Exception: " << exception.what() << "\n";
    return 11;
  }
}
