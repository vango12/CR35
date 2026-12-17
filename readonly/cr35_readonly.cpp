/**
 * CR35-35/2.2C read-only connection probe.
 *
 * This program intentionally does not power on, change modes, start motion,
 * send realtime commands, or write controller settings.
 */

#include <array>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

#include "rokae/robot.h"

namespace {

std::string error_text(const error_code &error) {
  if (!error) {
    return "ok";
  }
  return error.category().name() + std::string(":") +
         std::to_string(error.value()) + " " + error.message();
}

template <typename Values>
void print_values(const char *label, const Values &values) {
  std::cout << label << "=[";
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      std::cout << ", ";
    }
    std::cout << std::setprecision(12) << values[index];
  }
  std::cout << "]\n";
}

}  // namespace

int main(int argc, char **argv) {
  const std::string robot_ip = argc > 1 ? argv[1] : "192.168.0.160";
  const std::string local_ip = argc > 2 ? argv[2] : "";

  std::cout << "CR35-35/2.2C read-only probe\n";
  std::cout << "robot_ip=" << robot_ip << "\n";
  std::cout << "local_ip=" << (local_ip.empty() ? "<automatic>" : local_ip)
            << "\n";
  std::cout << "sdk_version=" << rokae::BaseRobot::sdkVersion() << "\n";

  try {
    std::unique_ptr<rokae::xMateRobot> robot;
    if (local_ip.empty()) {
      robot = std::make_unique<rokae::xMateRobot>(robot_ip);
    } else {
      robot = std::make_unique<rokae::xMateRobot>(robot_ip, local_ip);
    }
    error_code error;

    const auto info = robot->robotInfo(error);
    std::cout << "robotInfo.error=" << error_text(error) << "\n";
    std::cout << "robot.id=" << info.id << "\n";
    std::cout << "robot.mac=" << info.mac << "\n";
    std::cout << "robot.controller_version=" << info.version << "\n";
    std::cout << "robot.type=" << info.type << "\n";
    std::cout << "robot.joint_num=" << info.joint_num << "\n";

    const auto power_state = robot->powerState(error);
    std::cout << "powerState=" << static_cast<int>(power_state)
              << " error=" << error_text(error) << "\n";
    const auto operate_mode = robot->operateMode(error);
    std::cout << "operateMode=" << static_cast<int>(operate_mode)
              << " error=" << error_text(error) << "\n";
    const auto operation_state = robot->operationState(error);
    std::cout << "operationState=" << static_cast<int>(operation_state)
              << " error=" << error_text(error) << "\n";

    print_values("jointPos_rad", robot->jointPos(error));
    std::cout << "jointPos.error=" << error_text(error) << "\n";
    print_values("jointVel_rad_s", robot->jointVel(error));
    std::cout << "jointVel.error=" << error_text(error) << "\n";
    print_values("jointTorque_Nm", robot->jointTorque(error));
    std::cout << "jointTorque.error=" << error_text(error) << "\n";
    print_values("posture_flangeInBase", robot->posture(
        rokae::CoordinateType::flangeInBase, error));
    std::cout << "posture.error=" << error_text(error) << "\n";

    robot->disconnectFromRobot(error);
    std::cout << "disconnect.error=" << error_text(error) << "\n";
    return error ? 3 : 0;
  } catch (const rokae::Exception &exception) {
    std::cerr << "SDK exception: " << exception.what() << "\n";
    return 4;
  } catch (const std::exception &exception) {
    std::cerr << "std exception: " << exception.what() << "\n";
    return 5;
  }
}
