// Replay previously logged normalized actions, then request a bounded stop.
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include "cr35/controller/safety_supervisor.hpp"
#include "cr35/controller/dsac_action_adapter.hpp"

using namespace cr35::controller;
using namespace std::chrono_literals;
namespace {
Joints fill(double x) {
  Joints result;
  result.fill(x);
  return result;
}
void read_six(Joints &values) {
  for (auto &v : values) if (!(std::cin >> v)) throw std::runtime_error("missing replay value");
}
}

int main() try {
  JointState state{};
  state.valid = true;
  read_six(state.position_rad);
  JointLimits limits;
  read_six(limits.lower_rad);
  read_six(limits.upper_rad);
  int count = 0;
  if (!(std::cin >> count) || count < 1 || count > 160) throw std::runtime_error("bad length");
  SafetySupervisor supervisor({limits,fill(.001),fill(.01),150ms,50ms});
  RuckigJointTrajectory generator({fill(1),fill(2),fill(10)});
  JointControlCycle controller(supervisor,generator);
  DsacJointDeltaAdapter adapter({"offline-stop", "CR35-35/2.2C", "joint_delta", "normalized",
                                  95, 6, fill(-1),fill(1),fill(.03)});
  std::cout << std::setprecision(17);
  auto step = [&](const JointTarget *goal, bool stop) {
    const auto result = controller.tick(state,goal,state.received_at,stop);
    if (result.phase == Phase::fault) throw std::runtime_error(std::string(result.reason));
    state.position_rad = result.sample.position_rad;
    state.velocity_rad_s = result.sample.velocity_rad_s;
    state.received_at += 1ms;
    return result;
  };
  for (int i = 0; i < count; ++i) {
    Joints action;
    read_six(action);
    const auto target = adapter.to_joint_target(i+1,state.received_at,state.position_rad,action);
    for (int k = 0; k < 100; ++k) step(k==0 ? &target : nullptr,false);
  }
  auto emit = [](const RuckigSample &s) {
    for (const auto *v : {&s.position_rad, &s.velocity_rad_s,&s.acceleration_rad_s2})
      for (double x : *v) std::cout << x << ' ';
    std::cout << '\n';
  };
  emit(controller.last_accepted());
  for (int k=0; k<5000; ++k) {
    const auto result = step(nullptr,true);
    emit(result.sample);
    if (result.phase == Phase::stopped) return 0;
  }
  throw std::runtime_error("brake did not finish");
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
