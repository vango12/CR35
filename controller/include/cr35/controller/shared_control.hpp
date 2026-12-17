#pragma once

#include "cr35/controller/dsac_action_adapter.hpp"
#include "cr35/controller/safety_supervisor.hpp"
#include "cr35/controller/shared_memory_bridge.hpp"
#include <mutex>

namespace cr35::controller {

class SharedControl {
 public:
  SharedControl(const std::string &session, const DsacJointDeltaAdapter &adapter,
                std::chrono::milliseconds human_timeout, bool create);
  ~SharedControl();
  SharedControl(const SharedControl &) = delete;
  SharedControl &operator=(const SharedControl &) = delete;

  // receive() and publish() may run on separate workers. Serialize their
  // shared sequence and brake-state access here.
  bool receive(const Joints &measured, JointTarget &target);
  void publish(const JointState &state, const Joints &acceleration, Phase phase);
  const HumanFrame &human() const noexcept { return human_; }
  bool should_brake() const noexcept { return brake_; }
  std::uint64_t action_sequence() const noexcept { return action_sequence_; }

 private:
  void close() noexcept;
  void *action_map_{}, *robot_map_{}, *human_map_{};
  DsacJointDeltaAdapter adapter_;
  std::chrono::milliseconds human_timeout_;
  HumanFrame human_{};
  JointTarget target_{};
  std::uint64_t action_sequence_{}, robot_sequence_{};
  bool brake_{};
  std::mutex mutex_;
};

}  // namespace cr35::controller
