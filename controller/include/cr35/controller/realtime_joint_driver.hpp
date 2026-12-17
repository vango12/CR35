#pragma once

#include <atomic>
#include <functional>

#include "cr35/controller/latest_target_mailbox.hpp"
#include "cr35/controller/ruckig_joint_trajectory.hpp"
#include "cr35/controller/safety_supervisor.hpp"
#include "cr35/controller/shared_control.hpp"
#include "rokae/robot.h"

namespace cr35::controller {

// The reader must be non-blocking and return the newest complete target only.
using LatestTargetReader = std::function<bool(JointTarget &)>;

class RealtimeJointPositionDriver {
 public:
  void run(rokae::xMateRobot &robot, const SafetySupervisor &supervisor,
           SharedControl &channels, const std::atomic_bool &stop_requested,
           RuckigJointTrajectory &trajectory);
  void run(rokae::xMateRobot &robot,
           const SafetySupervisor &supervisor,
           LatestTargetReader read_latest_target,
           const std::atomic_bool &stop_requested,
           RuckigJointTrajectory &trajectory);

  void run(rokae::xMateRobot &robot,
           const SafetySupervisor &supervisor,
           LatestTargetMailbox &mailbox,
           const std::atomic_bool &stop_requested,
           RuckigJointTrajectory &trajectory);

 private:
  void run_session(rokae::xMateRobot &, const SafetySupervisor &, LatestTargetReader,
                   SharedControl *, const std::atomic_bool &, RuckigJointTrajectory &);
};

}  // namespace cr35::controller
