# CR35-35/2.2C DSAC simulation baseline

The default configuration runs a kinematic simulation of the CR35 workcell.
The actor supplies six normalized joint increments. The environment applies
`clip(q + 0.03 * action, joint_limits)` in radians every 100 ms, with six
collision samples per action. Sensor noise and delays are disabled.

The 95 observation values use these zero-based Python slices.

| Slice | Feature |
| --- | --- |
| 0:12 | Joint positions and velocities normalized by axis limits |
| 12:18 | Position error / 2.5 m and rotation vector / π |
| 18:39 | World XYZ / 2.5 m for head, L/R shoulders, L/R elbows, L/R hands |
| 39:60 | Keypoint differences / elapsed time / 2.5 m/s, zero on reset |
| 60:67 | Signed capsule gaps / 2.5 m, clipped to [-1, 1] |
| 67:88 | Seven world XYZ unit vectors from robot axis to human axis, zero at coincidence |
| 88:94 | Previous normalized action |
| 94 | Remaining episode fraction |

Groups follow link1 through link7, with the fixed base included in group 1.
Each group reports its smallest axis distance minus both radii. The torso
extends 0.485 m down from the shoulder midpoint along world -Z. Its radius
is 0.17 m. Head radius is 0.09 m and arm radii are 0.04 m. These are
configurable simulation approximations. The seven keypoints cover the upper
body. Full human collision geometry also includes the legs.

The two targets are 5 mm outward along the axes of hole1 and hole2. A
successful episode ends within 3 mm and 2 degrees without a detected collision.
Training screens the six straight demonstrations at startup. A demonstration
must succeed and keep more than 0.20 m capsule clearance. All three human
profiles and both holes remain available at reset. The reward uses the
minimum sampled gap over the step, including its start (`info["d_min_m"]`).
The observation reports the final pose (`info["current_d_min_m"]`).
PyBullet and FCL determine collision termination, with the original concave
STL triangles for link7. Saved older configs without `capsule_distance`
use their original point features. The 95-input policy requires new weights.

## Run

Use the DSAC2.0 environment with PyTorch, PyBullet, PyYAML, SciPy, TensorBoard,
and `python-fcl==0.7.0.6`. In PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\code\CR35\CR35_DSAC\start_training_logged.ps1
```

The default run trains for 2,000 steps with seed 100 in a new output directory
under `runs`. The directory contains stdout and stderr logs, the process exit
code, checkpoint weights, TensorBoard events, reference validation and policy
evaluations on the configured profiles.
`-ResumeCheckpoint` loads compatible weights and starts fresh optimizer and
replay state.
