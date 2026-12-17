"""离线检查阶段一的人体观测契约与坐标变换。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cr35_runtime.calibration import estimate_camera_to_robot, validate_rigid_transform
from cr35_runtime.human_state import HumanObservation, transform_point


def main():
    rotation = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = [1.0, 2.0, 0.5]
    validated = validate_rigid_transform(transform)
    result = transform_point([1.0, 0.0, 0.25], validated)
    assert np.allclose(result, [1.0, 3.0, 0.75])

    camera_points = np.array([
        [0.0, 0.0, 0.0], [0.2, 0.0, 0.0],
        [0.0, 0.3, 0.0], [0.0, 0.0, 0.4],
        [0.1, 0.2, 0.3],
    ])
    robot_points = (rotation @ camera_points.T).T + [1.0, 2.0, 0.5]
    estimated, fit_metrics = estimate_camera_to_robot(camera_points, robot_points)
    assert np.allclose(estimated, transform, atol=1e-10)
    assert fit_metrics["fit_max_error_m"] < 1e-10

    observation = HumanObservation(
        sequence_id=1,
        track_id=0,
        capture_time_s=10.0,
        publish_time_s=10.02,
        frame_id="cr35_35_base",
        position_m=result,
        velocity_mps=(0.0, 0.1, 0.0),
        confidence=0.9,
        valid=True,
    )
    observation.validate()
    assert observation.is_fresh(now_s=10.05, max_age_s=0.1)
    assert not observation.is_fresh(now_s=10.2, max_age_s=0.1)
    assert observation.to_dict()["track_id"] == 0

    invalid_transform = transform.copy()
    invalid_transform[0, 0] = 2.0
    try:
        validate_rigid_transform(invalid_transform)
    except ValueError:
        pass
    else:
        raise AssertionError("非刚体外参未被拒绝")

    print("PASS stage1_schema")
    print("PASS stage1_rigid_transform")
    print("PASS stage2_calibration_estimator_synthetic")
    print("PASS stage1_freshness_gate")
    print("PASS stage1_invalid_transform_rejected")


if __name__ == "__main__":
    main()
