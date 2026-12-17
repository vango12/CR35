"""读取并校验实测相机到机器人基坐标系的刚体变换。"""

import json
from pathlib import Path

import numpy as np


def validate_rigid_transform(matrix, orthogonality_tolerance=1e-3):
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("外参必须是有限的4x4矩阵")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("外参最后一行必须为[0, 0, 0, 1]")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3),
                       atol=orthogonality_tolerance):
        raise ValueError("外参旋转部分不是正交矩阵")
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=orthogonality_tolerance):
        raise ValueError("外参旋转矩阵行列式必须接近+1")
    return transform


def load_camera_to_robot(path):
    """读取带有实测元数据的JSON外参文件，不提供默认或单位矩阵。"""
    calibration_path = Path(path)
    with calibration_path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("status") != "validated_from_measurement":
        raise ValueError("标定文件未标记为实测验证")
    if payload.get("source_frame") != "camera":
        raise ValueError("source_frame必须为camera")
    if payload.get("target_frame") != "cr35_35_base":
        raise ValueError("target_frame必须为cr35_35_base")
    if payload.get("length_unit") != "m":
        raise ValueError("length_unit必须为m")
    if not payload.get("calibration_date") or not payload.get("method"):
        raise ValueError("标定文件必须记录日期和标定方法")
    return validate_rigid_transform(payload.get("camera_to_robot"))


def estimate_camera_to_robot(camera_points_m, robot_points_m):
    """用对应点的Kabsch算法估计刚体外参，返回变换和拟合误差。"""
    camera = np.asarray(camera_points_m, dtype=np.float64)
    robot = np.asarray(robot_points_m, dtype=np.float64)
    if camera.ndim != 2 or camera.shape[1] != 3 or camera.shape != robot.shape:
        raise ValueError("两组标定点必须具有相同的N×3形状")
    if camera.shape[0] < 4 or not np.isfinite(camera).all() or not np.isfinite(robot).all():
        raise ValueError("至少需要4组有限的3D对应点")
    if np.linalg.matrix_rank(camera - camera.mean(axis=0)) < 3:
        raise ValueError("相机标定点必须在三维空间中充分分布，不能共面或共线")

    camera_center = camera.mean(axis=0)
    robot_center = robot.mean(axis=0)
    covariance = (camera - camera_center).T @ (robot - robot_center)
    left, _, right_t = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(right_t.T @ left.T)
    rotation = right_t.T @ correction @ left.T
    translation = robot_center - rotation @ camera_center

    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    validate_rigid_transform(transform)
    fitted = (rotation @ camera.T).T + translation
    errors = np.linalg.norm(fitted - robot, axis=1)
    return transform, {
        "fit_rms_error_m": float(np.sqrt(np.mean(errors ** 2))),
        "fit_max_error_m": float(np.max(errors)),
        "point_count": int(camera.shape[0]),
    }
