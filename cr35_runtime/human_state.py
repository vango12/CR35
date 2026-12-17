"""与人体检测器、DSAC规划器和机器人安全监督器共享的数据结构。"""

from dataclasses import asdict, dataclass
from typing import Optional, Tuple
import math

import numpy as np


@dataclass(frozen=True)
class HumanObservation:
    """单个人体的最新观测，坐标采用指定参考系，长度单位为米。"""

    sequence_id: int
    track_id: int
    capture_time_s: float
    publish_time_s: float
    frame_id: str
    position_m: Tuple[float, float, float]
    velocity_mps: Tuple[float, float, float]
    confidence: float
    valid: bool
    predicted: bool = False
    prediction_horizon_s: float = 0.0
    invalid_reason: Optional[str] = None

    def validate(self) -> None:
        if self.sequence_id < 0 or self.track_id < 0:
            raise ValueError("sequence_id和track_id必须为非负整数")
        if not self.frame_id:
            raise ValueError("frame_id不能为空")
        values = (*self.position_m, *self.velocity_mps,
                  self.capture_time_s, self.publish_time_s,
                  self.confidence, self.prediction_horizon_s)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("人体观测不得包含NaN或无穷值")
        if len(self.position_m) != 3 or len(self.velocity_mps) != 3:
            raise ValueError("position_m和velocity_mps必须为三维向量")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence必须位于[0, 1]")
        if self.publish_time_s < self.capture_time_s:
            raise ValueError("publish_time_s不能早于capture_time_s")
        if self.prediction_horizon_s < 0.0:
            raise ValueError("prediction_horizon_s不能为负数")
        if self.valid and self.invalid_reason:
            raise ValueError("有效观测不能携带invalid_reason")
        if not self.valid and not self.invalid_reason:
            raise ValueError("无效观测必须说明invalid_reason")

    def age_s(self, now_s: float) -> float:
        """返回观测年龄；负值表示时钟或时间戳错误。"""
        age = float(now_s) - self.capture_time_s
        if not math.isfinite(age) or age < 0.0:
            raise ValueError("当前时间必须是有限值且不早于采集时间")
        return age

    def is_fresh(self, now_s: float, max_age_s: float) -> bool:
        if max_age_s <= 0.0:
            raise ValueError("max_age_s必须大于0")
        return self.valid and self.age_s(now_s) <= max_age_s

    def to_dict(self) -> dict:
        self.validate()
        return asdict(self)


def transform_point(position_m, camera_to_robot: np.ndarray) -> Tuple[float, float, float]:
    """使用4x4齐次变换把相机坐标点转换到机器人基坐标系。"""
    point = np.asarray(position_m, dtype=np.float64)
    transform = np.asarray(camera_to_robot, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("position_m必须是有限的三维坐标")
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("camera_to_robot必须是有限的4x4矩阵")
    homogeneous = transform @ np.append(point, 1.0)
    if abs(homogeneous[3]) < 1e-12:
        raise ValueError("变换后的齐次坐标无效")
    result = homogeneous[:3] / homogeneous[3]
    return tuple(float(value) for value in result)
