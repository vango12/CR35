"""根据人工测得的相机/机器人对应点估计外参，结果默认保持待验证状态。"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

sys_path_root = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(sys_path_root))

from cr35_runtime.calibration import estimate_camera_to_robot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("correspondences", type=Path,
                        help="JSON文件，含camera_points_m和robot_points_m两个N×3数组")
    parser.add_argument("output", type=Path, help="输出待验证外参JSON")
    args = parser.parse_args()

    with args.correspondences.open("r", encoding="utf-8") as stream:
        source = json.load(stream)
    transform, errors = estimate_camera_to_robot(
        source.get("camera_points_m"), source.get("robot_points_m"))
    result = {
        "status": "estimated_pending_independent_validation",
        "source_frame": "camera",
        "target_frame": "cr35_35_base",
        "length_unit": "m",
        "method": "Kabsch rigid alignment from measured 3D point correspondences",
        "estimate_time_utc": datetime.now(timezone.utc).isoformat(),
        "camera_to_robot": transform.tolist(),
        "fit_errors": errors,
        "source_file": str(args.correspondences.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote pending calibration: {args.output}")
    print(json.dumps(errors, indent=2))
    print("Independent validation is still required before runtime loading.")


if __name__ == "__main__":
    main()
