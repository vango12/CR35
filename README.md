# CR35-35 DSAC 分层控制原型

现有工程包括人体状态与坐标变换、C++ 单周期控制、Windows 共享内存和 DSAC 联合仿真。[离线运行与接口说明](controller/README.md) · [四组对照结果](CR35_DSAC/runs/ruckig_comparison/RESULTS.md)

## 模块阶段

1. `cr35_runtime/human_state.py` 定义人体观测结构、有效性检查和坐标变换。
2. `cr35_runtime/calibration.py` 读取并验证相机到机器人基坐标系的外参。没有实测外参文件时拒绝变换。
3. `tools/validate_stage1.py` 用合成点验证刚体变换、无效观测和数据年龄规则。

4. `controller` 提供目标检查、Ruckig、输出检查、SDK 驱动库和独立仿真程序。
5. `cr35_runtime/shared_memory.py` 和 `policy_inference.py` 提供三通道通信与 95 维策略推理。
6. `CR35_DSAC/cr35_ruckig_env.py` 复用 v5 仿真任务，执行 10 Hz 决策和 1 ms 轨迹采样。

相机标定、真实状态来源、运动参数、跟踪误差及硬件停机响应仍待实机验证。工程默认测试均为离线入口。

## 验证第一阶段

在包含 NumPy 的 Python 环境运行：

```powershell
python tools/validate_stage1.py
```

此验证只覆盖数据结构和矩阵计算，不代表相机、机器人或人体避障已经通过验证。

## 坐标约定

- 长度单位为米，时间戳使用主机单调时钟秒。
- `camera_to_robot` 为 4x4 齐次矩阵，满足 `p_robot = R * p_camera + t`。
- 标定文件必须由实测生成。禁止以单位矩阵或姿态代码中的固定轴交换代替相机外参。
- 观测超过配置时限即无效。预测数据必须显式标记，不能作为新鲜传感器测量。
