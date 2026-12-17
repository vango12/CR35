# CR35 离线控制器与原 DSAC 配对仿真

[结果报告](../../CR35_DSAC/runs/frozen20/RESULTS.md) · [主实验清单](../../CR35_DSAC/runs/frozen20/factorial/protocol.json)

本独立 CMake 工程使用控制器原有动作适配器和逐周期输出检查、SDK 目录下的 Eigen 头文件及 Ruckig 0.15.3。无机器人对象或 xCore 连接。未修改原 SDK、DSAC、原有共享内存、原在线控制器或旧实验。

## 接口与时序

- [planner.py](planner.py) 从 DSAC 环境每回合读取一次 Link7 的世界坐标目标，顺序为 x、y、z（米）和四元数 x、y、z、w。基座与仿真世界对齐。按同一份 URDF 解析 6 个局部 Z 轴关节和第 7 个固定变换。目标来自环境的任务定义，Actor 只输出 J1 至 J6 的归一化增量。
- [terminal_controller.cpp](terminal_controller.cpp) 提供离线 C 接口 `cr35_plan`。每次输入一个 3×6 初态、六维动作、目标位姿、上下限和运动学变换。关节量单位为弧度和秒。模式 0 与 1 使用 β 为 0 和 0.5，模式 2 与 3 另启用终点 IK，模式 4 从当前状态直接制动。每次分别返回 100 个在途样本、在途末状态的制动轨迹、可用的终点轨迹和诊断量。外部必须按 [planner.py](planner.py) 的连续 float64 数组尺寸分配输出。该批处理接口只供离线仿真。
- 每个新动作求一次 q_local = q + 0.03u，v_local = β × 0.03u / 0.1，a_local = 0。仿真按 1 ms 采样，完整继承 q、dq、ddq。局部段在 100 ms 更新时允许非零速度和加速度。若局部轨迹短于本次决策周期，沿 Ruckig 末状态外推至该周期结束，检查所有实际输出。制动时显式令目标速度和加速度为零，逐轴独立停止。
- 平移误差小于 0.25 m 且姿态误差小于 0.55 rad 时，从当前构型启动阻尼最小二乘 IK。每轴限于当前值 ±0.24 rad 与关节限位交集。最多迭代 15 次，允许残差小于 0.3 mm 和 0.002 rad。令 Δ = q_f − q，ρ = (q_stop − q)·Δ / (Δ·Δ + 10⁻¹⁶)。q_stop 为再执行本轮动作 100 ms 后制动到静止的预测结果。ρ ≥ 0.75 或立即定位用时 ≤ 0.50 s 时，提议从当前状态直接前往 (q_f,0,0)。该投影仅辅助切换，不能保证各轴均不超调。
- [experiment.py](experiment.py) 在 Python 仿真环境进行几何检查和轨迹选择。首次切入定位前逐毫秒预检整条末段的自碰撞和工位接触。每 100 ms 用已观测的七关键点及后向差分速度，按观测年龄加预演时间作等速外推，按 10 ms 间隔及末点检查余下末段的人体胶囊重叠。否决后从当前状态制动并在下一决策时刻重新评估。正常定位直接执行已检查的末段剩余样本，避免二次求解变化。未启用定位的组在进入容差后按之前预演的制动轨迹停止。所有组实际执行过程逐毫秒用真值检查碰撞。
- 普通在途阶段只计算关节制动预览，人体风险主要依赖冻结策略。没有全程预测式安全过滤，未建模伺服误差、时间抖动、真实负载、丢帧或保护停机。不能将本实验作为人与实机共域运行的依据。

## Windows 复核

本机依赖 VS 2022、DSAC2.0 Python、已有资产与原对照 DLL `build/controller/Release/cr35_sim.dll`。直接校验现有结果无需重新训练或重建。保留默认 Python 断言。

```powershell
Set-Location D:\code\CR35
$python = 'C:\Users\15853\anaconda3\envs\DSAC2.0\python.exe'
& $python -B controller/terminal/test_terminal.py
& $python -B controller/terminal/verify_results.py
& $python -B controller/terminal/distance_summary.py
```

在现有工作区用独立构建目录重新编译和测试，不改变已归档二进制文件的哈希。

```powershell
$bin = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
& "$bin\cmake.exe" -S controller/terminal -B build/frozen20_check -G "Visual Studio 17 2022" -A x64 "-DPython3_EXECUTABLE=$python"
& "$bin\cmake.exe" --build build/frozen20_check --config Release --parallel 4
& "$bin\ctest.exe" --test-dir build/frozen20_check -C Release --output-on-failure
```

## 重新仿真

`experiment.py` 默认读取 `build/frozen20/Release/cr35_terminal.dll`。当前结果已完整保留。按下列命令可在同一台机器重新计算 240 个 Ruckig 回合，复用现有 60 个线性基线。新目录可用于核对相同输入的重复性，断点恢复时会检查实现、权重、参数和轨迹文件哈希。

```powershell
$rerun = Join-Path 'CR35_DSAC\runs\frozen20' ('repeat_' + [guid]::NewGuid().ToString('N'))
& $python -B controller/terminal/experiment.py --out $rerun --workers 6
& $python -B controller/terminal/verify_results.py --root $rerun
& $python -B controller/terminal/contact_audit.py --root $rerun
```

首次在项目副本中从头复算时，将上面两个构建目录参数 `build/frozen20_check` 改为 `build/frozen20`，在无旧 frozen20 结果的新副本中依次执行下列脚本。默认目录有归档结果时，基线、统计和绘图会重新写入同名文件。不同 DLL 不能沿用已有的主实验协议。

```powershell
& $python -B controller/terminal/cohort.py
& $python -B controller/terminal/linear_delay.py
& $python -B controller/terminal/experiment.py --workers 6
& $python -B controller/terminal/verify_results.py
& $python -B controller/terminal/contact_audit.py
& $python -B controller/terminal/geometry_check.py
& $python -B controller/terminal/check_clearance.py
& $python -B controller/terminal/distance_summary.py
& $python -B controller/terminal/plot_results.py
```

## 轨迹格式

每条 Ruckig 轨迹的 NPZ 文件含 `q_v_a_j`，形状为 N×4×6。第 0 行是第 1 ms，四个通道依次是位置、速度、加速度、jerk。另存初始关节角、目标位姿、观测、每次决策时的真值骨架、连杆位置、否决记录和 `decision`。决策矩阵的 41 列依次对应 [示例输入 CSV](../../CR35_DSAC/runs/frozen20/factorial/sample_10hz.csv) 的前 41 列。阶段 0 为在途，1 为定位，2 为否决后制动。进入定位后仍记录策略和在途候选，但执行已选末段；ik_ticks 为 0 表示本次无可用 IK 候选。线性组保留原工程的 `controller_q_v_a_j` 格式。
