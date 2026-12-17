# CR35-35/2.2C 底层控制与联合仿真

从 D:\code\CR35 根目录构建。Windows x64 Release 使用 VS 2022、xCoreSDK-CPP v0.7.1 和已安装的 Ruckig 0.15.3 C++ 库。CMake 变量 XCORE_ROOT 和 RUCKIG_ROOT 分别指向 SDK 根目录和含 include/ruckig、lib/ruckig.lib 的目录。联合仿真需要本机 DSAC2.0 环境、原 DSAC-v2 代码、v5 冻结数据与工作站模型。

## 快速验证

~~~powershell
Set-Location D:\code\CR35
$bin = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
$py = 'C:\Users\15853\anaconda3\envs\DSAC2.0\python.exe'
& "$bin\cmake.exe" -S . -B build -G "Visual Studio 17 2022" -A x64
& "$bin\cmake.exe" --build build --config Release --parallel 4
& "$bin\ctest.exe" --test-dir build -C Release --output-on-failure
& $py -X utf8 tools\replay_policy_ipc.py
& $py -X utf8 tools\check_ruckig_replay.py
~~~

CTest 检查完整目标、六轴约束、超时制动、轨迹中途超限、跟踪异常、反馈失效、随机轨迹和 Windows 共享内存。跨进程测试需要 CMake 找到 Python 解释器。随机轨迹 CSV 写入 build/controller，time_s 是更新后的仿真时刻，target_time_s 是该目标发布的仿真时刻。真实策略回环只启动 cr35_ipc_simulation.exe，回放 20 次决策并检查收不到后续动作时的减速结果。测试程序不连接机械臂。

## 数据与控制流程

1. Python 的 Policy 以 95 维 float32 观测作确定性推理。六维归一化输出按 J1 到 J6 排列。SharedControl 以第一帧读取当前动作时的关节角为基准，按 q_goal = q + 0.03 × action 计算一次绝对目标。重复读同一序号时沿用目标和原时间戳。
2. JointControlCycle::tick 每 1 ms 检查反馈、与上一参考的跟踪偏差、序号、目标位置和有效期。读取竞争时沿用有效期内的完整快照。目标过期、显式停止或通道失效进入制动，制动期间锁定，需新会话恢复。
3. RuckigJointTrajectory 首次使用实测位置和速度，起始加速度假定为零。正常周期以 pass_to_input 连续推进，替换完整目标，目标速度和加速度为零。制动使用速度接口、各轴独立减速，目标速度和加速度归零。重新规划时核对整段位置极值。
4. SafetySupervisor::check_output 检查六轴位置、相邻参考步长、速度、加速度、jerk 及离散变化。拒绝超限输出，故障后锁定。实机适配器只把通过检查的位置交给 SDK。异常时使用上一有效参考或启动前已检查的角度并标记 setFinished，SDK 循环异常时尝试 stopMove。
5. RealtimeJointPositionDriver::run 提供 SharedControl、进程内邮箱及目标读取函数三个入口。共享内存入口检查人体有效性和采集年龄。通用邮箱入口只接收已生成的关节目标，调用方承担人体观测的处理。实机驱动以库函数提供，状态监视程序独立运行。

## Windows 共享内存

使用同一用户会话的 Local 命名映射，通道名带自选 session 前缀。每个通道只有一个写入进程，使用带版本号的原子快照。头部为两个 64 位字，分别保存协议签名及载荷大小、写入版本。消息使用 uint64 序号、单调时间戳（ns）、有效标志和 float64 数组。序号从 1 开始，同会话内严格递增。新实验使用新 session。Python 和 C++ 共用 cr35_ipc.dll 的时钟。相机采集时即需打时间戳，沿用原采集时刻。

|通道|方向|内容|设计周期|
|---|---|---|---|
|DSAC_ACTION|Python → C++|6 维归一化增量、序号、生成时间、有效性|100 ms|
|HUMAN_STATE|Python → C++|头、左肩、右肩、左肘、右肘、左手、右手的 XYZ 和速度，单位 m、m/s，采集时刻、有效性|约 100 ms|
|ROBOT_STATE|C++ → Python|六轴 q、dq、ddq，单位 rad、rad/s、rad/s²，控制阶段、已接收动作序号和有效性|每个控制周期写入，Python 每次决策取最新帧|

Python 示例见 ../tools/replay_policy_ipc.py。相机与策略分进程时，分别用 writers=('HUMAN_STATE',) 和 writers=('DSAC_ACTION',) 打开已有会话。人体坐标须与仿真世界坐标和基座标定一致。waiting 阶段加速度为占位零值，实时态读取 ddq_m。SDK 读数时间使用主机读取时刻，无法独立证明控制柜源帧年龄。动作序号表示已接收，是否执行还需核对返回状态。仅有数据有效性检查，在线实机侧尚缺独立的几何避障保护。

## 重现实验

[四组结果与统计口径](../CR35_DSAC/runs/ruckig_comparison/RESULTS.md) · [原始 128 场景](../CR35_DSAC/runs/ruckig_comparison/paired.csv) · [200 个研究场景](../CR35_DSAC/runs/ruckig_comparison/holdout/paired.csv)

沿用上面的 $py。选择新输出目录复现，已完成的实验按二进制和源码哈希核对。单独重建 DLL 可能改变二进制哈希。原实验使用的 DLL 与制动工具保存在 runs/ruckig_comparison/runtime，复核已有报告只需执行 report_ruckig.py。训练分区和评估分区分别来自 v5/data 的 train、validation、test。保留原 cr35_env.py、v5 和 long500k。

~~~powershell
$result = "D:\code\CR35\CR35_DSAC\runs\ruckig_repeat"
& $py -X utf8 CR35_DSAC\evaluate_ruckig.py A B A_dense --output $result
& $py -X utf8 CR35_DSAC\finetune_ruckig.py --output $result --steps 5000 --seed 101
& $py -X utf8 CR35_DSAC\evaluate_ruckig.py C D --output $result
& $py -X utf8 CR35_DSAC\evaluate_ruckig_holdout.py A B C D --output $result
& $py -X utf8 CR35_DSAC\audit_ruckig_arrivals.py --output $result --split validation
& $py -X utf8 CR35_DSAC\audit_ruckig_arrivals.py --output $result --split test
& $py -X utf8 CR35_DSAC\verify_ruckig_stop.py --output $result
python -X utf8 CR35_DSAC\plot_ruckig_comparison.py --output $result
python -X utf8 CR35_DSAC\report_ruckig.py --output $result
~~~

联合仿真调用 cr35_sim.dll，一次生成最多 100 个参考状态，Python 逐毫秒更新机器人和人体并检测接触，碰撞时只计入执行前缀。仿真各轴速度、加速度、jerk 上限为 1、2、10，步长上限 0.001 rad，跟踪容差 0.01 rad，目标和状态时限 150、5 ms。独立通信压力测试使用 250、50、500 ms 作为动作、周期和人体时限。所有数值只用于软件验证。硬件参数需实测，状态字段、机型字符串、SDK 滤波和停止行为也需实机复核。

每组保存逐场景 JSON、episodes.csv 和 summary.json。验证场景 701000000、701000030、701000066、701000103 的 NPZ 保存 observations、actions、goal_rad、time_s、controller_q_v_a_j（采样点 × 位置/速度/加速度/jerk × 六轴）。A 组的 1 ms 数据来自分段线性重采样。braking 下的 CSV 为首次成功后立即制动的附加复查，首次接触即终止，接触行的误差为接触时的值。
