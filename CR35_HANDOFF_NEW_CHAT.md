# CR35 项目新对话交接

更新时间：2026-12-17  
工作目录：D:\code\CR35  
目标型号：CR35-35/2.2C，单机械臂；当前工作均为Windows本机离线仿真。

## 当前任务目标

当前进行任务3“降低终点预检延迟”。用户明确指定候选预检只检查Link7坐标原点与M6碰撞几何的接触，不检查人体胶囊、工具体积、其他连杆或其他工装。

该规则与任务清单原始“不得关闭检测、需证明保守等效”的要求不同。执行时遵从用户最新要求做独立点判据实验，但必须说明规则的狭窄范围和安全限制，不能声称原任务3完整验收通过。本次只做任务3，不进入后续任务。

## 任务1状态

任务1统一C++运动核心的历史报告判定为仿真验收通过。VS2022 x64 Release构建、核心契约测试、E组60轨迹逐点对照通过。真实机器人、编码器和硬实时未验证。

- 报告：CR35_DSAC/runs/cr35_next/01/d7d8975bfe90/RESULTS.md
- 哈希归档：CR35_DSAC/runs/cr35_next/01/d7d8975bfe90/archive.json

## 任务2状态

任务2输入TTL=1秒，模拟机器人反馈年龄上限50 ms，控制周期缺口保护5 ms。无几何预检60秒组有三次运行超过60秒，另有一次约31秒后保护停止；追加测试约60.484秒完成。动作丢失和人体帧超时注入可制动等待并恢复。活动段反馈中断会锁存停止。所有结论仅限本机仿真。

- 报告：CR35_DSAC/runs/cr35_next/02/task2_ttl1s_acceptance_20261217/RESULTS.md
- TTL相关代码：controller/next/include/cr35_next/safe_mailbox.hpp、controller/next/src/core.cpp、controller/next/task2/closed_loop_sim.cpp、tools/cr35_next/task2/channels.py

## 任务3基线

检查过以下E组归档文件：

- CR35_DSAC/runs/jerk_sweep20/protocol.json
- CR35_DSAC/runs/jerk_sweep20/RESULTS.md
- CR35_DSAC/runs/jerk_sweep20/E/timing_summary.csv
- CR35_DSAC/runs/jerk_sweep20/E/feedback/summary.json

tools/cr35_next/baseline.py通过82项SHA-256检查，E组jerk=100 rad/s³。冻结Actor是v5第20,000步、95维观测、六维joint_delta、每轴0.03 rad、10 Hz，E组速度/加速度/jerk为1/2/100。

旧报告中首次定位59/59超过100 ms，中位约202.06 ms。新增计时原型测得74次首次定位全超100 ms，中位461.2 ms、最大2.23秒。Python方法包装本身有计时开销，因此此数据用于瓶颈定位，不能与旧结果直接等同。

基线报告：CR35_DSAC/runs/cr35_next/03/precheck_baseline_20261217/RESULTS.md

## 用户指定点判据实验

代码在tools/cr35_next/task3/profile_preflight.py。endpoint_origin_hits_m6()使用半径1微米球作为PyBullet点查询代理，在Ruckig采样点逐点检查Link7原点与M6几何体。

完整E组60回放及报告位于：

CR35_DSAC/runs/cr35_next/03/point_m6_origin_20261217_152323/

结果摘要：

- 60条轨迹完成，E组基线结果和终止点匹配57/60。
- 三条差异均为701000051持续阻挡场景，基线成功，新点判据实验中超时。
- 点判据调用641次，命中366次、未命中275次。
- 耗时P50 27.71 ms、P95 79.95 ms、P99 116.95 ms、最大201.09 ms；18/641超过100 ms。
- 仿真执行评分仍记录3次工具与人体接触，说明点原点-M6规则没有覆盖这些碰撞。
- 离散采样和点代理不能证明采样点之间无碰撞，不能称为全臂或工具安全验证。

报告：CR35_DSAC/runs/cr35_next/03/point_m6_origin_20261217_152323/RESULTS.md  
明细：replay/profile.csv、replay/replay_comparison.csv、replay/replay/pass_goal_<delay>/

## 未完成项与硬约束

- 任务3的100 ms零超期指标未通过，点M6规则仍18次超100 ms、最大201.09 ms。
- 尚未验证静态缓存、包围体筛选、批量FK等优化。
- 尚未完成预检期间人体或版本更新并发注入矩阵。
- 优化不得改变用户指定的点M6检查语义或无证据跳过轨迹采样点。
- 不连接真实机械臂，不上电、不发送实机运动目标。
- 不修改DSAC模型/权重、历史基准、原始SDK或归档数据。
- 新代码只放controller/next或tools/cr35_next，新结果使用CR35_DSAC/runs/cr35_next/03/<唯一目录>。
- 不得声称任务3完成，除非实测满足验收；未通过则停留在任务3并如实报告。

## 新对话建议首步

完整阅读D:\code\CR35\CR35_NEXT_TASKS.md任务3。检查点判据实现和60条数据，确认历史文件未改动。随后只在独立任务3代码里探索降低Link7原点-M6查询成本的实现，重放全部60条E轨迹，对照逐回合决策，并报告耗时分位数、超100 ms数量和判定差异。
