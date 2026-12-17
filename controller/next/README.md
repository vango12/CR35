# CR35 Next — 离线轨迹预演与批准游标

这个库只用于E组离线回放。它不含xCore SDK依赖，不连接设备。它提取E组的6轴URDF正运动学、局部IK、Ruckig边界处理、状态时序和制动逻辑。原E组源码、在线驱动、DSAC模型、共享内存协议和SDK没有被修改。

## 分层接口

1. Planning owner 在10 Hz决策边界调用 Planner.preview。它做目标适配，计算100 ms动作前缀、从该前缀末状态开始的制动预测、局部IK和候选终点轨迹。固定数组在Planner实例内复用。
2. 几何检查或安全审查使用返回的同一 sequence 对候选作一次批准或否决。批准依赖原始参考起点匹配。否决则必须使用决议当刻的最新参考状态重新生成制动前缀。
3. Cursor.activate 只接受单调sequence、未过期、起始状态匹配的Block。Cursor.tick 每次检查实测反馈与最后接受的参考误差、反馈年龄、周期、软限位、速度、加速度、jerk和步长，再发下一个已检查样本。它不调用规划器、IK、几何或Python。
4. 轨迹剩余或过期时，cursor拒绝推进。消费者随后需要显式取得新的经过审核/安全确认的轨迹。Terminal hold只在终点块明确terminal_end后保持已停稳位置，并逐tick监控状态及周期，不能把等待中的机器人当作已保护。

接口定义在 include/cr35_next/core.hpp，实现在 src/core.cpp。src/bridge.cpp是专用离线Python桥。它使用虚拟单调时钟和理想反馈，供E场景回放对照，不是硬件驱动。

## 时间戳约定

Clock::time_point统一来自steady_clock或同一虚拟steady时钟。Action把human_observation时间和动作生成时间分开传入。转换出的绝对关节目标以接收动作时的测量位置锚定一次，参考状态记录预期的实际轨迹衔接点。实机需把共享内存中的外部ns时间戳在接收边界映射到本机steady_clock域，记录映射误差，禁止直接假设两个进程或主机时钟同源。

## E组固定值

- joint_delta 6轴，归一化输入范围[-1,1]，位置尺度0.03 rad。
- beta=0.5，目标速度0.15u rad/s，目标加速度0。
- 最大速度1 rad/s，最大加速度2 rad/s²，最大jerk 100 rad/s³。
- 分析周期0.1 s，Ruckig输出周期0.001 s。
- terminal IK容差0.3 mm和0.002 rad，候选门槛0.75或0.50 s沿用E。
- 正常最终位置要求6轴速度、加速度都停稳，并满足3 mm及2°目标位姿误差。中间目标不强制停止。

## 构建与验证

从D:\code\CR35的PowerShell执行。

    $cmake = 'C:\Program Files\Microsoft Visual Studio\2022\Community\IDE\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    $build = 'build\cr35_next\01_d7d8975bfe90'
    & $cmake -S controller/next -B $build -G 'Visual Studio 17 2022' -A x64
    & $cmake --build $build --config Release --parallel 4
    & ($cmake.Replace('cmake.exe','ctest.exe')) --test-dir $build -C Release --output-on-failure

CMake复用原adapter、SafetySupervisor和Ruckig库为只读依赖。它不链接xCore。单元测试在 tests/core_tests.cpp，逐条覆盖序号和版本、时间戳、绝对目标锚点、重复与乱序、非法输入、等待、换向、100点轨迹复用、延迟否决制动、非零状态制动和终点停稳保持。
