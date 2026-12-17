# CR35 离线 jerk 配对实验

[结果报告](../../../CR35_DSAC/runs/jerk_sweep20/RESULTS.md) · [固定控制器接口](../README.md)

在 D:\code\CR35 运行。依赖本机 VS 2022、Ruckig 0.15.3、DSAC2.0 Python、原 CR35 场景资产、原模型和 frozen20 归档。不连接机械臂。控制器、模型、轨迹生成器和策略接口均沿用已有版本。CMake 在独立构建目录中生成 C++ 副本，用同一套浮点边界保护编译 6 个 DLL，仅 JERK_LIMIT 不同。每个 DLL 导出 jerk_limit 供程序核对。

## 已有结果

只读查阅 [汇总 CSV](../../../CR35_DSAC/runs/jerk_sweep20/summary.csv) 和 [明细 CSV](../../../CR35_DSAC/runs/jerk_sweep20/episodes.csv)。时间单位秒，角度单位弧度，终点误差为毫米和度。delay_ms 为 0、100、200 或 all。common 指 15 个全条件成功场景。主回合的 NPZ 位置为组别/pass_goal_延迟毫秒数/场景号.npz。q_v_a_j 的形状为 N×4×6，第三个通道为加速度，第四个通道为生成器原始 jerk，F 组该通道无法度量加速度跳变。请使用统一差分评估的 CSV。distance 子目录保存本体事件附加回放。

## 复算方法

下列命令在独立结果目录重跑。实验核对 DLL 文件哈希，重新编译后如哈希改变请用新结果目录。执行前确保原 [frozen20](../../../CR35_DSAC/runs/frozen20/RESULTS.md) 数据齐全。不要在 Python 优化模式下关闭断言。

```powershell
Set-Location D:\code\CR35
$cmake = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$py = 'C:\Users\15853\anaconda3\envs\DSAC2.0\python.exe'
$src = 'controller\terminal\jerk_sweep'
$out = Join-Path 'CR35_DSAC\runs' ('jerk_repeat_' + [guid]::NewGuid().ToString('N'))
& $cmake -S $src -B build/jerk_sweep20 -G 'Visual Studio 17 2022' -A x64
& $cmake --build build/jerk_sweep20 --config Release --parallel 4
& $py -B "$src\run.py" --workers 7 --out $out
& $py -B "$src\audit.py" --out $out
& $py -B "$src\replay.py" --workers 6 --out $out
& $py -B "$src\tool_contacts.py" --out $out
& $py -B "$src\report.py" --out $out
& $py -B "$src\profiles.py" --out $out
Get-ChildItem $out
```

run.py 验证历史模型、场景和源码哈希，启动 360 个配对回合。audit.py 检查每条参考轨迹并计算差分 jerk。replay.py 以原判据为主，针对本体触发另用零距离判据复算，并对实际轨迹逐毫秒查询人体距离。tool_contacts.py 重建工具接触时刻并查询 FCL 人体部位。report.py 与 profiles.py 使用保存的结果生成汇总和图。
