"""Plot the saved serial replay. Time stamps are logical unless explicitly marked as compute."""

import csv
import numpy as np
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

root = Path(__file__).resolve().parents[3] / "CR35_DSAC/runs/jerk_sweep20/E"
with (root / "timing.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
last = {}
for r in rows:
    key = (r["scenario_id"], r["delay_ms"])
    phase = int(r["phase"])
    r["task"] = (
        "track"
        if phase == 0
        else "veto" if phase == 2 else "entry" if last.get(key) != 1 else "tail"
    )
    last[key] = phase


def values(records, col):
    return np.array([float(r[col]) for r in records])


def statistics():
    report = []
    for delay in ("all", "0", "100", "200"):
        for task in ("track", "entry", "tail", "veto"):
            data = [
                r
                for r in rows
                if (delay == "all" or r["delay_ms"] == delay) and r["task"] == task
            ]
            times = values(data, "total_ms")
            entry = dict(
                delay_ms=delay,
                task=task,
                n=len(data),
                over_100=int(sum(times > 100)),
                median_ms=np.median(times),
                p95_ms=np.percentile(times, 95),
                max_ms=times.max(),
                median_actor_ms=np.median(values(data, "actor_ms")),
                median_planner_ms=np.median(values(data, "planner_ms")),
                median_checks_ms=np.median(values(data, "checks_ms")),
                local_duration_median_ms="",
                median_progress="",
                six_axis_rmse_rad="",
            )
            if task == "track":
                entry.update(
                    local_duration_median_ms=np.median(
                        values(data, "local_duration_ms")
                    ),
                    median_progress=np.median(values(data, "progress")),
                    six_axis_rmse_rad=np.sqrt(np.mean(values(data, "rmse_rad") ** 2)),
                )
            report.append(entry)
    with (root / "timing_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=report[0].keys())
        w.writeheader()
        w.writerows(report)
    return report[:4]


def plot():
    stats = statistics()
    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    bold = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
    ink = "#172f43"
    muted = "#546879"
    teal = "#007872"
    red = "#b43d27"
    blue = "#4264a4"
    fig = plt.figure(figsize=(12, 7.6), dpi=145)

    def txt(x, y, s, size=11, color=ink, b=False, **kw):
        fig.text(
            x,
            y,
            s,
            fontproperties=bold if b else font,
            fontsize=size,
            color=color,
            **kw,
        )

    def axes(rect):
        a = fig.add_axes(rect)
        for spine in a.spines.values():
            spine.set_visible(False)
        a.tick_params(length=0, pad=6, labelsize=9, colors=muted)
        a.set_axisbelow(True)
        return a

    txt(0.055, 0.934, "E 组同步检查    /    规划每 100 ms 更新一次", 19, b=True)
    txt(
        0.055,
        0.887,
        "60 条已存仿真轨迹    ·    DSAC 10 Hz    ·    Ruckig 1 ms 采样    ·    jerk 上限 100 rad/s³",
        11,
        muted,
    )
    txt(0.055, 0.82, "A    仿真运动时间", 14, b=True)
    txt(
        0.055,
        0.776,
        "J4 连续参考位置与本次局部目标。每个橙点标在下一次更新时刻，竖线表示剩余角度。",
        10,
        muted,
    )
    a = axes([0.115, 0.526, 0.82, 0.213])
    with np.load(root / "pass_goal_0/701000000.npz") as z:
        q = np.r_[z["initial_q"][3], z["q_v_a_j"][:800, 0, 3]]
        y = z["decision"][:8, 20]
    x = np.arange(100, 801, 100)
    a.plot(q, c=teal, lw=2.4)
    a.scatter(x, q[x], s=29, color=teal, zorder=3)
    a.vlines(x, y, q[x], color=red, lw=1.2)
    a.scatter(x, y, s=27, c=red, zorder=4)
    a.set_xlim(0, 810)
    a.set_xticks(np.arange(0, 801, 100))
    a.grid(axis="x", ls="--", color="#d6e0e4")
    a.set_ylabel("q  (rad)", color=muted)
    a.set_xlabel("t  (ms)", color=muted)
    txt(0.59, 0.703, "●   J4 参考位置", 10, teal, True)
    txt(0.758, 0.703, "●   DSAC 局部目标", 10, red, True)
    txt(0.055, 0.411, "B    本机单进程计算耗时", 14, b=True)
    txt(
        0.055,
        0.364,
        "柱长为中位数，细线延伸到最大值。右侧为超过 100 ms 的次数。",
        10,
        muted,
    )
    a = axes([0.20, 0.119, 0.60, 0.207])
    a.set_xlim(0, 300)
    a.set_xticks(range(0, 301, 50))
    a.set_yticks([])
    a.set_ylim(-0.55, 3.55)
    a.axvline(100, c=red, lw=1.3, ls="--")
    a.grid(axis="x", color="#e3e9ec")
    a.set_xlabel("ms", color=muted)
    for k, (r, s) in enumerate(
        zip(stats, ["正常跟踪", "首次切入定位", "定位后续更新", "预检否决与制动"])
    ):
        c = red if r["over_100"] else blue
        y = 3 - k
        a.barh(y, r["median_ms"], height=0.42, color=c)
        a.plot([r["median_ms"], r["max_ms"]], [y, y], c=c, lw=1.4, marker="|")
        a.text(
            -8,
            y,
            s,
            ha="right",
            va="center",
            fontproperties=font,
            color=ink,
            fontsize=10,
        )
        a.text(
            r["median_ms"] - 5 if r["median_ms"] > 100 else r["max_ms"] + 4,
            y,
            f"{r['median_ms']:.1f}",
            va="center",
            color="white" if r["median_ms"] > 100 else c,
            ha="right" if r["median_ms"] > 100 else "left",
            fontsize=10,
        )
        a.text(
            317,
            y,
            f"{r['over_100']} / {r['n']}",
            va="center",
            color=c,
            fontsize=11,
            weight="bold",
        )
    txt(
        0.055,
        0.024,
        "A 取自场景 701000000 的零延迟回合。B 含观测、推理、轨迹预演和末段预检，不含传感器采集、通信或硬件执行。",
        9,
        muted,
    )
    fig.savefig(root / "timing.png")
    plt.close(fig)


if __name__ == "__main__":
    plot()
