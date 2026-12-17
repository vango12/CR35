"""Generate the report figure and export one complete example at 10 Hz and 1 kHz."""

from cohort import OUT
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

root = OUT / "factorial"


def read(name):
    with (root / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


metrics = read("summary.csv")
rows = read("episodes.csv")
pairs = read("paired.csv")
pair = next(
    r
    for r in pairs
    if r["first"] == "zero" and r["second"] == "pass_goal" and r["first_delay"] == "0"
)
data = {(r["mode"], r["delay_ms"]): r for r in metrics}
run = {
    (r["mode"], r["scenario_id"]): r
    for r in rows
    if r["delay_ms"] == "0" and r["success"] == "True"
}
ids = sorted(
    [i for m, i in run if m == "zero" and ("pass_goal", i) in run],
    key=lambda i: float(run["zero", i]["elapsed_s"]),
)
assert len(ids) == int(pair["common"])
sid = 701000051
with np.load(root / "pass_goal_0" / f"{sid}.npz") as trace:
    a = trace["q_v_a_j"]
    logs = trace["decision"]
    goal = trace["goal_pose"]
    switch = round(logs[logs[:, 1] == 1, 0][0])
names = lambda prefix: [f"{prefix}_j{i}" for i in range(1, 7)]


def export(name, header, values):
    assert len(header) == values.shape[1]
    with (root / name).open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(values)


export(
    "sample_1khz.csv",
    ["ms"] + sum([names(k) for k in ("q", "dq", "ddq", "jerk")], []),
    np.c_[np.arange(1, len(a) + 1), a.reshape(len(a), 24)],
)
export(
    "sample_10hz.csv",
    ["ms", "phase", "age_s"]
    + names("u")
    + [
        "error_m",
        "error_rad",
        "local_duration_s",
        "brake_ticks",
        "projection",
        "ik_ticks",
        "request_final",
        "ik_duration_s",
    ]
    + names("local_q")
    + names("pass_v")
    + names("final_q")
    + names("brake_q")
    + ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"],
    np.c_[logs, np.tile(goal, (len(logs), 1))],
)

font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
bold = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
ink = "#162F44"
muted = "#516879"
teal = "#007871"
red = "#AB412C"
blue = "#4667A3"
gray = "#8696a8"
fig = plt.figure(figsize=(13, 8.7), dpi=135, facecolor="white")


def text(x, y, s, sz=11, c=ink, b=False, **kwargs):
    fig.text(
        x, y, s, color=c, fontproperties=bold if b else font, fontsize=sz, **kwargs
    )


def style(ax):
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors=muted, pad=5)
    ax.grid(axis="y", color="#e1e9ee", linewidth=0.7)
    ax.set_axisbelow(True)


text(0.055, 0.94, "CR35-35   /   过点速度与终点定位的配对仿真", 20, b=True)
text(
    0.055,
    0.899,
    "固定原 DSAC 权重    ·    20 个原策略成功场景    ·    两个孔位与五类人体运动    ·    每 1 ms 采样",
    11,
    muted,
)
text(0.055, 0.834, "A    各组停稳成功数", 13, b=True)
text(0.055, 0.79, "人体延迟", 10, muted)
for j, lag in enumerate(["0", "100", "200"]):
    text(0.284 + 0.088 * j, 0.79, lag + " ms", 10, muted, ha="center")
for k, (m, n) in enumerate(
    zip(
        ["zero", "pass", "zero_goal", "pass_goal"],
        ["原 Ruckig", "仅过点速度", "仅终点定位", "过点速度＋终点定位"],
    )
):
    y = 0.731 - 0.059 * k
    if k == 3:
        fig.add_artist(
            plt.Rectangle(
                (0.044, y - 0.012),
                0.46,
                0.046,
                color="#e4f4f1",
                transform=fig.transFigure,
                zorder=-1,
            )
        )
    text(0.055, y, n, 11, teal if k == 3 else ink, k == 3)
    for j, lag in enumerate(["0", "100", "200"]):
        text(
            0.284 + 0.088 * j,
            y,
            data[m, lag]["successes"] + "/20",
            11,
            teal if k == 3 else ink,
            k == 3,
            ha="center",
        )
text(
    0.055,
    0.489,
    "按项目原碰撞判据统计。线性插值基线只考核首次到达，另列于报告。",
    9,
    muted,
)
text(0.55, 0.834, "B    零延迟下的共同成功场景", 13, b=True)
text(0.55, 0.79, "原 Ruckig", 10, gray, True)
text(0.672, 0.79, "完整方案", 10, teal, True)
text(
    0.957,
    0.79,
    f"平均用时缩短 {-100*float(pair['delta_elapsed_s'])/float(pair['first_elapsed_s']):.1f}%",
    10,
    ink,
    True,
    ha="right",
)
ax = fig.add_axes([0.579, 0.548, 0.375, 0.205])
style(ax)
old = [float(run["zero", i]["elapsed_s"]) for i in ids]
new = [float(run["pass_goal", i]["elapsed_s"]) for i in ids]
ax.vlines(range(len(ids)), new, old, color="#b4c3cf", lw=2)
ax.scatter(range(len(ids)), old, s=28, color=gray)
ax.scatter(range(len(ids)), new, s=28, color=teal)
ax.set_xticks(range(len(ids)), [i[-3:] for i in ids], rotation=55)
ax.set_ylabel("t  (s)", color=muted, fontsize=10)
text(0.579, 0.483, "横轴为场景编号后三位，按原 Ruckig 用时排序。", 9, muted)
text(0.055, 0.408, "C    通过中间目标，最终停稳", 13, b=True)
text(
    0.055,
    0.362,
    f"场景 {sid}    /    零延迟    /    末段从 {switch/1000:.3f} s 开始，{len(a)/1000:.3f} s 时停稳",
    10,
    muted,
)
text(0.774, 0.363, "终点定位阶段", 10, teal, True)
ax = fig.add_axes([0.087, 0.134, 0.855, 0.195])
style(ax)
t = np.arange(1, len(a) + 1) / 1000
ax.axvspan(switch / 1000, t[-1], color="#dff3ef")
ax.axvline(switch / 1000, color=teal, lw=1, ls="--")
for j, c in enumerate([blue, teal, "#d58528", "#7b50a4", "#b64745", "#406271"]):
    ax.plot(t, a[:, 1, j], label=f"J{j+1}", lw=1.4, color=c)
ax.set_xlim(0, t[-1])
ax.set_ylabel("dq  (rad/s)", fontsize=10, color=muted)
ax.set_xlabel("t  (s)", fontsize=10, color=muted)
ax.legend(
    loc="lower left", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.19, -0.57)
)
fig.savefig(root / "comparison.png", dpi=140)
