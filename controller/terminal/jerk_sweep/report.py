"""Paired descriptive analysis and a figure, using only the saved CSV records."""

import argparse
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
from statistics import mean
from collections import Counter
import json

DEFAULT = Path(__file__).resolve().parents[3] / "CR35_DSAC/runs/jerk_sweep20"


def read(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def key(r):
    return r["group"], int(r["delay_ms"]), int(r["scenario_id"])


def avg(rows, k):
    return mean(float(r[k]) for r in rows) if rows else None


def calc(root):
    spec = json.loads((root / "protocol.json").read_text())
    ids = [r["scenario_id"] for r in spec["cases"]]
    groups = spec["jerk_rad_s3"]
    delays = spec["delay_ms"]
    x = {key(r): r for r in read(root / "episodes.csv")}
    geom = {key(r): r for r in read(root / "distance.csv")}
    assert len(x) == 360 and set(x) == set(geom) == {
        (g, d, i) for g in groups for d in delays for i in ids
    }
    for k, r in x.items():
        assert (
            r["outcome"] == geom[k]["primary"] and r["samples"] == geom[k]["primary_ms"]
        )
    common = [
        i
        for i in ids
        if all(x[g, d, i]["outcome"] == "success" for g in groups for d in delays)
    ]
    print("common", len(common), common)
    result = []
    pairs = []
    delay_effect = []
    for g, j in groups.items():
        for lag in delays + ["all"]:
            lags = delays if lag == "all" else [lag]
            ix = [(g, d, i) for d in lags for i in ids]
            allrows = [x[k] for k in ix]
            counts = Counter(r["outcome"] for r in allrows)
            sec = Counter(geom[k]["secondary"] for k in ix)
            good = [r for r in allrows if int(r["success"])]
            matched = [x[g, d, i] for d in lags for i in common]
            hits = sum(int(r["collision"]) for r in allrows)
            n = len(ix)
            assert n == len(good) + hits + counts["timeout"] and n == sum(sec.values())
            assert hits == counts["human"] + counts["tool_human"]
            entry = dict(
                group=g,
                jerk_limit=j,
                delay_ms=lag,
                n=n,
                successes=len(good),
                success_pct=100 * len(good) / n,
                collisions=hits,
                collision_pct=100 * hits / n,
                arm_events=counts["human"],
                tool_contacts=counts["tool_human"],
                timeouts=counts["timeout"],
                geometric_contacts=sec["human"] + sec["tool_human"],
                geometric_successes=sec["success"],
                successful_mean_s=avg(good, "duration_s"),
                successful_mean_rms_a=avg(good, "rms_a"),
                successful_mean_rms_j=avg(good, "rms_jerk"),
                common_n=len(matched),
                common_s=avg(matched, "duration_s"),
                common_rms_a=avg(matched, "rms_a"),
                common_rms_j=avg(matched, "rms_jerk"),
                common_jerk_integral=avg(matched, "integrated_jerk_sq"),
            )
            for col in ["peak_v", "peak_a", "peak_jerk", "max_delta_a"]:
                entry[col] = max(float(r[col]) for r in allrows)
            result.append(entry)
            for i in common:
                for d in lags if lag == "all" else []:
                    r = x[g, d, i]
                    pairs.append(
                        {
                            col: r[col]
                            for col in [
                                "group",
                                "delay_ms",
                                "scenario_id",
                                "duration_s",
                                "rms_a",
                                "rms_jerk",
                                "peak_jerk",
                                "integrated_jerk_sq",
                            ]
                        }
                    )
        for lag in delays[1:]:
            both = [
                i
                for i in ids
                if x[g, lag, i]["success"] == x[g, 0, i]["success"] == "1"
            ]
            dt = np.array(
                [
                    float(x[g, lag, i]["duration_s"]) - float(x[g, 0, i]["duration_s"])
                    for i in both
                ]
            )
            delay_effect.append(
                dict(
                    group=g,
                    delay_ms=lag,
                    paired_successes=len(both),
                    mean_change_ms=dt.mean() * 1000,
                    max_abs_change_ms=abs(dt).max() * 1000,
                    lost=" ".join(
                        str(i)
                        for i in ids
                        if x[g, 0, i]["success"] > x[g, lag, i]["success"]
                    ),
                    gained=" ".join(
                        str(i)
                        for i in ids
                        if x[g, 0, i]["success"] < x[g, lag, i]["success"]
                    ),
                )
            )
    save(root / "summary.csv", result)
    save(root / "common.csv", pairs)
    save(root / "delay_effect.csv", delay_effect)
    for r in result:
        print(
            r["group"],
            r["delay_ms"],
            r["successes"],
            r["collisions"],
            r["timeouts"],
            r["geometric_contacts"],
            *[
                round(r[k], 4)
                for k in [
                    "successful_mean_s",
                    "common_s",
                    "common_rms_a",
                    "common_rms_j",
                    "peak_jerk",
                ]
            ],
        )
    return result, x, ids, common


def plot(root, rows, x, ids, common):
    f = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    fb = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
    ink = "#163144"
    muted = "#516c7e"
    teal = "#007971"
    red = "#b8422c"
    blue = "#3c62ac"
    gold = "#9d5f0c"
    fig = plt.figure(figsize=(13, 8.5), dpi=140, facecolor="white")

    def label(x, y, t, size=11, color=ink, b=False, **kw):
        fig.text(
            x, y, t, color=color, fontproperties=fb if b else f, fontsize=size, **kw
        )

    def style(ax):
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, labelsize=9, colors=muted)
        ax.grid(axis="y", lw=0.8, color="#dce6ea")

    label(0.055, 0.934, "CR35-35    /    jerk 上限对运动时间与平滑性的影响", 20, b=True)
    label(
        0.055,
        0.888,
        "20 个固定场景     ·     0、100、200 ms 人体感知延迟     ·     原 DSAC 策略     ·     过点系数 0.5     ·     1 ms 采样",
        11,
        muted,
    )
    data = [r for r in rows if r["delay_ms"] == "all"]
    labs = ["10", "20", "30", "50", "100", "∞"]
    label(0.055, 0.819, "A   各档延迟的成功数", 14, b=True)
    label(0.548, 0.819, "B   共同成功场景的平均用时与 jerk", 14, b=True)
    label(0.055, 0.772, "上限 (rad/s³)", 10, muted)
    for j, t in enumerate(["0 ms", "100 ms", "200 ms", "判碰 / 60"]):
        label(0.217 + j * 0.085, 0.772, t, 10, muted, ha="center")
    for j, r in enumerate(data):
        y = 0.715 - 0.052 * j
        g = r["group"]
        if g == "E":
            fig.add_artist(
                plt.Rectangle(
                    (0.043, y - 0.01),
                    0.473,
                    0.041,
                    color="#e1f4f0",
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        label(0.057, y, g + "     " + labs[j], 11, teal if g == "E" else ink, True)
        for i, lag in enumerate([0, 100, 200]):
            n = next(
                k["successes"] for k in rows if k["group"] == g and k["delay_ms"] == lag
            )
            label(
                0.217 + i * 0.085,
                y,
                f"{n}/20",
                11,
                teal if g == "E" else ink,
                g == "E",
                ha="center",
            )
        label(0.472, y, str(r["collisions"]), 11, red, True, ha="center")
    ax = fig.add_axes([0.602, 0.461, 0.348, 0.286])
    style(ax)
    ax.set_xscale("log")
    ax.set_xlim(3.8, 440)
    ax.set_ylim(5.1, 8.95)
    ax.set_xticks(
        [5, 10, 20, 50, 100, 200, 400], ["5", "10", "20", "50", "100", "200", "400"]
    )
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("RMS jerk  (rad/s³, log)", color=muted, fontsize=10)
    ax.set_ylabel("t  (s)", color=muted, fontsize=10)
    ax.plot(
        [r["common_rms_j"] for r in data],
        [r["common_s"] for r in data],
        lw=1.4,
        color="#bccbd5",
    )
    for r in data:
        dot = teal if r["group"] == "E" else red if r["group"] == "F" else blue
        xy = r["common_rms_j"], r["common_s"]
        ax.scatter(*xy, c=dot, s=65, zorder=3)
        ax.annotate(
            r["group"] + "  %.2f s" % xy[1],
            xy,
            xytext=(-49, 9) if r["group"] == "F" else (8, 6),
            textcoords="offset points",
            fontsize=10,
            color=dot,
            weight="bold",
        )
    label(
        0.056, 0.396, "每档 20 例。判碰总数沿用原项目判据，超时单独计入失败。", 9, muted
    )
    label(
        0.555,
        0.362,
        f"仅比较所有条件均成功的 {len(common)} 个场景，每组 {len(common)*3} 个回合。",
        9,
        muted,
    )
    label(0.055, 0.305, "C   出现过失败的场景", 14, b=True)
    label(0.402, 0.305, "每个小格从左至右对应 0、100、200 ms", 10, muted)
    bad = sorted(set(ids) - set(common))
    colors = {
        "success": "#d4ece7",
        "tool_human": "#c04830",
        "human": "#4975b2",
        "timeout": "#dfaa52",
    }
    for i, sid in enumerate(bad):
        x0 = 0.175 + 0.159 * i
        label(x0 + 0.057, 0.264, str(sid), 10, muted, ha="center")
        for j, g in enumerate("ABCDEF"):
            y = 0.231 - 0.028 * j
            if i == 0:
                label(0.107, y, g, 10, ink, True)
            for k, lag in enumerate([0, 100, 200]):
                fig.add_artist(
                    plt.Rectangle(
                        (x0 + k * 0.039, y - 0.002),
                        0.037,
                        0.024,
                        color=colors[x[g, lag, sid]["outcome"]],
                        ec="none",
                        transform=fig.transFigure,
                    )
                )
    for i, (t, c) in enumerate(
        zip(["成功", "工具与人体接触", "本体与人体判碰", "超时"], colors.values())
    ):
        xx = 0.19 + 0.18 * i
        fig.add_artist(
            plt.Rectangle((xx, 0.017), 0.014, 0.018, color=c, transform=fig.transFigure)
        )
        label(xx + 0.022, 0.017, t, 10, muted)
    fig.savefig(root / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT)
    root = p.parse_args().out.resolve()
    plot(root, *calc(root))
