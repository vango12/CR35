"""Plot and export one matched example using the same 1 ms differences as audit.py."""

from report import DEFAULT, read, save, FontProperties, plt, np, Path, argparse


def main(root):
    sid = 701000000
    rows = read(root / "episodes.csv")
    items = [
        r for r in rows if int(r["scenario_id"]) == sid and int(r["delay_ms"]) == 0
    ]
    assert len(items) == 6 and all(i["success"] == "1" for i in items)
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.4), sharex=True)
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.112, right=0.96, hspace=0.15)
    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    bold = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
    ink = "#163144"
    fig.text(
        0.05,
        0.924,
        "同一初态下的 J4 响应    /    前 500 ms",
        fontproperties=bold,
        fontsize=18,
        color=ink,
    )
    fig.text(
        0.05,
        0.865,
        "场景 701000000    ·    零延迟    ·    竖向虚线为 DSAC 更新时刻    ·    每 1 ms 记录一次",
        fontproperties=font,
        fontsize=11,
        color="#516c7e",
    )
    colors = {"A": "#2670ac", "E": "#057962", "F": "#b74129"}
    header = ["ms"]
    cols = [np.arange(0, 501)]
    for r in items:
        g = r["group"]
        with np.load(root / g / "pass_goal_0" / f"{sid}.npz") as trace:
            q0 = trace["initial_q"][3]
            v, a = trace["q_v_a_j"][:500, 1:3, 3].T
            q = trace["q_v_a_j"][:500, 0, 3]
        j = np.diff(a, prepend=0.0) * 1000
        header.extend(
            [g + "_" + s for s in ["q_rad", "v_rad_s", "a_rad_s2", "j_rad_s3"]]
        )
        cols.extend([np.r_[q0, q], np.r_[0.0, v], np.r_[0.0, a], np.r_[np.nan, j]])
        if g not in colors:
            continue
        for i, y in enumerate([cols[-3], cols[-2], cols[-1]]):
            axes[i].plot(
                cols[0],
                y,
                color=colors[g],
                lw=1.6 if g != "F" else 1.05,
                label=g + "    " + r["max_jerk"].replace("inf", "∞") + " rad/s³",
                alpha=0.95,
            )
    for i, axis in enumerate(axes):
        for sp in axis.spines.values():
            sp.set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", lw=0.8, color="#dfe6ea")
        for t in range(100, 500, 100):
            axis.axvline(t, color="#a5b8c2", ls="--", lw=0.85, zorder=0)
        axis.set_xlim(0, 500)
        axis.set_ylabel(["v  (rad/s)", "a  (rad/s²)", "jerk  (rad/s³)"][i], color=ink)
        axis.tick_params(length=0, pad=7, colors="#516c7e", labelsize=9)
    axes[-1].set_xlabel("t  (ms)", color=ink)
    axes[-1].set_ylim(-4400, 4400)
    axes[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1,1.01), ncol=3, fontsize=10)
    fig.text(
        0.05,
        0.024,
        "jerk 由相邻加速度差分计算。F 组的加速度可以在相邻采样点之间突变。",
        fontproperties=font,
        fontsize=10,
        color="#516c7e",
    )
    fig.savefig(root / "profiles.png", dpi=145)
    plt.close(fig)
    with (root / "profiles.csv").open("w", encoding="utf-8-sig", newline="") as f:
        import csv

        w = csv.writer(f)
        w.writerow(header)
        for data in zip(*cols):
            w.writerow(["" if np.isnan(x) else x for x in data])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT)
    main(p.parse_args().out)
