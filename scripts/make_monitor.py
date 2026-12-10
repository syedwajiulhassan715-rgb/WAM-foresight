"""Live-monitor replay videos for WAM Foresight.

Left: the PushT episode. Right: the three warning signals over time, a moving cursor,
the alarm threshold (dashed) and a red ALARM marker when a signal crosses it.

Run with NanoWM's Python (it has matplotlib + ffmpeg):
  cd ~/nano-world-model
  ./nanowm python ~/wam-foresight/scripts/make_monitor.py --auto        # picks 3 example episodes
  ./nanowm python ~/wam-foresight/scripts/make_monitor.py --seeds 2005  # a specific episode

Thresholds: for each signal, the value that only 10% of planning steps in SUCCESSFUL episodes exceed
(same 10% false-alarm idea as det@10%FA in eval_signals.py).
The plotting only needs (frames, plan steps, signal series) -> point it at SO-101 data later
by writing another load function that returns the same dict.
"""
import argparse
import glob
import os
from pathlib import Path

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--episodes", default="~/data/episodes")
p.add_argument("--signals_dir", default="~/data/signals")
p.add_argument("--out", default="~/wam-foresight/results/monitor")
p.add_argument("--seeds", type=int, nargs="*", default=[])
p.add_argument("--auto", action="store_true", help="pick a clean success, an early-flagged failure, a missed failure")
p.add_argument("--fpr", type=float, default=0.10)
p.add_argument("--fps", type=int, default=10)
args = p.parse_args()
EP, SG = Path(args.episodes).expanduser(), Path(args.signals_dir).expanduser()
OUT = Path(args.out).expanduser()
OUT.mkdir(parents=True, exist_ok=True)

SIGNALS = [("surprise", "Surprise (imagined vs real)", "#D85A30"),
           ("imagination_disagreement", "Imagination disagreement", "#7F77DD"),
           ("action_disagreement", "Action disagreement (policy)", "#1D9E75")]


def load(seed, with_frames=True):
    """Everything the monitor needs for one episode. Swap this function for SO-101 data."""
    d = np.load(EP / f"episode_{seed}.npz")
    s = np.load(SG / f"signals_{seed}.npz")
    sig = {"surprise": s["surprise"], "imagination_disagreement": s["imagination_disagreement"],
           "action_disagreement": d["sampled_chunks"].std(axis=1).mean(axis=(1, 2))}
    return dict(seed=seed, success=bool(d["success"]), length=int(d["length"]),
                plan_t=d["plan_steps"].astype(int), sig=sig, coverage=d["coverage"],
                frames=d["frames"] if with_frames else None)


seeds_all = sorted(int(Path(f).stem.split("_")[1]) for f in glob.glob(str(SG / "signals_*.npz")))
light = [load(s, with_frames=False) for s in seeds_all]
thr = {}
for key, _, _ in SIGNALS:
    vals = np.concatenate([e["sig"][key] for e in light if e["success"]])
    thr[key] = float(np.nanquantile(vals, 1 - args.fpr))
print("thresholds (10% false alarms on successful plans):", {k: round(v, 4) for k, v in thr.items()})


# A signal is plotted when it becomes KNOWN: surprise/imagination compare with the real frame at t+15.
LAG = {"surprise": 15, "imagination_disagreement": 15, "action_disagreement": 0}


WARMUP = 8   # ignore the very first plan: the policy has only seen one (duplicated) frame there


def first_alarm(e, key="surprise"):
    hit = np.where((e["sig"][key] > thr[key]) & (e["plan_t"] >= WARMUP))[0]
    return int(e["plan_t"][hit[0]] + LAG[key]) if len(hit) else None


seeds = list(args.seeds)
if args.auto:
    succ = [e for e in light if e["success"] and first_alarm(e) is None]
    fails = [e for e in light if not e["success"]]
    flagged = sorted([e for e in fails if first_alarm(e) is not None], key=lambda e: first_alarm(e))
    missed = [e for e in fails if first_alarm(e) is None]
    picks = []
    if succ:
        picks.append(max(succ, key=lambda e: e["length"])["seed"])    # a long, calm success
    if flagged:
        picks.append(flagged[len(flagged) // 2]["seed"])               # a typical flagged failure (not the most extreme)
    if missed:
        picks.append(missed[0]["seed"])                                # an honest miss
    seeds += picks
    print("auto picks:", picks)


def render(seed):
    e = load(seed)
    T = len(e["frames"])
    t_plan = e["plan_t"]
    alarm = {k: first_alarm(e, k) for k, _, _ in SIGNALS}
    fig = plt.figure(figsize=(10, 4.2), dpi=100)
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.4], hspace=0.35, wspace=0.15)
    ax_img = fig.add_subplot(gs[:, 0])
    ax_img.axis("off")
    im = ax_img.imshow(e["frames"][0])
    title = ax_img.set_title("", fontsize=10)
    alarm_txt = ax_img.text(0.5, -0.06, "", transform=ax_img.transAxes, ha="center", va="top",
                            fontsize=10, color="red", fontweight="bold")
    SHORT = {"surprise": "surprise", "imagination_disagreement": "imagination", "action_disagreement": "action"}
    axes, cursors, lines = [], [], []
    for row, (key, label, color) in enumerate(SIGNALS):
        ax = fig.add_subplot(gs[row, 1])
        y = e["sig"][key] / thr[key]                                      # 1.0 = alarm threshold
        ok = np.isfinite(y)                                               # NaN = plan not imagined (episode end)
        line, = ax.plot([], [], color=color, lw=1.8, marker="o", ms=2.5)  # filled in step by step ("live")
        ax.axhline(1.0, color="gray", ls="--", lw=1)
        alarm_line = ax.axvline(alarm[key] if alarm[key] is not None else -10, color="red", lw=1.2, alpha=0.0)
        lines.append((line, (t_plan + LAG[key])[ok], y[ok], alarm_line, alarm[key]))
        ax.set_xlim(0, max(T, 1))
        top = np.nanmax(y) if np.isfinite(np.nanmax(y)) else 1.0
        ax.set_ylim(0, max(1.5, top * 1.1))
        ax.set_ylabel("× thr", fontsize=8)
        ax.set_title(label, fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
        if row < 2:
            ax.set_xticklabels([])
        axes.append(ax)
        cursors.append(ax.axvline(0, color="black", lw=1))
    axes[-1].set_xlabel("sim step (10 steps = 1 s)", fontsize=8)
    outcome = "SUCCESS" if e["success"] else "FAILURE"
    fig.suptitle(f"WAM Foresight monitor  ·  PushT seed {seed}  ·  outcome: {outcome}", fontsize=11)

    path = OUT / f"monitor_{seed}_{outcome.lower()}.mp4"
    with imageio.get_writer(path, fps=args.fps, codec="libx264", quality=7, macro_block_size=1) as w:
        for t in range(T):
            im.set_data(e["frames"][t])
            on = [SHORT[k] for k, _, _ in SIGNALS if alarm[k] is not None and t >= alarm[k]]
            title.set_text(f"step {t}  ({t / 10:.1f} s)   coverage {e['coverage'][t]:.2f}")
            alarm_txt.set_text("ALARM: " + " + ".join(on) if on else "")
            for c in cursors:
                c.set_xdata([t, t])
            for line, xs, ys, al, a_t in lines:                      # only show what is known at step t
                m = xs <= t
                line.set_data(xs[m], ys[m])
                al.set_alpha(0.7 if a_t is not None and t >= a_t else 0.0)
            fig.canvas.draw()
            w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    print(f"saved {path}   (first surprise alarm at step {alarm['surprise']})")


for s in dict.fromkeys(seeds):          # keep order, drop duplicates
    render(s)
