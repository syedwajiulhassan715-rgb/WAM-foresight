"""Evaluate failure-warning signals on collected PushT episodes (WAM Foresight, M3).

Run in the `lerobot` env:  python scripts/eval_signals.py --episodes ~/data/episodes

Signals (one value per planning step, i.e. every 8 sim steps):
  action_disagreement  spread of the K sampled action chunks (pixels)       -> computed here
  surprise, imagination_disagreement                                       -> read from --signals_dir if present
  time (step index), random                                                -> sanity checks, should be ~0.5 when honest

Failure onset = the step where the episode reached (within 0.02) its best-ever coverage,
i.e. the moment progress stopped. Only failed episodes have an onset.

Honest evaluation (matched windows at fixed checkpoints):
  at a checkpoint step tau (e.g. 40, 80, 120), take every episode that is still running and score it
  on the SAME window [tau - W, tau) (score = max signal inside). Label = does it eventually fail?
  Everyone is judged at the same moment with the same history, so "how long has it run" can't leak.
  The `time` signal checks this: it must come out at exactly 0.5.
  (Matching on failure onset does not work for PushT: successes end early, so late onsets have
  no successful episode left to compare against.)

Naive evaluation (the episode-length trap):
  one score per episode = max signal over the WHOLE episode. Failed episodes run 300 steps,
  successes stop early, so longer series -> higher max -> inflated AUROC.

Also: warning time, bootstrap 95% CIs (resampling episodes), and a 'clear failures' subset.
"""
import argparse
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--episodes", default="~/data/episodes")
p.add_argument("--signals_dir", default=None, help="folder with signals_<seed>.npz from NanoWM (optional)")
p.add_argument("--window", type=int, default=40, help="window length W in sim steps (40 = 4 s)")
p.add_argument("--clear_fail_cov", type=float, default=0.8, help="failure is 'clear' if max coverage < this")
p.add_argument("--checkpoints", type=int, nargs="+", default=[40, 80, 120],
               help="judge every still-running episode at these steps")
p.add_argument("--n_boot", type=int, default=1000)
p.add_argument("--out", default="results/eval_signals.json")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
rng = np.random.default_rng(args.seed)
W = args.window


# ---------- 1. load episodes and build one signal series per episode ----------
def auroc(pos, neg):
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(greater + 0.5 * ties)


episodes = []
for f in sorted(glob.glob(os.path.join(os.path.expanduser(args.episodes), "episode_*.npz"))):
    d = np.load(f)
    seed = int(d["seed"])
    plan_t = d["plan_steps"].astype(int)                         # step index of each plan
    sampled = d["sampled_chunks"]                                # [P, K, 8, 2]
    sig = {
        # spread across the K plans, averaged over the 8 steps and x/y -> one number (pixels) per plan
        "action_disagreement": sampled.std(axis=1).mean(axis=(1, 2)),
        "time": plan_t.astype(float),
        "random": rng.random(len(plan_t)),
    }
    if args.signals_dir:
        sf = os.path.join(os.path.expanduser(args.signals_dir), f"signals_{seed}.npz")
        if os.path.exists(sf):
            s = np.load(sf)
            for k in s.files:
                if k != "plan_steps":
                    sig[k] = s[k].astype(float)
    cov = d["coverage"].astype(float)
    success = bool(d["success"])
    best = np.maximum.accumulate(cov)
    onset = None if success else int(np.argmax(best >= best[-1] - 0.02))
    episodes.append(dict(seed=seed, success=success, length=int(d["length"]), plan_t=plan_t,
                         sig=sig, max_cov=float(cov.max()), onset=onset))

n_s = sum(e["success"] for e in episodes)
n_f = len(episodes) - n_s
print(f"{len(episodes)} episodes: {n_s} success, {n_f} fail  (window W={W} steps)")
signal_names = [k for k in episodes[0]["sig"] if all(k in e["sig"] for e in episodes)]


def window_score(e, name, start, end):
    """Max of the signal over plans made in [start, end). NaN if no plan falls inside."""
    v = e["sig"][name][(e["plan_t"] >= start) & (e["plan_t"] < end)]
    v = v[~np.isnan(v)]                      # imagination signals are NaN near the episode end
    return float(v.max()) if len(v) else float("nan")


# ---------- 2. the three evaluations ----------
def checkpoint_auroc(eps, name, tau):
    """Matched windows at a fixed checkpoint: every episode still running at step tau is scored on
    the SAME window [tau - W, tau). Label = does it eventually fail? Since everybody is judged at the
    same moment with the same amount of history, episode length / elapsed time cannot leak in."""
    running = [e for e in eps if e["length"] >= tau]
    pos = [window_score(e, name, tau - W, tau) for e in running if not e["success"]]
    neg = [window_score(e, name, tau - W, tau) for e in running if e["success"]]
    pos = [x for x in pos if not np.isnan(x)]
    neg = [x for x in neg if not np.isnan(x)]
    return auroc(pos, neg), len(pos), len(neg)


def naive_auroc(eps, name):
    def whole(e):
        v = e["sig"][name][~np.isnan(e["sig"][name])]
        return float(v.max()) if len(v) else float("nan")
    pos = [x for x in (whole(e) for e in eps if not e["success"]) if not np.isnan(x)]
    neg = [x for x in (whole(e) for e in eps if e["success"]) if not np.isnan(x)]
    return auroc(pos, neg)


def warning_stats(eps, name):
    """Threshold = 95th percentile of the signal in successful episodes (5% false-alarm level).
    Warning time = onset - first step the signal crosses it (positive = warned before onset)."""
    succ_vals = np.concatenate([e["sig"][name] for e in eps if e["success"]] or [np.array([np.nan])])
    thr = float(np.nanpercentile(succ_vals, 95))
    leads = []
    for e in eps:
        if e["success"]:
            continue
        above = e["plan_t"][e["sig"][name] > thr]
        leads.append(float(e["onset"] - above[0]) if len(above) else np.nan)
    leads = np.array(leads)
    warned = leads[~np.isnan(leads)]
    return dict(threshold=thr,
                frac_warned_before_onset=float((warned > 0).sum() / max(len(leads), 1)),
                median_lead_steps=float(np.median(warned)) if len(warned) else float("nan"))


def bootstrap(eps, fn):
    """95% CI by resampling whole episodes with replacement."""
    vals = []
    for _ in range(args.n_boot):
        idx = rng.integers(0, len(eps), len(eps))
        v = fn([eps[i] for i in idx])
        if not np.isnan(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


subsets = {"all_failures": episodes,
           "clear_failures": [e for e in episodes if e["success"] or e["max_cov"] < args.clear_fail_cov]}
results = {}
for sub_name, eps in subsets.items():
    nf = sum(not e["success"] for e in eps)
    print(f"\n=== {sub_name}: {nf} failures vs {sum(e['success'] for e in eps)} successes ===")
    results[sub_name] = {}
    for name in signal_names:
        nv = naive_auroc(eps, name)
        ws = warning_stats(eps, name)
        r = dict(naive_auroc=nv, **ws, checkpoints={})
        line = f"{name:22s} naive {nv:5.2f} |"
        for tau in args.checkpoints:
            a_, npos, nneg = checkpoint_auroc(eps, name, tau)
            lo, hi = bootstrap(eps, lambda x: checkpoint_auroc(x, name, tau)[0])
            r["checkpoints"][tau] = dict(auroc=a_, ci95=[lo, hi], n_fail=npos, n_success=nneg)
            line += f" t={tau}: {a_:4.2f} [{lo:.2f},{hi:.2f}] ({npos}f/{nneg}s) |"
        line += f" warned {ws['frac_warned_before_onset']:4.0%}, lead {ws['median_lead_steps']:.0f}"
        results[sub_name][name] = r
        print(line)

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as fh:
    json.dump(dict(window=W, n_episodes=len(episodes), n_success=n_s, n_fail=n_f, results=results), fh, indent=2)
print(f"\nsaved {args.out}")
print("Sanity: 'time' and 'random' should have matched AUROC near 0.5. "
      "If 'time' has a high NAIVE AUROC, that is the episode-length trap.")
