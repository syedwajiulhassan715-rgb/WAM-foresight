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

Also: bootstrap 95% CIs (resampling episodes), a 'clear failures' subset, and per checkpoint the share of
failures flagged when the threshold allows 10% false alarms on successes (det@10%FA).
Control signals: time, random, motion (how much the real image changes; surprise must beat it).
(The old 'warning time before onset' metric was removed: it has the same episode-length trap.)
"""
import argparse
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--episodes", default="~/data/episodes")
p.add_argument("--signals_dir", nargs="*", default=[], help="folder(s) with signals_<seed>.npz from NanoWM (optional)")
p.add_argument("--window", type=int, default=40, help="window length W in sim steps (40 = 4 s)")
p.add_argument("--clear_fail_cov", type=float, default=0.8, help="failure is 'clear' if max coverage < this")
p.add_argument("--checkpoints", type=int, nargs="+", default=[40, 80, 120],
               help="judge every still-running episode at these steps")
p.add_argument("--n_boot", type=int, default=1000)
p.add_argument("--compare", nargs="+",
               default=["surprise:motion", "surprise:action_disagreement", "imagination_disagreement:motion"],
               help="paired comparisons A:B -> bootstrap CI of AUROC(A) - AUROC(B)")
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
    if "frames" in d.files:
        # CONTROL: how much does the real picture change over the next 5/10/15 steps?
        # If surprise only tracks this, the world model adds nothing beyond "a lot is moving".
        fr = d["frames"]
        Tn = len(fr)
        mot = np.full(len(plan_t), np.nan)
        for i, t in enumerate(plan_t):
            ks = [k for k in (5, 10, 15) if t + k < Tn]
            if ks:
                a = fr[t].astype(np.float32) / 255
                mot[i] = np.mean([((fr[t + k].astype(np.float32) / 255 - a) ** 2).mean() for k in ks])
        sig["motion"] = mot
    for sdir in args.signals_dir:
        sf = os.path.join(os.path.expanduser(sdir), f"signals_{seed}.npz")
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


# When does each signal become KNOWN? Surprise, imagination disagreement and motion compare with the
# real frames up to t+15, so they only exist 15 steps after their plan. Action disagreement is known at t.
# Using them earlier would peek 1.5 s into the future.
def known_at(name, plan_t):
    late = name.startswith("surprise") or name.startswith("imagination_disagreement") or name == "motion"
    return plan_t + (15 if late else 0)


def window_score(e, name, start, end):
    """Max of the signal over values that became KNOWN in [start, end). NaN if none."""
    kt = known_at(name, e["plan_t"])
    v = e["sig"][name][(kt >= start) & (kt < end)]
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


def detect_at_fpr(eps, name, tau, fpr=0.10):
    """Threshold = value that only fpr of the SUCCESSFUL episodes exceed at checkpoint tau.
    Returns the fraction of failing episodes above it. Same window for everyone -> no length trap."""
    running = [e for e in eps if e["length"] >= tau]
    neg = np.array([window_score(e, name, tau - W, tau) for e in running if e["success"]])
    pos = np.array([window_score(e, name, tau - W, tau) for e in running if not e["success"]])
    neg, pos = neg[~np.isnan(neg)], pos[~np.isnan(pos)]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    thr = np.quantile(neg, 1 - fpr)
    return float((pos > thr).mean())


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
        r = dict(naive_auroc=nv, checkpoints={})
        line = f"{name:22s} naive {nv:5.2f} |"
        for tau in args.checkpoints:
            a_, npos, nneg = checkpoint_auroc(eps, name, tau)
            lo, hi = bootstrap(eps, lambda x: checkpoint_auroc(x, name, tau)[0])
            det = detect_at_fpr(eps, name, tau)
            r["checkpoints"][tau] = dict(auroc=a_, ci95=[lo, hi], n_fail=npos, n_success=nneg,
                                         detected_at_10pct_false_alarms=det)
            line += f" t={tau}: {a_:4.2f} [{lo:.2f},{hi:.2f}] det@10%FA {det:4.0%} |"
        results[sub_name][name] = r
        print(line)

# ---------- 3. paired comparisons: is signal A really better than signal B? ----------
# Both AUROCs are computed on the SAME bootstrap resample each time, so the shared luck of the draw
# cancels out. If the 95% CI of the difference stays above 0, A beats B beyond chance.
comparisons = {}
pairs = [c.split(":") for c in args.compare]
pairs = [(a, b) for a, b in pairs if a in signal_names and b in signal_names]
if pairs:
    print("\n=== paired comparisons: AUROC(A) - AUROC(B), 95% CI, share of resamples where A > B ===")
for sub_name, eps in subsets.items():
    for a, b in pairs:
        line = f"{sub_name:15s} {a} vs {b}:"
        for tau in args.checkpoints:
            diff = checkpoint_auroc(eps, a, tau)[0] - checkpoint_auroc(eps, b, tau)[0]
            boots = []
            for _ in range(args.n_boot):
                idx = rng.integers(0, len(eps), len(eps))
                rs = [eps[i] for i in idx]
                d_ = checkpoint_auroc(rs, a, tau)[0] - checkpoint_auroc(rs, b, tau)[0]
                if not np.isnan(d_):
                    boots.append(d_)
            boots = np.array(boots)
            lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) else (np.nan, np.nan)
            share = float((boots > 0).mean()) if len(boots) else float("nan")
            comparisons.setdefault(sub_name, {}).setdefault(f"{a}:{b}", {})[tau] = dict(
                diff=float(diff), ci95=[float(lo), float(hi)], share_A_better=share)
            mark = " *" if lo > 0 else ""
            line += f"  t={tau}: {diff:+.2f} [{lo:+.2f},{hi:+.2f}] {share:4.0%}{mark}"
        print(line)
if pairs:
    print("(* = whole 95% CI above 0, i.e. A beats B beyond chance at that checkpoint)")
results["paired_comparisons"] = comparisons

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as fh:
    json.dump(dict(window=W, n_episodes=len(episodes), n_success=n_s, n_fail=n_f, results=results), fh, indent=2)
print(f"\nsaved {args.out}")
print("Sanity: 'time' and 'random' should have matched AUROC near 0.5. "
      "If 'time' has a high NAIVE AUROC, that is the episode-length trap.")
