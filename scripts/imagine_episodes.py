"""Imagination signals for WAM Foresight: run NanoWM on every planning step of every collected episode.

Run with NanoWM's Python (GPU), from the nano-world-model folder:
  ./nanowm python ~/wam-foresight/scripts/imagine_episodes.py --episodes ~/data/episodes --out ~/data/signals

For each planning step t (every 8 sim steps) of an episode:
  1. context  = the real frame at step t
  2. actions  = the actions that were actually executed from t on, converted to NanoWM's format
                (relative = absolute target - pusher position, / 100, normalized with DINO-WM train stats)
  3. NanoWM imagines the frames at t+5, t+10, t+15, K times with different noise ("K futures")
  4. compare in the VAE latent space (the model's own image features):
       surprise                  = mean squared error between imagined and REAL future latents
       imagination_disagreement  = how much the K imagined futures disagree with each other (variance)
Plans too close to the episode end (no real frame at t+15) get NaN.
Output: one signals_<seed>.npz per episode (skipped if it already exists -> safe to restart).
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

p = argparse.ArgumentParser()
p.add_argument("--episodes", default="~/data/episodes")
p.add_argument("--out", default="~/data/signals")
p.add_argument("--nanowm_root", default="~/nano-world-model")
p.add_argument("--config", default="ckpt/pusht/config.yaml", help="relative to nanowm_root")
p.add_argument("--ckpt", default="ckpt/pusht/model.safetensors", help="relative to nanowm_root")
p.add_argument("--stats", default=None, help="action stats .pt (default: first action_train_*.pt in DINO-WM train cache)")
p.add_argument("--dino_train", default="~/data/dino_wm/pusht_noise/train")
p.add_argument("--n_futures", type=int, default=3, help="K imagined futures per plan")
p.add_argument("--plans_per_batch", type=int, default=2, help="GPU batch = plans_per_batch * n_futures")
p.add_argument("--steps", type=int, default=10, help="DDIM sampling steps (25 was used in the tests)")
p.add_argument("--scheduling", default="full_sequence", choices=["full_sequence", "sequential", "pyramid"])
p.add_argument("--every", type=int, default=1, help="use every n-th plan (2 = half the plans, 2x faster)")
p.add_argument("--limit", type=int, default=None, help="only the first N episodes (for testing)")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--action_mode", default="real", choices=["real", "shifted"],
               help="real = executed actions; shifted = the same episode's actions 40 steps later "
                    "(realistic-looking but WRONG actions: ablation to test if action-conditioning matters)")
args = p.parse_args()

root = Path(args.nanowm_root).expanduser()
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "src" / "sample"))
from omegaconf import OmegaConf  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from latent_codecs import (get_model_latent_channels, get_model_latent_size,  # noqa: E402
                           load_autoencoder_kl, resolve_latent_codec_config)
from models import get_models  # noqa: E402
from diffusion import create_diffusion  # noqa: E402
from diffusion.df_sample import dfot_sample  # noqa: E402
from sampling_utils import encode_frames, resize_frames  # noqa: E402

torch.manual_seed(args.seed)
torch.set_grad_enabled(False)
dev = args.device
out_dir = Path(args.out).expanduser()
out_dir.mkdir(parents=True, exist_ok=True)

# ---------- model, VAE, diffusion (same setup as NanoWM's rollout.py) ----------
cfg = OmegaConf.load(root / args.config)
cfg.model.num_sampling_steps = args.steps
cfg.experiment.infra.compile = False
cfg.model.latent_size = get_model_latent_size(cfg)
C_LAT = get_model_latent_channels(cfg)
model = get_models(cfg).to(dev)
sd = load_file(str(root / args.ckpt))
sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
model.load_state_dict(sd)
model.eval()
vae = load_autoencoder_kl(resolve_latent_codec_config(cfg).model_path).to(dev).eval()
VAE_PREC = getattr(cfg.experiment.infra, "vae_precision", "fp32")
diffusion = create_diffusion(
    timestep_respacing=str(args.steps),
    noise_schedule=cfg.experiment.diffusion.noise_schedule,
    pred_name=cfg.experiment.diffusion.pred_name,
    diffusion_steps=cfg.experiment.diffusion.diffusion_steps,
    snr_gamma=cfg.experiment.diffusion.snr_gamma,
    zero_terminal_snr=cfg.experiment.diffusion.zero_terminal_snr,
)
NF = int(cfg.model.num_frames)             # 4 = 1 context + 3 imagined
FI = int(cfg.dataset.frame_interval)       # 5 sim steps per world-model frame
IMG = int(cfg.model.image_size)            # 256
STAB = float(cfg.experiment.diffusion.get("history_stabilization_level", 0.02) or 0.02)

# ---------- action normalization stats from DINO-WM training data ----------
stats_path = args.stats or sorted(glob.glob(str(Path(args.dino_train).expanduser() / "wm_stats_cache" / "action_train_*.pt")))[0]
st = torch.load(stats_path, map_location="cpu", weights_only=True)
A_MEAN, A_STD = st["mean"].float().numpy(), st["std"].float().numpy() + 1e-6
print(f"action stats from {stats_path}: mean {A_MEAN}, std {A_STD}")


def to_latents(frames_uint8):
    """[N, 224, 224, 3] uint8 -> [N, 1, C, h, w] VAE latents (same preprocessing as NanoWM)."""
    x = torch.from_numpy(frames_uint8).float().div(255).permute(0, 3, 1, 2)       # [N, 3, H, W] in [0,1]
    x = resize_frames(x, (IMG, IMG), "stretch") * 2 - 1                            # [-1, 1], 256x256
    return encode_frames(vae, x.unsqueeze(1), dev, vae_precision=VAE_PREC)        # [N, 1, C, h, w]


def nanmean_rows(x):
    """Mean over horizons per plan; NaN for plans that were not imagined."""
    out = np.full(len(x), np.nan, np.float32)
    ok = ~np.isnan(x).all(1)
    out[ok] = np.nanmean(x[ok], 1)
    return out


files = sorted(glob.glob(os.path.join(os.path.expanduser(args.episodes), "episode_*.npz")))
if args.limit:
    files = files[: args.limit]
K = args.n_futures
for f in files:
    d = np.load(f)
    seed = int(d["seed"])
    out_path = out_dir / f"signals_{seed}.npz"
    if out_path.exists():
        print(f"skip seed {seed} (exists)")
        continue
    t0 = time.time()
    frames, T = d["frames"], int(d["length"])
    rel = (d["actions"] - d["agent"]) / 100.0                                      # [T, 2]
    if args.action_mode == "shifted":
        rel = np.roll(rel, -40, axis=0)                                            # wrong timing, same statistics
    acts = (rel - A_MEAN) / A_STD
    plan_t = d["plan_steps"].astype(int)
    P = len(plan_t)
    surprise_h = np.full((P, NF - 1), np.nan, np.float32)
    disagree_h = np.full((P, NF - 1), np.nan, np.float32)

    todo = [i for i in range(0, P, args.every) if plan_t[i] + (NF - 1) * FI < T]   # need real frame at t+15
    for b in range(0, len(todo), args.plans_per_batch):
        idx = todo[b: b + args.plans_per_batch]
        ts = plan_t[idx]
        ctx = to_latents(frames[ts])                                               # [B, 1, C, h, w]
        real = torch.cat([to_latents(frames[ts + k * FI]) for k in range(1, NF)], 1)   # [B, 3, C, h, w]
        win = []
        for t in ts:                                                               # NF*FI = 20 actions per window
            a = acts[t: t + NF * FI]
            if len(a) < NF * FI:                                                   # pad past the episode end
                a = np.concatenate([a, np.repeat(a[-1:], NF * FI - len(a), 0)], 0)
            win.append(a)
        win = torch.tensor(np.stack(win), dtype=torch.float32, device=dev)
        win = rearrange(win, "b (n f) d -> b n (f d)", n=NF)                       # [B, 4, 10]
        B = len(idx)
        ctx_k = ctx.repeat_interleave(K, 0)                                        # [B*K, 1, ...]
        win_k = win.repeat_interleave(K, 0)
        pred = dfot_sample(
            diffusion=diffusion, model=model.forward,
            shape=(B * K, NF, C_LAT, ctx.shape[-2], ctx.shape[-1]),
            context=ctx_k, n_context_frames=1, scheduling_mode=args.scheduling,
            num_sampling_steps=args.steps,
            model_kwargs=dict(y=None, use_fp16=False, action=win_k),
            device=dev, progress=False, eta=0.0, clip_denoised=False,
            n_generate_frames=NF - 1, history_stabilization_level=STAB,
        )[:, 1:NF].float()                                                         # [B*K, 3, C, h, w]
        pred = rearrange(pred, "(b k) f c h w -> b k f c h w", k=K)
        err = ((pred - real.unsqueeze(1).float()) ** 2).mean(dim=(3, 4, 5))       # [B, K, 3]
        spread = pred.var(dim=1, unbiased=False).mean(dim=(2, 3, 4))               # [B, 3]
        surprise_h[idx] = err.mean(1).cpu().numpy()
        disagree_h[idx] = spread.cpu().numpy()

    sfx = "" if args.action_mode == "real" else f"_{args.action_mode}"          # e.g. surprise_shifted
    np.savez(out_path, plan_steps=plan_t,
             **{f"surprise{sfx}": nanmean_rows(surprise_h),
                f"surprise_h1{sfx}": surprise_h[:, 0], f"surprise_h2{sfx}": surprise_h[:, 1],
                f"surprise_h3{sfx}": surprise_h[:, 2],
                f"imagination_disagreement{sfx}": nanmean_rows(disagree_h)})
    print(f"seed {seed}: {len(todo)}/{P} plans imagined, {'SUCCESS' if bool(d['success']) else 'fail'}, "
          f"{time.time() - t0:.0f}s", flush=True)
print("done")
