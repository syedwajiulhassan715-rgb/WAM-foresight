# WAM Foresight: working notes

## Mon 7 Dec: environment
- Setup: Windows + WSL2 Ubuntu 24.04, RTX 3060 Laptop (6 GB VRAM), driver 617, PyTorch 2.15.0+cu132, Python 3.12 (conda env `lerobot`)
- Problem: C: had 8 GB free. Fix: moved the Ubuntu distro to D: with `wsl --manage Ubuntu --move`. First attempts failed (vhdx in use) because Docker Desktop kept the WSL VM alive; `wsl --shutdown; wsl --manage ...` in one line worked.
- Problem: `lerobot-eval` failed with missing `diffusers`. Fix: install `.[pusht,diffusion]`, not just `.[pusht]`.
- Baseline: lerobot/diffusion_pusht, 20 episodes, seed 1000: 12/20 success (60%, 95% CI 39–78%). 23 s/episode at batch 10.
- Observation: two kinds of failure. Clear failures peak at max_reward ~0.45–0.49 (ep 11, 13, 14); near-misses peak at 0.98–0.99 (ep 8, 10). Near-misses may be impossible to warn about. Consider reporting AUROC for clear failures separately.
- Policy facts for Tue: 96×96 image + 2D state, 2 obs frames, horizon 16, executes 8 actions per chunk, actions = 2D pusher target positions, DDPM 100 steps.
- Next: Tue — Nano World Models compatibility check, Track 1/2 decision by evening.

## Mon 7 Dec (evening): Nano World Models
- NanoWM env: separate uv env (Py 3.11, torch 2.7.1+cu128), doctor passed. Checkpoint knightnemo/nanowm-b2-dino-wm-pusht-100k in ~/nano-world-model/ckpt/pusht (converted safetensors -> model.pt, since find_model uses torch.load).
- DINO-WM pusht_noise data in ~/data/dino_wm (18685 train / 21 val episodes). Action stats (rel actions / 100): mean ~0, std ~0.21.
- Patched NanoWM: added get_seq_length to PushTDataSource (upstream bug, rollout.py crashed).
- Test on its own PushT val data (1 episode, 25 DDIM steps, 1 context frame, 7 imagined frames): PSNR 31.6-32.1 vs 27.3-27.5 for repeat-last-frame baseline. Works. 2.8 GB peak VRAM, ~1.3 s per imagined frame.
- Caveat: both samples from the same episode; PSNR inflated by empty background.
- Speed risk: ~4 h per 100 episodes for one imagined future at 25 steps. Try batching futures and fewer DDIM steps.
- Next: feed converted LeRobot frames (256x256) + actions (abs -> rel /100, groups of 5) -> Track 1/2 decision.

## Thu 10 Dec: Track 1/2 decision
- Compat test: LeRobot gym-pusht episode (scripted pusher, 100 steps, frames 224) packed into DINO-WM format; NanoWM rollout 11 frames, 25 DDIM steps, train action stats.
- Correct actions: 23.43 dB vs 21.52 repeat baseline (+1.9). Flipped actions: 21.86 (+0.3). Model uses our converted actions in the right direction.
- Conversion confirmed: rel = absolute target - pusher position (DINO-WM env: target = agent.position + rel), /100, 5 steps per WM step.
- Gap vs own data (+1.9 vs +4.5 dB): wilder test episode, 11-frame horizon, 1 episode only. Report as limitation.
- DECISION: Track 1 (NanoWM). Reason: action conditioning works; Track 2 costs training time we don't have.
- Note: rollout sometimes slows to 5-23 s/frame (GPU memory spill or other apps on GPU) - watch for this.

## Thu 10 Dec: results (100 episodes: 73 success, 27 fail; 18 near-misses, 9 clear failures)
- Eval: checkpoint-matched AUROC (t=40/80/120, W=40), bootstrap 95% CI, det@10% false alarms.
- Episode-length trap on real data: naive AUROC of `time` = 0.99, of `random` = 0.75. Matched: 0.50 / ~0.5.
- Surprise (NanoWM, latent MSE, mean of 3 horizons): 0.58 / 0.69 [0.55,0.80] / 0.63 [0.48,0.76]; flags 41% of failures at 10% FA by t=120.
- Motion control (pixel change, no WM): 0.58 / 0.57 / 0.53; 22% at 10% FA. Surprise > motion at t=80/120, CIs overlap -> paired bootstrap TODO.
- Imagination disagreement: 0.61 / 0.63 / 0.59. Action disagreement: 0.61 / 0.53 / 0.40 (weakest, below motion).
- Clear failures (n=9): surprise 0.65 / 0.74 / 0.78 vs motion 0.59 / 0.53 / 0.50. Wide CIs.
- Design mistakes caught by control signals: (1) pooled matched windows leaked time (time AUROC 0.68), (2) onset-matched windows unusable (successes end early), (3) warning-time metric had the length trap (random "warned" 78%). All fixed.
- Collection: 4 duplicate background processes crashed the GPU; fixed with one self-restarting runner.

## PRE-REGISTRATION (Thu 10 Dec, evening) - written BEFORE the replication data exists
Replication set: seeds 2100-2299 (200 new episodes), same policy, same collection script.
Analysis: scripts/eval_signals.py exactly as in this commit (checkpoints 40/80/120, W=40, 1000 bootstraps,
clear failure = max coverage < 0.8). No changes to signals, thresholds or windows after seeing the data.
Primary predictions (all failures, t=80):
  P1. Surprise AUROC 95% CI lower bound > 0.5.
  P2. Paired difference surprise - motion > 0 (95% CI above 0).
Secondary:
  S1. Surprise - action_disagreement > 0 at t=80 and t=120.
  S2. Same patterns on clear failures.
  S3. Ablation (original 100 episodes): surprise with real actions > surprise with shifted (wrong) actions.
Whatever comes out gets reported, including failed predictions.

## Fri 11 Dec: REPLICATION RESULT (200 held-out episodes, seeds 2100-2299: 124 success, 76 fail, 23 clear)
Analysis unchanged from pre-registration commit.
- P1 CONFIRMED: surprise AUROC t=80 = 0.60 [0.52, 0.67] (first batch: 0.70; replication is the estimate to trust).
- P2 CONFIRMED: surprise - motion t=80 = +0.14 [+0.06, +0.23], 100% of resamples. Motion itself ~0.46-0.50.
- S1 NOT CONFIRMED: surprise - action_disagreement (all failures) t=80 +0.04 (77%), t=120 +0.09 (93%).
- S2 CONFIRMED: clear failures, surprise vs motion * at t=40/80/120 (+0.15/+0.31/+0.28); vs action * at t=80/120.
- Clear failures: surprise AUROC 0.71 (t=80), 0.72 (t=120); 48% flagged at 10% false alarms by t=120.
- Imagination disagreement behaves like surprise (vs motion * at t=80/120).
- Overnight run: laptop went down at 05:57 during stage 2; one 0-byte signals file set aside; restarted, resumed cleanly.
- S3 (ablation) pending.

## Fri 11 Dec: ABLATION RESULT (S3, original 100 episodes, shifted = same actions 40 steps later)
- S3 CONFIRMED for surprise: real - shifted t=80 = +0.21 [+0.05, +0.37] (all), +0.39 [+0.18, +0.60] (clear); t=120 clear +0.29 *.
- Surprise with wrong actions = chance: AUROC 0.50 (all, t=80), 0.40 (clear); no better than motion (shifted - motion < 0).
- Imagination disagreement depends less on actions: real - shifted t=80 +0.13 (95%), no star.
- Conclusion: the warning comes from imagining the consequences of the EXECUTED actions, not from generic video prediction.
