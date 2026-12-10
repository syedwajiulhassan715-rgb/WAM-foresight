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
