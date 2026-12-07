# WAM Foresight: working notes

## Mon 7 Dec: environment
- Setup: Windows + WSL2 Ubuntu 24.04, RTX 3060 Laptop (6 GB VRAM), driver 617, PyTorch 2.15.0+cu132, Python 3.12 (conda env `lerobot`)
- Problem: C: had 8 GB free. Fix: moved the Ubuntu distro to D: with `wsl --manage Ubuntu --move`. First attempts failed (vhdx in use) because Docker Desktop kept the WSL VM alive; `wsl --shutdown; wsl --manage ...` in one line worked.
- Problem: `lerobot-eval` failed with missing `diffusers`. Fix: install `.[pusht,diffusion]`, not just `.[pusht]`.
- Baseline: lerobot/diffusion_pusht, 20 episodes, seed 1000: 12/20 success (60%, 95% CI 39–78%). 23 s/episode at batch 10.
- Observation: two kinds of failure. Clear failures peak at max_reward ~0.45–0.49 (ep 11, 13, 14); near-misses peak at 0.98–0.99 (ep 8, 10). Near-misses may be impossible to warn about. Consider reporting AUROC for clear failures separately.
- Policy facts for Tue: 96×96 image + 2D state, 2 obs frames, horizon 16, executes 8 actions per chunk, actions = 2D pusher target positions, DDPM 100 steps.
- Next: Tue — Nano World Models compatibility check, Track 1/2 decision by evening.
