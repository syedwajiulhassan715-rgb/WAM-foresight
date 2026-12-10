"""Collect PushT episodes with LeRobot's pretrained Diffusion Policy for WAM Foresight.

Run in the `lerobot` conda env. One .npz file per episode, so a crash never loses a batch.

Per step it saves:
  frames (224x224, for NanoWM), pusher/block state, executed absolute action, coverage.
At every planning step (every 8 steps) it also saves:
  the executed action chunk (8 actions) and K extra sampled chunks from the same observation
  (for the action-disagreement signal).
"""
import argparse
import time
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the PushT env)
import numpy as np
import torch

from lerobot.envs.utils import preprocess_observation
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

p = argparse.ArgumentParser()
p.add_argument("--out_dir", default="~/data/episodes")
p.add_argument("--n_episodes", type=int, default=100)
p.add_argument("--start_seed", type=int, default=2000)
p.add_argument("--n_samples", type=int, default=5, help="extra sampled chunks per planning step")
p.add_argument("--max_steps", type=int, default=300)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

out_dir = Path(args.out_dir).expanduser()
out_dir.mkdir(parents=True, exist_ok=True)
dev = args.device

POLICY = "lerobot/diffusion_pusht"
policy = DiffusionPolicy.from_pretrained(POLICY)
policy.config.device = dev
policy.to(dev).eval()
preprocessor, postprocessor = make_pre_post_processors(
    policy.config, pretrained_path=POLICY,
    preprocessor_overrides={"device_processor": {"device": dev}},
)


def to_env_actions(norm_actions: torch.Tensor) -> np.ndarray:
    """Normalized policy actions (..., 2) -> absolute pusher targets in pixels (..., 2)."""
    shape = norm_actions.shape
    out = postprocessor(norm_actions.reshape(-1, shape[-1]))
    return out.reshape(shape).detach().cpu().numpy().astype(np.float32)


env = gym.make(
    "gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array",
    observation_width=96, observation_height=96,          # what the policy sees
    max_episode_steps=args.max_steps,
)
u = env.unwrapped

for ep in range(args.n_episodes):
    seed = args.start_seed + ep
    path = out_dir / f"episode_{seed}.npz"
    if path.exists():
        print(f"skip {path.name} (exists)")
        continue
    t0 = time.time()
    obs, info = env.reset(seed=seed)
    policy.reset(); preprocessor.reset(); postprocessor.reset()

    rec = {k: [] for k in ["frames", "agent", "block", "angle", "vel", "actions", "coverage"]}
    plan_steps, exec_chunks, sampled_chunks = [], [], []
    success, t = False, 0
    while True:
        # --- record the state BEFORE acting (frame t pairs with action t) ---
        rec["frames"].append(u._get_img(u._draw(), width=224, height=224, render_action=False))
        rec["agent"].append(np.array(u.agent.position, dtype=np.float32))
        rec["block"].append(np.array(u.block.position, dtype=np.float32))
        rec["angle"].append(float(u.block.angle))
        rec["vel"].append(np.array(u.agent.velocity, dtype=np.float32))
        rec["coverage"].append(float(u._get_coverage()))

        batch = preprocess_observation(obs)
        batch["task"] = [""]
        batch = preprocessor(batch)

        replanning = len(policy._queues.get(ACTION, [])) == 0
        with torch.inference_mode():
            first = policy.select_action(batch)                   # normalized (1, 2)
            if replanning:
                executed = torch.cat([first.unsqueeze(1),
                                      torch.stack(list(policy._queues[ACTION]), dim=1)], dim=1)  # (1, 8, 2)
                # K extra plans from the very same observation history, in one batch.
                obs_hist = {k: torch.stack(list(policy._queues[k]), dim=1).repeat_interleave(args.n_samples, 0)
                            for k in (OBS_STATE, OBS_IMAGES)}
                samples = policy.diffusion.generate_actions(obs_hist)               # (K, 8, 2)
                plan_steps.append(t)
                exec_chunks.append(to_env_actions(executed)[0])
                sampled_chunks.append(to_env_actions(samples))

        action = to_env_actions(first)[0]                          # absolute target (2,)
        rec["actions"].append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        t += 1
        if terminated:
            success = True
        if terminated or truncated:
            break

    np.savez_compressed(
        path,
        frames=np.stack(rec["frames"]).astype(np.uint8),       # [T, 224, 224, 3]
        agent=np.stack(rec["agent"]),                          # [T, 2]
        block=np.stack(rec["block"]),                          # [T, 2]
        angle=np.array(rec["angle"], dtype=np.float32),        # [T]
        vel=np.stack(rec["vel"]),                              # [T, 2]
        actions=np.stack(rec["actions"]),                      # [T, 2] executed absolute targets
        coverage=np.array(rec["coverage"], dtype=np.float32),  # [T]
        plan_steps=np.array(plan_steps, dtype=np.int32),       # [P] step index of each replanning
        exec_chunks=np.stack(exec_chunks),                     # [P, 8, 2]
        sampled_chunks=np.stack(sampled_chunks),               # [P, K, 8, 2]
        success=np.array(success), length=np.array(t), seed=np.array(seed),
    )
    print(f"episode seed={seed}: {'SUCCESS' if success else 'fail'}  steps={t}  "
          f"max_cov={max(rec['coverage']):.2f}  {time.time() - t0:.0f}s")
