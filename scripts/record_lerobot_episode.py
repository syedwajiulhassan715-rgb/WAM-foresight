"""Record one PushT episode in LeRobot's simulator (gym-pusht) for the NanoWM compatibility test.

Run in the `lerobot` conda env. A simple scripted pusher drives into the T block,
so the episode has real contacts. Saves frames, states and absolute actions to .npz.
"""
import argparse

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the PushT env)
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--out", default="compat_episode.npz")
p.add_argument("--steps", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

rng = np.random.default_rng(args.seed)
env = gym.make(
    "gym_pusht/PushT-v0",
    obs_type="pixels_agent_pos",
    render_mode="rgb_array",
    observation_width=224,   # DINO-WM renders at 224, NanoWM then resizes to 256
    observation_height=224,
)
obs, info = env.reset(seed=args.seed)
u = env.unwrapped

frames, agent, block, angle, vel, actions = [], [], [], [], [], []
waypoint = None
for t in range(args.steps):
    a_pos = np.array(u.agent.position, dtype=np.float32)
    b_pos = np.array(u.block.position, dtype=np.float32)
    frames.append(obs["pixels"])
    agent.append(a_pos)
    block.append(b_pos)
    angle.append(float(u.block.angle))
    vel.append(np.array(u.agent.velocity, dtype=np.float32))

    # New waypoint every 10 steps: a random point on/near the block -> pusher bumps into it.
    if t % 10 == 0:
        waypoint = b_pos + rng.normal(0, 30, size=2)
    # Move at most ~25 px per step (DINO-WM moves have std ~21 px), plus a little noise.
    step = np.clip(waypoint - a_pos, -25, 25) + rng.normal(0, 5, size=2)
    action = np.clip(a_pos + step, 0, 512).astype(np.float32)   # gym-pusht wants ABSOLUTE targets
    actions.append(action)
    obs, reward, terminated, truncated, info = env.step(action)

np.savez_compressed(
    args.out,
    frames=np.stack(frames).astype(np.uint8),       # [T, 224, 224, 3]
    agent=np.stack(agent),                          # [T, 2]  pusher position before the action
    block=np.stack(block),                          # [T, 2]
    angle=np.array(angle, dtype=np.float32),        # [T]
    vel=np.stack(vel),                              # [T, 2]
    actions=np.stack(actions),                      # [T, 2]  absolute targets
)
print(f"saved {args.out}: {len(actions)} steps, frame shape {frames[0].shape}")
