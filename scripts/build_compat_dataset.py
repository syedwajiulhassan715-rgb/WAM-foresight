"""Turn the recorded LeRobot episode into a tiny dataset in DINO-WM's PushT format.

Run with NanoWM's env:  ./nanowm python <this file> --npz ... --out ...
Writes two episodes with the SAME frames:
  episode 0: actions converted correctly  (rel = absolute target - pusher position)
  episode 1: the same actions flipped     (rel * -1, deliberately wrong)
If our conversion is right, NanoWM should imagine episode 0 clearly better than episode 1.
"""
import argparse
import os
from pathlib import Path

import imageio
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--npz", required=True)
p.add_argument("--out", required=True, help="new DATASET_DIR, e.g. ~/data/compat")
p.add_argument("--dino_train", required=True, help="real .../pusht_noise/train folder")
p.add_argument("--dino_val", default=None, help="real .../pusht_noise/val folder (for a side-by-side picture)")
args = p.parse_args()

d = np.load(os.path.expanduser(args.npz))
out_root = Path(os.path.expanduser(args.out)) / "pusht_noise"
val = out_root / "val"
(val / "obses").mkdir(parents=True, exist_ok=True)

# NanoWM's config reads train/ for the training data; point it at the real DINO-WM train folder.
train_link = out_root / "train"
if not train_link.exists():
    train_link.symlink_to(Path(os.path.expanduser(args.dino_train)).resolve())

T = len(d["actions"])
states = np.concatenate([d["agent"], d["block"], d["angle"][:, None]], axis=1)   # [T, 5] like DINO-WM
abs_a = d["actions"]
rel_a = abs_a - d["agent"]            # DINO-WM env: target = pusher position + relative action

S = torch.tensor(np.stack([states, states]), dtype=torch.float32)               # [2, T, 5]
V = torch.tensor(np.stack([d["vel"], d["vel"]]), dtype=torch.float32)            # [2, T, 2]
A_abs = torch.tensor(np.stack([abs_a, abs_a]), dtype=torch.float32)
A_rel = torch.tensor(np.stack([rel_a, -rel_a]), dtype=torch.float32)             # ep1 = wrong on purpose

torch.save(S, val / "states.pth")
torch.save(V, val / "velocities.pth")
torch.save(A_abs, val / "abs_actions.pth")
torch.save(A_rel, val / "rel_actions.pth")
torch.save(torch.tensor([T, T]), val / "seq_lengths.pth")
for i in range(2):
    imageio.mimwrite(val / "obses" / f"episode_{i:03d}.mp4", list(d["frames"]), fps=10)

print(f"wrote {val}: 2 episodes x {T} steps")
print(f"mean |rel action| = {np.abs(rel_a).mean():.1f} px  (DINO-WM std is about 21 px)")

# Side-by-side picture: LeRobot frame (left) vs DINO-WM frame (right), both 224x224.
if args.dino_val:
    dino_mp4 = Path(os.path.expanduser(args.dino_val)) / "obses" / "episode_000.mp4"
    dino_frame = imageio.get_reader(dino_mp4).get_data(0)
    if dino_frame.shape[:2] != (224, 224):
        import cv2
        dino_frame = cv2.resize(dino_frame, (224, 224))
    side = np.concatenate([d["frames"][0], dino_frame[..., :3]], axis=1)
    imageio.imwrite(Path(os.path.expanduser(args.out)) / "lerobot_vs_dinowm.png", side)
    print(f"saved {Path(os.path.expanduser(args.out)) / 'lerobot_vs_dinowm.png'}")
