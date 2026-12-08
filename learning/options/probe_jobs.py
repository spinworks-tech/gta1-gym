"""Make a start state per park-phone job with the player beside the job's
first arrow target (diagnostics only: the teleport is a RAM write, see
docs/ram-writes.md). Jobs 2-4's first targets are off the road map, so
the scripted manager cannot walk there from the opening.

  .venv/bin/python learning/options/probe_jobs.py --booth 1 \
      --out config/mission_states/job2_at_target.state

The manager answers booth --booth from config/boot.state; once the arrow
leaves the phone row, the player is written at (--dx, --dy) from the
target and the game settles before the state is saved.
"""

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from options import COAST, read  # noqa: E402

PLAYER_X, PLAYER_Y = 0x2C96C, 0x2C970
FIX = 65536


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--booth', type=int, required=True)
  ap.add_argument('--dx', type=float, default=0.0)
  ap.add_argument('--dy', type=float, default=-40.0)
  ap.add_argument('--settle', type=int, default=40)
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  os.chdir(REPO)
  from gta1env.env import GTA1Config, GTA1Env
  from manager import ROW_MID, ROW_RADIUS, ScriptedManager
  env = GTA1Env(GTA1Config(
      frameskip=4, episode_steps=100000, noop_max=0, sticky_prob=0.0,
      grayscale=True, obs_width=64, obs_height=64, frame_stack=1,
      cash_scale=0, score_scale=0, death_penalty=0, distance_scale=0,
      novelty_scale=0, respawn_distance=0, reward_clip=1e9), seed=0)
  env.set_boot_states(['config/boot.state'])
  _, info = env.reset()
  mgr = ScriptedManager(ram=env.ram, booth=args.booth)
  mgr.reset(info)
  for n in range(4000):
    st = read(info, env.ram)
    t = st['target']
    if not st['no_job'] and math.hypot(t[0] - ROW_MID[0], t[1] - ROW_MID[1]) > ROW_RADIUS:
      break
    _, _, _, _, info = env.step(mgr.act(info))
  else:
    sys.exit('job not accepted')
  print(f'accepted by step {n}: target {t}, brief {info.get("message", "")!r}')
  i32 = env.ram.view(np.int32)
  x, y = t[0] + args.dx, t[1] + args.dy
  i32[PLAYER_X // 4] = int(x * FIX)
  i32[PLAYER_Y // 4] = int(y * FIX)
  for _ in range(args.settle):
    _, _, _, _, info = env.step(COAST)
  st = read(info, env.ram)
  if st['lives'] < 4 or st['failed'] or 'WASTED' in (info.get('status_banner') or ''):
    sys.exit(f'died after the teleport: {info.get("status_banner")!r}, lives {st["lives"]}')
  print(f'after teleport: pos ({st["x"]:.0f}, {st["y"]:.0f}) target {st["target"]} '
        f'stage {st["stage"]} mode {st["mode"]}')
  env.save_state(args.out)
  print('saved', args.out)
  env.close()


if __name__ == '__main__':
  main()
