"""Run the scripted manager from a start state and save screenshots at
chosen steps, for seeing what a trace cannot show (what blocks the
player, what the arrow says).

  .venv/bin/python learning/options/snapshot.py --start config/boot.state \
      --at 110 --at 400 --out /tmp/shots
"""

import argparse
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--start', required=True)
  ap.add_argument('--at', type=int, action='append', required=True)
  ap.add_argument('--seed', type=int, default=1000)
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  from gta1env.env import GTA1Config, GTA1Env
  from manager import ScriptedManager
  os.makedirs(args.out, exist_ok=True)
  env = GTA1Env(GTA1Config(
      frameskip=4, noop_max=30, grayscale=True, obs_width=64, obs_height=64,
      frame_stack=1, cash_scale=0, score_scale=0, death_penalty=0,
      distance_scale=0, novelty_scale=0, respawn_distance=0, reward_clip=1e9),
      seed=args.seed, render_mode='rgb_array')
  env.set_boot_states([args.start])
  mgr = ScriptedManager()
  _, info = env.reset()
  mgr.reset(info)
  for t in range(1, max(args.at) + 1):
    a = mgr.act(info)
    _, _, dead, _, info = env.step(a)
    if t in args.at:
      st = mgr.prev
      path = os.path.join(args.out, f't{t}.png')
      cv2.imwrite(path, cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
      print(t, path, 'pos', round(st['x']), round(st['y']), 'h', st['heading'],
            'opt', mgr.option and mgr.option.name, mgr.option and mgr.option.goal,
            'msg', (info.get('message') or '')[:60])
  env.close()


if __name__ == '__main__':
  main()
