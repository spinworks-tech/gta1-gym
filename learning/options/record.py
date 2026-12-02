"""Record the scripted manager playing one episode as a video.

The emulator and the manager are deterministic, so `--seed N --episode K`
reproduces episode K of `run_scripted.py` worker seed N exactly. Frames
are the game's own 320x240 output, 15 per second of game time at
frameskip 4; `--speed` drops frames to play faster. Writes raw mp4v with
OpenCV; convert to H.264 with `--ffmpeg PATH` (imageio_ffmpeg's binary).
Game frames are copyrighted: keep outputs in media/ (gitignored).

  .venv/bin/python learning/options/record.py \
      --start config/mission_states/job1_in_car.state --seed 1000 \
      --out media/options_in_car.mp4
"""

import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))


def label(frame, text):
  out = np.ascontiguousarray(frame[:, :, ::-1])
  cv2.rectangle(out, (0, 0), (320, 14), (0, 0, 0), -1)
  cv2.putText(out, text, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
              (255, 255, 255), 1, cv2.LINE_AA)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--start', required=True)
  ap.add_argument('--seed', type=int, default=1000)
  ap.add_argument('--episode', type=int, default=0)
  ap.add_argument('--length', type=int, default=4500)
  ap.add_argument('--speed', type=int, default=1, help='keep every Nth frame')
  ap.add_argument('--scale', type=int, default=2)
  ap.add_argument('--ffmpeg', default='')
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  from gta1env.env import GTA1Config, GTA1Env
  from manager import ScriptedManager
  from run_scripted import run_episode
  env = GTA1Env(GTA1Config(
      frameskip=4, episode_steps=args.length, noop_max=30, grayscale=True,
      obs_width=64, obs_height=64, frame_stack=1, cash_scale=0, score_scale=0,
      death_penalty=0, distance_scale=0, novelty_scale=0, respawn_distance=0,
      reward_clip=1e9), seed=args.seed, render_mode='rgb_array')
  env.set_boot_states([args.start])
  mgr = ScriptedManager(ram=env.ram, take_cars=False)
  for _ in range(args.episode):          # burn earlier episodes of this seed
    run_episode(env, mgr, args.length)
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  raw = args.out + '.raw.mp4'
  size = (320 * args.scale, 240 * args.scale)
  writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*'mp4v'),
                           15.0, size)
  n = [0]

  class Tap:               # wraps env.step to grab frames
    def __getattr__(self, k):
      return getattr(env, k)

    def reset(self, **kw):
      return env.reset(**kw)

    def step(self, a):
      out = env.step(a)
      n[0] += 1
      if n[0] % args.speed == 0:
        st = mgr.prev
        opt = mgr.option.name if mgr.option else '-'
        text = (f't{n[0]} {opt} ${st["score"]} '
                f'{"car" if st["mode"] == 0 else "foot"} x{args.speed}')
        f = label(env.render(), text)
        if args.scale != 1:
          f = cv2.resize(f, size, interpolation=cv2.INTER_NEAREST)
        writer.write(f)
      return out

  stats = run_episode(Tap(), mgr, args.length)
  writer.release()
  env.close()
  print(stats)
  if args.ffmpeg:
    subprocess.run([args.ffmpeg, '-y', '-loglevel', 'error', '-i', raw,
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    args.out], check=True)
    os.remove(raw)
  else:
    os.rename(raw, args.out)
  print('wrote', args.out)


if __name__ == '__main__':
  main()
