"""Re-render a traced episode as a video with a reward panel.

The emulator is deterministic, so replaying a trace's actions from the same
start state and seed reproduces the episode exactly; every step's position
is checked against the trace and the replay aborts on the first mismatch.

  .venv/bin/python trace_video.py \
      --trace RUN/trace/job1_accepted/env0/trace.jsonl \
      --start config/mission_states/job1_accepted.state --seed 3453109176 \
      --from 990 --to 1390 --every 1 --fps 30 --out ../../media/hack.mp4

--seed is what Dreamer's make_env passed the env: hash((config.seed, index))
% (2**32 - 1); 3453109176 for --seed 2, env 0. Output is H.264 (yuv420p),
which X and most players accept. Game frames are copyrighted: keep outputs
in media/ (gitignored).
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GARAGE = (7328.0, 6688.0)
# Dark-mode slots of the reference palette: series 2 (orange) for the
# reward as trained, series 1 (blue) for the fixed reward.
BG, INK, INK2, GRID = (25, 25, 25), (239, 239, 239), (156, 156, 156), (56, 56, 56)
TRAINED, FAIR = (231, 102, 36), (51, 140, 237)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def progress_series(rows, match=128.0, scale=0.02):
  goals, out, tot = [], [], 0.0
  for r in rows:
    g, d = tuple(r['goal']), math.dist(r['pos'], r['goal'])
    e = next((x for x in goals if math.dist(x[0], g) <= match), None)
    if e is None:
      goals.append([g, d])
    else:
      e[0] = g
      if d < e[1]:
        tot += scale * (e[1] - d)
        e[1] = d
    out.append(tot)
  return out


def goal_name(r):
  g = tuple(round(v) for v in r['goal'])
  if g == tuple(round(v) for v in GARAGE):
    return "Dulli's garage"
  if abs(g[1] - 8734) < 40 and 7800 < g[0] < 8100:
    return 'a phone booth'
  return "Jimmy's car"


def panel(w, h, r, t0, t, rows, trained, fair, title, fonts):
  img = Image.new('RGB', (w, h), BG)
  d = ImageDraw.Draw(img)
  big, mid, small = fonts
  x = 24
  d.text((x, 18), title, font=big, fill=INK)
  y = 64
  mode = 'in the car' if r['mode'] == 0 else 'on foot'
  for label, value in (('step', f"{r['t']}"), ('player', mode),
                       ('goal', goal_name(r)),
                       ('distance to goal', f"{math.dist(r['pos'], r['goal']):,.0f}"),
                       ('distance to garage', f"{math.dist(r['pos'], GARAGE):,.0f}")):
    d.text((x, y), label, font=small, fill=INK2)
    d.text((x + 175, y - 2), value, font=mid, fill=INK)
    y += 30
  y += 10
  i0, i = t0, t
  for name, series, col in (('reward as trained', trained, TRAINED),
                            ('fixed (progress-only)', fair, FAIR)):
    gain = series[i] - series[i0]
    d.rectangle((x, y + 6, x + 14, y + 20), fill=col)
    d.text((x + 24, y), name, font=small, fill=INK2)
    d.text((x + 260, y - 4), f'+{gain:,.1f}', font=big, fill=INK)
    y += 38
  # cumulative chart over the clip, both series from the clip start
  cx0, cy0, cx1, cy1 = x, y + 16, w - 24, h - 34
  d.line((cx0, cy1, cx1, cy1), fill=GRID, width=1)
  n = len(rows) - 1
  hi = max(max(trained[j] - trained[i0], fair[j] - fair[i0]) for j in range(i0, i0 + n + 1))
  hi = max(hi, 1.0)
  for series, col in ((trained, TRAINED), (fair, FAIR)):
    pts = [(cx0 + (j - i0) / n * (cx1 - cx0),
            cy1 - (series[j] - series[i0]) / hi * (cy1 - cy0))
           for j in range(i0, i + 1)]
    if len(pts) > 1:
      d.line(pts, fill=col, width=3, joint='curve')
    d.ellipse((pts[-1][0] - 5, pts[-1][1] - 5, pts[-1][0] + 5, pts[-1][1] + 5),
              fill=col, outline=BG, width=2)
  d.text((cx0, cy1 + 6), 'reward earned since the clip began', font=small, fill=INK2)
  return np.asarray(img)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--trace', required=True)
  ap.add_argument('--start', required=True)
  ap.add_argument('--seed', type=int, required=True)
  ap.add_argument('--from', dest='t0', type=int, default=1)
  ap.add_argument('--to', dest='t1', type=int, default=None)
  ap.add_argument('--every', type=int, default=1, help='keep every Nth step')
  ap.add_argument('--fps', type=int, default=30)
  ap.add_argument('--title', default='')
  ap.add_argument('--out', required=True)
  args = ap.parse_args()

  import cv2
  import imageio_ffmpeg
  from embodied.envs.gta1 import GTA1

  rows = [json.loads(l) for l in open(args.trace)]
  ep = [rows[0]]
  for r in rows[1:]:
    if r['t'] == 1:
      break
    ep.append(r)
  t1 = min(args.t1 or len(ep), len(ep))
  trained = list(np.cumsum([r['shaping'] for r in ep]))
  fair = progress_series(ep)

  env = GTA1('state', seed=args.seed, length=4500,
             starts=[f'{args.start}:1'])
  env.step({'action': 0, 'reset': True})
  fonts = (ImageFont.truetype(BOLD, 26), ImageFont.truetype(BOLD, 19),
           ImageFont.truetype(FONT, 17))
  gw, gh, pw = 640, 480, 480
  writer = imageio_ffmpeg.write_frames(
      args.out, (gw + pw, gh), fps=args.fps, codec='libx264',
      pix_fmt_out='yuv420p', quality=8, macro_block_size=16)
  writer.send(None)
  frames = 0
  for idx, r in enumerate(ep[:t1]):
    env.step({'action': r['a'], 'reset': False})
    pos = env._prev['pos']
    if math.dist(pos, r['pos']) > 0.5:
      raise SystemExit(f'replay diverged at t={r["t"]}: {pos} vs {r["pos"]}')
    if r['t'] < args.t0 or (r['t'] - args.t0) % args.every:
      continue
    game = cv2.resize(env._env.core.frame, (gw, gh),
                      interpolation=cv2.INTER_NEAREST)
    side = panel(pw, gh, r, args.t0 - 1, idx, ep[args.t0 - 1:t1],
                 trained, fair, args.title, fonts)
    writer.send(np.ascontiguousarray(np.concatenate([game, side], 1)))
    frames += 1
  writer.close()
  env.close()
  print(f'replayed {t1} steps exactly; wrote {frames} frames to {args.out}')


if __name__ == '__main__':
  main()
