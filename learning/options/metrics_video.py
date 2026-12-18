"""Video of a scripted-manager episode with a live options panel.

Game frame on the left; on the right the quantities the options layer
runs on, read from RAM every step: the active option, its goal and step
budget, the termination signals (distance to the option goal against its
radius, ctrl_mode), the manager's progress (distance to the arrow target,
waypoints left, score) and the tally of option terminations so far. Also
writes `<out>.metrics.jsonl`, one row per step, for charts.

Deterministic: `--seed N --episode K` is episode K of run_scripted.py's
worker seed N, given the same --booth, --cars, --grid, --sticky and --length
(env i of a --procs run has seed N+i). Game frames are copyrighted: keep
outputs in media/.

  .venv/bin/python learning/options/metrics_video.py \
      --start config/mission_states/job1_in_car.state --seed 1001 \
      --out media/oak_wip_in_car.mp4

Job 2 from the opening, as evaluated:

  .venv/bin/python learning/options/metrics_video.py \
      --start config/boot.state --booth 1 --cars 3 --grid --sticky 0.1 \
      --length 9000 --seed 51004 --episode 2 --out media/job2.mp4
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

BG, INK, INK2, GRID = (25, 25, 25), (239, 239, 239), (156, 156, 156), (56, 56, 56)
BLUE, ORANGE, GREEN, RED = (51, 140, 237), (231, 102, 36), (76, 175, 80), (229, 57, 53)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
GARAGE = (7328.0, 6688.0)
CAR = (10720.0, 6240.0)
DIEGO = (7072.0, 544.0)
BIKE = (3488.0, 2144.0)


def goal_label(mgr, opt):
  if opt is None or opt.goal is None:
    return ''
  g = opt.goal
  if math.dist(g, GARAGE) < 80:
    return "Dulli's garage"
  if math.dist(g, CAR) < 80:
    return "Jimmy's car"
  if math.dist(g, DIEGO) < 80:
    return "Diego's garage"
  if math.dist(g, BIKE) < 80:
    return "the job's motorbike"
  if abs(g[1] - 8734) < 40 and 7800 < g[0] < 8100:
    return 'phone booth'
  if mgr.plan and opt.goal == mgr.plan[0]:
    return f'waypoint ({len(mgr.plan) - 1} more)'
  return f'({g[0]:.0f}, {g[1]:.0f})'


def bar(d, x, y, w, frac, col, h=10):
  d.rectangle((x, y, x + w, y + h), fill=GRID)
  d.rectangle((x, y, x + int(w * max(0.0, min(1.0, frac))), y + h), fill=col)


class Panel:

  def __init__(self, w, h, title, start_name):
    self.w, self.h = w, h
    self.title, self.start = title, start_name
    self.big = ImageFont.truetype(BOLD, 21)
    self.mid = ImageFont.truetype(BOLD, 18)
    self.small = ImageFont.truetype(FONT, 15)
    self.tiny = ImageFont.truetype(FONT, 13)
    self.target_hist = []
    self.score_hist = []

  def draw(self, m, mgr):
    img = Image.new('RGB', (self.w, self.h), BG)
    d = ImageDraw.Draw(img)
    x = 20
    d.text((x, 12), self.title, font=self.big, fill=INK)
    d.text((x, 42), f'start: {self.start}    step {m["t"]}', font=self.small, fill=INK2)
    # active option
    y = 74
    d.text((x, y), 'OPTION', font=self.tiny, fill=INK2)
    y += 16
    col = {'drive_to': BLUE, 'walk_to': GREEN, 'enter_car': ORANGE,
           'exit_car': ORANGE, 'wait': INK2}.get(m['opt'] or '', INK2)
    d.rectangle((x, y + 3, x + 12, y + 17), fill=col)
    d.text((x + 20, y - 2), f'{m["opt"] or "-"}', font=self.mid, fill=INK)
    d.text((x + 150, y), m['goal_label'], font=self.small, fill=INK2)
    y += 26
    d.text((x, y), f'steps in option {m["opt_t"]} / {m["opt_budget"]}', font=self.tiny, fill=INK2)
    bar(d, x + 260, y + 3, 180, m['opt_t'] / max(m['opt_budget'], 1), col)
    y += 20
    d.text((x, y), f'to option goal {m["opt_dist"]:,.0f} (radius {m["opt_radius"]:.0f})',
           font=self.tiny, fill=INK2)
    if m['opt_start_dist']:
      bar(d, x + 260, y + 3, 180, 1 - m['opt_dist'] / m['opt_start_dist'], col)
    y += 20
    d.text((x, y), f'ctrl_mode: {"in vehicle" if m["mode"] == 0 else "on foot"}   '
                   f'actions masked: {m["masked"]}', font=self.tiny, fill=INK2)
    # mission
    y += 30
    d.text((x, y), 'MISSION (what the manager sees)', font=self.tiny, fill=INK2)
    y += 18
    for label, value in (('distance to arrow target', f'{m["target_dist"]:,.0f}'),
                         ('waypoints left', f'{m["waypoints"]}'),
                         ('score gained', f'${m["score"]:,}'),
                         ('enter_exit presses', f'{m["enter_exit"]}')):
      d.text((x, y), label, font=self.small, fill=INK2)
      d.text((x + 230, y - 2), value, font=self.mid, fill=INK)
      y += 24
    # sparkline of distance to target
    self.target_hist.append(m['target_dist'])
    cx0, cy0, cx1, cy1 = x, y + 8, self.w - 20, y + 78
    d.line((cx0, cy1, cx1, cy1), fill=GRID)
    hi = max(max(self.target_hist), 1.0)
    n = max(len(self.target_hist), m.get('length_hint', 1))
    pts = [(cx0 + i / n * (cx1 - cx0), cy1 - v / hi * (cy1 - cy0))
           for i, v in enumerate(self.target_hist)]
    if len(pts) > 1:
      d.line(pts, fill=ORANGE, width=2)
    d.text((cx0, cy1 + 4), 'distance to arrow target over the episode', font=self.tiny, fill=INK2)
    # tally
    y = cy1 + 30
    d.text((x, y), 'OPTION TERMINATIONS (from RAM)', font=self.tiny, fill=INK2)
    y += 18
    tally = m['tally']
    i = 0                    # two columns: the panel is 480 high
    for name in ('walk_to', 'enter_car', 'drive_to', 'exit_car', 'pull_out', 'wait'):
      s, f, p = (tally.get(f'{name}_{k}', 0) for k in ('success', 'fail', 'preempted'))
      if s or f or p or name == m['opt']:
        cx, cy = x + 225 * (i % 2), y + 16 * (i // 2)
        d.text((cx, cy), name, font=self.tiny, fill=INK2)
        d.text((cx + 75, cy), f'{s} ok', font=self.tiny, fill=GREEN)
        d.text((cx + 125, cy), f'{f} fail', font=self.tiny, fill=RED if f else INK2)
        if p:
          d.text((cx + 170, cy), f'{p} cut', font=self.tiny, fill=INK2)
        i += 1
    if m['end']:
      d.text((x + 200, 66), f'EPISODE END: {m["end"].upper()}', font=self.mid,
             fill=GREEN if m['end'] == 'paid' else RED)
    return np.asarray(img)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--start', required=True)
  ap.add_argument('--seed', type=int, default=1000)
  ap.add_argument('--episode', type=int, default=0)
  ap.add_argument('--length', type=int, default=4500)
  ap.add_argument('--sticky', type=float, default=0.0, help='as run_scripted.py (its default is 0.1)')
  ap.add_argument('--booth', type=int, default=0, choices=range(4), help='as run_scripted.py; 1 is job 2')
  ap.add_argument('--cars', type=int, default=1, choices=range(4), help='as run_scripted.py')
  ap.add_argument('--grid', nargs='?', default=None, const='config/nyc_grid.npz', help='as run_scripted.py')
  ap.add_argument('--speed', type=int, default=1, help='keep every Nth step')
  ap.add_argument('--fps', type=int, default=15)
  ap.add_argument('--title', default='OaK WIP: options, RAM termination')
  ap.add_argument('--hold', type=int, default=30, help='frames to hold the last one')
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  import cv2
  import imageio_ffmpeg
  from gta1env.env import GTA1Config, GTA1Env
  from manager import ScriptedManager
  from options import ENTER_EXIT, read
  from run_scripted import run_episode

  env = GTA1Env(GTA1Config(
      frameskip=4, episode_steps=args.length, noop_max=30, sticky_prob=args.sticky, grayscale=True,
      obs_width=64, obs_height=64, frame_stack=1, cash_scale=0, score_scale=0,
      death_penalty=0, distance_scale=0, novelty_scale=0, respawn_distance=0,
      reward_clip=1e9), seed=args.seed, render_mode='rgb_array')
  env.set_boot_states([args.start])
  roadmap = walkmap = None
  if args.grid:
    from roadmap import Roadmap
    roadmap = Roadmap.from_grid(args.grid)
    walkmap = Roadmap.from_grid(args.grid, walk=True)
  mgr = ScriptedManager(roadmap=roadmap, walkmap=walkmap, ram=env.ram if args.cars else None,
                        take_cars='job' if args.cars == 3 else args.cars > 1, booth=args.booth)
  for _ in range(args.episode):
    run_episode(env, mgr, args.length)

  gw, gh, pw = 640, 480, 480
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  writer = imageio_ffmpeg.write_frames(
      args.out, (gw + pw, gh), fps=args.fps, codec='libx264',
      pix_fmt_out='yuv420p', quality=6, macro_block_size=16)
  writer.send(None)
  panel = Panel(pw, gh, args.title, os.path.basename(args.start).replace('.state', ''))
  mfile = open(args.out + '.metrics.jsonl', 'w')

  obs, info = env.reset()
  mgr.reset(info)
  n = ee = 0
  end = None
  last_frame = None
  score0 = int(info.get('score', 0))
  while True:
    a = mgr.act(info)
    obs, _, dead, trunc, info = env.step(a)
    a = mgr.executed(env._last_action)   # sticky actions may repeat the last
    n += 1
    ee += a == ENTER_EXIT
    st = read(info)
    end = mgr.outcome(st, dead)
    if trunc or n >= args.length:
      end = end or 'timeout'
    opt = mgr.option
    tally = {}
    for nm, _, status, _ in mgr.log:
      tally[f'{nm}_{status}'] = tally.get(f'{nm}_{status}', 0) + 1
    goal = mgr.goal_of(st)
    m = dict(
        t=n, a=a, pos=(round(st['x']), round(st['y'])), mode=st['mode'],
        opt=opt.name if opt else None, goal_label=goal_label(mgr, opt),
        opt_t=opt.t if opt else 0, opt_budget=opt.budget if opt else 0,
        opt_dist=math.dist((st['x'], st['y']), opt.goal) if opt and opt.goal else 0.0,
        opt_radius=opt.radius if opt else 0.0,
        opt_start_dist=opt.start_dist if opt else 0.0,
        masked=14 - len(opt.allowed) if opt else 0,
        target_dist=math.dist((st['x'], st['y']), goal),
        waypoints=max(len(mgr.plan) - 1, 0), score=st['score'] - score0,
        enter_exit=ee, tally=tally, end=end,
        length_hint=args.length // 2)
    mfile.write(json.dumps(m) + '\n')
    if n % args.speed == 0 or end:
      game = cv2.resize(env.render(), (gw, gh), interpolation=cv2.INTER_NEAREST)
      side = panel.draw(m, mgr)
      last_frame = np.ascontiguousarray(np.concatenate([game, side], 1))
      writer.send(last_frame)
    if end:
      break
  for _ in range(args.hold):
    writer.send(last_frame)
  writer.close()
  mfile.close()
  env.close()
  print(f'{n} steps, end={end}, score={st["score"] - score0} -> {args.out}')


if __name__ == '__main__':
  main()
