"""Charts for the run-1 write-up (README, run1/). Reads the gitignored run
directory; writes PNGs with no game imagery, so they can be committed.

  /mnt/datafast/GTA1Sim/.venv/bin/python run1_charts.py
"""

import glob
import json
import math
import pathlib
import statistics as st
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_video import progress_series  # noqa: E402

RUN = pathlib.Path('/mnt/datafast/GTA1Sim/runs/dreamer_cdp/gta1_state_20261129')
OUT = HERE / 'run1'
OUT.mkdir(exist_ok=True)

# Reference palette, light mode.
SURFACE, INK, INK2, GRID = '#ffffff', '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9c9c9c'
GARAGE, CAR, PHONE = (7328, 6688), (10720, 6240), (7843, 8734)
STARTS = [('boot', 'Game opening', 31 + 77 + 68),
          ('job1_accepted', 'Job 1 accepted', 77 + 68),
          ('job1_in_car', "In Jimmy's car", 68)]

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': GRID,
    'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.titlecolor': INK, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})


def stats(arm, start):
  rows = []
  for f in glob.glob(str(RUN / 'eval' / f'{arm}_{start}' / '**' / 'stats.jsonl'),
                     recursive=True):
    rows += [json.loads(l) for l in open(f)]
  return rows


def episode(start):
  rows = [json.loads(l) for l in open(RUN / 'trace' / start / 'env0' / 'trace.jsonl')]
  ep = [rows[0]]
  for r in rows[1:]:
    if r['t'] == 1:
      break
    ep.append(r)
  return ep


def strip(ax, x, ys, color, label, side=1):
  """Dots plus a median bar; the label sits outside the pair (side -1 =
  left of the strip), so it never lands on the other strip's dots."""
  rng = np.random.default_rng(0)
  jit = rng.uniform(-0.16, 0.16, len(ys))
  ax.scatter(x + jit, ys, s=26, color=color, edgecolor=SURFACE, linewidth=1,
             zorder=3)
  med = st.median(ys)
  ax.plot([x - 0.24, x + 0.24], [med, med], color=INK, linewidth=2, zorder=4)
  ax.annotate(f'{label}\nmedian {med:,.0f}', (x + side * 0.28, med),
              va='center', ha='left' if side > 0 else 'right', fontsize=10,
              color=INK)


def fig_scores():
  fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
  for ax, (key, title, _) in zip(axes, STARTS):
    r = [x['game_score'] for x in stats('random', key)]
    p = [x['game_score'] for x in stats('policy', key)]
    strip(ax, 0, r, GRAY, 'random', side=-1)
    strip(ax, 1, p, BLUE, 'Dreamer')
    ax.set_title(title, loc='left')
    ax.set_xticks([0, 1], ['random', 'Dreamer'])
    ax.set_xlim(-1.35, 1.95)
    ax.grid(axis='x', visible=False)
  axes[0].set_ylabel('game score per episode ($)')
  axes[0].yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
  boot = stats('policy', 'boot')
  car = sum(r['game_score'] >= 5000 for r in boot)
  fig.suptitle(f'From the game\'s opening, the agent answers a phone and gets into '
               f'the job car (+$5,000) in {car} of {len(boot)} episodes', x=0.01, ha='left',
               fontsize=13, fontweight='bold', color=INK)
  fig.text(0.01, -0.03, 'About 40 full episodes per dot cloud (4,500 steps each), '
           'final checkpoint vs uniform-random actions. It never delivers the car '
           '(+$20,000); started in the car it is no better than random.',
           fontsize=9.5, color=INK2)
  fig.savefig(OUT / 'fig1_scores.png')
  plt.close(fig)


def fig_shaping():
  fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
  for ax, (key, title, honest) in zip(axes, STARTS):
    r = [x['shaping'] for x in stats('random', key)]
    p = [x['shaping'] for x in stats('policy', key)]
    strip(ax, 0, r, GRAY, 'random', side=-1)
    strip(ax, 1, p, BLUE, 'Dreamer')
    ax.axhline(honest, color=ORANGE, linewidth=2, linestyle=(0, (5, 3)), zorder=2)
    ax.annotate(f'most an honest run\ncan earn: {honest}', (-1.3, honest + 6),
                fontsize=9.5, color=INK, va='bottom', ha='left')
    ax.set_title(title, loc='left')
    ax.set_xticks([0, 1], ['random', 'Dreamer'])
    ax.set_xlim(-1.35, 1.95)
    ax.grid(axis='x', visible=False)
  axes[0].set_ylabel('distance-shaping reward per episode')
  fig.suptitle('…but it collected far more "progress" reward than the job '
               'can honestly pay', x=0.01, ha='left', fontsize=13,
               fontweight='bold', color=INK)
  fig.text(0.01, -0.03, 'Honest ceiling = the straight-line distance of each '
           'remaining leg (phone, car, garage) × 0.02, the shaping scale.',
           fontsize=9.5, color=INK2)
  fig.savefig(OUT / 'fig2_shaping.png')
  plt.close(fig)


def fig_trace():
  ep = episode('job1_accepted')
  t = [r['t'] for r in ep]
  trained = np.cumsum([r['shaping'] for r in ep])
  fair = progress_series(ep)
  fig, ax = plt.subplots(figsize=(13, 5))
  ax.plot(t, trained, color=ORANGE, linewidth=2)
  ax.plot(t, fair, color=BLUE, linewidth=2)
  ax.axhline(145, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
  ax.annotate('honest ceiling for this start: 145', (t[-1], 145), xytext=(0, 6),
              textcoords='offset points', ha='right', fontsize=9.5, color=INK2)
  ax.annotate(f'reward it was trained on: {trained[-1]:.0f}', (t[-1], trained[-1]),
              xytext=(-6, 8), textcoords='offset points', ha='right',
              fontsize=10.5, color=INK, fontweight='bold')
  ax.annotate(f'progress-only fix: {fair[-1]:.0f}', (t[-1], fair[-1]),
              xytext=(-6, -16), textcoords='offset points', ha='right',
              fontsize=10.5, color=INK, fontweight='bold')
  car = next(r['t'] for r in ep if r['score'] >= 5000)
  ax.axvline(car, color=GRID, linewidth=1.5, zorder=0)
  ax.annotate('gets into Jimmy\'s car (+$5,000)\nthen: hop, get out, get in, repeat',
              (car, 5), xytext=(8, 0), textcoords='offset points', fontsize=10,
              color=INK, va='bottom')
  flips = sum(1 for a, b in zip(ep, ep[1:]) if a['mode'] != b['mode'] and b['t'] > car)
  ax.set_xlabel('agent step (4 frames each)')
  ax.set_ylabel('cumulative shaping reward')
  ax.set_xlim(0, t[-1] * 1.01)
  ax.set_ylim(0, max(trained) * 1.12)
  ax.set_title('One episode, replayed: after reaching the car, the reward it was '
               'trained on keeps climbing while real progress stops', loc='left')
  fig.text(0.01, -0.04, f'Start: job 1 accepted. {flips} get-in/get-out flips after '
           'reaching the car. Both curves are the same trajectory, scored two ways.',
           fontsize=9.5, color=INK2)
  fig.savefig(OUT / 'fig3_episode.png')
  plt.close(fig)


def fig_map():
  ep = episode('job1_accepted')
  car_t = next(r['t'] for r in ep if r['score'] >= 5000)
  fig, ax = plt.subplots(figsize=(9, 7.5))
  pre = [r for r in ep if r['t'] <= car_t]
  post = [r for r in ep if r['t'] > car_t]
  ax.plot([r['pos'][0] for r in pre], [r['pos'][1] for r in pre], color=GRAY,
          linewidth=1.5, zorder=2)
  for mode, col, name in ((2, BLUE, 'on foot'), (0, ORANGE, 'in the car')):
    pts = [r['pos'] for r in post if r['mode'] == mode]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=8, color=col,
               linewidth=0, zorder=3, label=f'after the car: {name}')
  for (x, y), name in ((GARAGE, "Dulli's garage\n(the delivery goal)"),
                       (CAR, "Jimmy's car"),):
    ax.scatter([x], [y], s=140, marker='s' if 'garage' in name else 'o',
               color=SURFACE, edgecolor=INK, linewidth=2, zorder=5)
    ax.annotate(name, (x, y), xytext=(14, -26) if name == "Jimmy's car" else (10, 8),
                textcoords='offset points',
                fontsize=10.5, color=INK, fontweight='bold')
  ax.annotate('walk from the job start', (pre[len(pre) // 2]['pos'][0],
              pre[len(pre) // 2]['pos'][1]), xytext=(8, -14),
              textcoords='offset points', fontsize=9.5, color=INK2)
  best = min(math.dist(r['pos'], GARAGE) for r in post)
  ax.set_aspect('equal')
  ax.invert_yaxis()                 # world y grows southward; north up
  ax.set_xlabel('world x')
  ax.set_ylabel('world y (north up)')
  ax.legend(loc='upper left', frameon=False, labelcolor=INK, markerscale=3.5)
  ax.set_title('Where it went after reaching the car: short hops and '
               f'get-out/get-in loops,\nnever closer than {best:,.0f} units to the '
               'garage', loc='left')
  fig.savefig(OUT / 'fig4_map.png')
  plt.close(fig)


if __name__ == '__main__':
  fig_scores()
  fig_shaping()
  fig_trace()
  fig_map()
  print('wrote', sorted(p.name for p in OUT.glob('*.png')))
