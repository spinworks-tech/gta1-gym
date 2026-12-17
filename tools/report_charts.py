#!/usr/bin/env python3
"""Draw the charts of docs/report/ into docs/images/report/.

Everything that was measured is read from the run files (runs/, gitignored),
so the charts cannot drift from the data. Job geography uses logged positions
only, never the game's map. No game imagery is drawn.

    .venv/bin/python tools/report_charts.py

One colour per kind of agent throughout: aqua for the options agent, blue for
a single flat policy (PPO, Dreamer), orange for the options agent with a
learned driver, grey for random play.
"""
import json
import os
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'learning', 'options'))
from summarize import delivered, load, wilson  # noqa: E402

RUNS = os.path.join(ROOT, 'runs')
OUT = os.path.join(ROOT, 'docs', 'images', 'report')

OPT, FLAT, LEARNED, RANDOM = '#00b894', '#257de0', '#f47230', '#9aa0a6'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SEEDS = ('s1000', 's3000')
PAIR = ('s1000', 's3000', 's5000', 's7000', 's9000')

plt.rcParams.update({
    'font.size': 9, 'text.color': INK, 'axes.edgecolor': AXIS,
    'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.titlecolor': INK, 'axes.axisbelow': True})


def style(ax, grid='x'):
  ax.spines[['top', 'right'] + (['left'] if grid == 'x' else [])].set_visible(False)
  ax.grid(axis=grid, color=GRID, linewidth=0.8)
  ax.tick_params(length=0)


def save(fig, name):
  os.makedirs(OUT, exist_ok=True)
  fig.savefig(os.path.join(OUT, name), dpi=170, bbox_inches='tight', facecolor='white')
  plt.close(fig)
  print(name)


def legend(ax, items, **kw):
  ax.legend(handles=[plt.Line2D([], [], marker='s', ls='', ms=7, color=c, label=n)
                     for n, c in items],
            frameon=False, fontsize=8, labelcolor=INK2, handletextpad=0.3, **kw)


def episodes(*dirs, first=None):
  rows = [r for d in dirs for r in load(os.path.join(RUNS, d), first)]
  assert rows, dirs
  return rows


def trace(d, env, episode):
  """Steps of one traced episode; t restarts at 1 in each."""
  out, i, prev = [], -1, float('inf')
  with open(os.path.join(RUNS, d, f'env{env}', 'trace.jsonl')) as f:
    for line in f:
      r = json.loads(line)
      i += r['t'] <= prev
      prev = r['t']
      if i == episode:
        out.append(r)
  return out


# -- the job 1 arms, by start -------------------------------------------------

STARTS = ('far', 'in_car', 'accepted', 'opening')
LONG = dict(far='job1_route_far', in_car='job1_in_car', accepted='job1_accepted',
            opening='boot')
POLICE = dict(far='police_job1_route_far', in_car='police', accepted='police_job1_accepted',
              opening='police_boot')


def arm(name, start):
  o, s = 'options/', LONG[start]
  if name in ('random', 'dreamer5'):
    return episodes(f'{o}baselines_sticky/{name}/{s}', first=10)
  if name in ('v1_sticky', 'v2'):
    return episodes(f'{o}{name}/{s}')
  if name == 'police':
    b = f'{o}police/{POLICE[start]}'
    return episodes(*([f'{b}_s1000', f'{b}_s3000'] if start == 'in_car' else [b, f'{b}_s3000']))
  if name in ('v3', 'grid15'):
    return episodes(*[f'{o}grid/{name}_{start}_{x}' for x in SEEDS])
  s = dict(LONG, far='route_far', in_car='in_car', accepted='accepted')[start]
  return episodes(*[f'{o}drive_ppo/eval/{name}_{s}_{x}' for x in SEEDS])


def delivery():
  arms = [('random play', 'random', RANDOM),
          ('Dreamer run 5 (flat, learned)', 'dreamer5', FLAT),
          ('options, scripted v1', 'v1_sticky', OPT),
          ('options, scripted v2', 'v2', OPT),
          ('options, scripted v3 (police rule)', 'police', OPT),
          ('options, learned driver + police rule', 'run3shield', LEARNED),
          ('options, scripted on the city map', 'grid15', OPT)]
  fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharey=True)
  for ax, starts, title in ((axes[0], STARTS, 'all four start states'),
                            (axes[1], ('opening',), 'from the game opening only')):
    for y, (label, key, color) in zip(range(len(arms))[::-1], arms):
      rows = [r for s in starts for r in arm(key, s)]
      k, n = sum(map(delivered, rows)), len(rows)
      lo, hi = wilson(k, n)
      ax.barh(y, 100 * k / n, height=0.58, color=color)
      ax.plot([100 * lo, 100 * hi], [y, y], color=INK, lw=1.2, solid_capstyle='butt')
      ax.text(100 * hi + 2, y, f'{k}/{n}', va='center', fontsize=8.5)
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel('episodes that delivered job 1 (%)')
    ax.set_title(title, loc='left', fontsize=9.5)
    style(ax)
  axes[0].set_yticks(range(len(arms))[::-1], [a[0] for a in arms])
  fig.suptitle('Only the options agent delivers job 1 from every start', x=0.01, ha='left',
               fontsize=11)
  fig.legend(handles=[plt.Line2D([], [], marker='s', ls='', ms=7, color=c, label=n) for n, c in
                      (('random', RANDOM), ('flat policy', FLAT), ('options, scripted', OPT),
                       ('options, learned driver', LEARNED))],
             loc='lower center', ncol=4, frameon=False, fontsize=8, labelcolor=INK2,
             bbox_to_anchor=(0.55, -0.07))
  fig.tight_layout()
  save(fig, 'job1_delivery.png')


# -- flat policies --------------------------------------------------------------

def ppo_run1():
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  ea = EventAccumulator(os.path.join(RUNS, 'gta1_run1'), size_guidance={'scalars': 0})
  ea.Reload()

  def binned(tag, width=250_000):
    bins = {}
    for s in ea.Scalars(tag):
      bins.setdefault(s.step // width, []).append(s.value)
    return [((b + 0.5) * width / 1e6, sum(v) / len(v)) for b, v in sorted(bins.items())]

  fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True)
  for ax, tag, title in ((axes[0], 'charts/episodic_return', 'shaped return per episode'),
                         (axes[1], 'losses/entropy', 'policy entropy (uniform = 2.64)')):
    xs, ys = zip(*binned(tag))
    ax.plot(xs, ys, color=FLAT, lw=2)
    ax.set_title(title, loc='left', fontsize=9.5)
    ax.axvline(7.0, color=INK2, lw=1.2, ls=(0, (5, 4)))
    style(ax, 'y')
  axes[0].text(7.1, axes[0].get_ylim()[0] + 0.3, 'peak near 7M', color=INK2, fontsize=8)
  axes[1].set_ylim(0, 2.8)
  axes[1].set_xlabel('environment steps (millions)')
  fig.suptitle('PPO run 1: the return climbs, then falls as the policy stops exploring',
               x=0.01, ha='left', fontsize=11)
  fig.tight_layout()
  save(fig, 'ppo_run1.png')


DREAMER = {1: 'gta1_state_20261129', 2: 'gta1_state_run2_progress', 3: 'gta1_state_run3_route',
           4: 'gta1_state_run4_bridge', 5: 'gta1_state_run5_endpay'}


def dreamer_starts():
  starts = [('job1_route_near', '248'), ('job1_route_far', '846'), ('job1_route_1800', '1,792'),
            ('job1_in_car', "3,400\n(Jimmy's car)")]
  fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9), sharey=True)
  for ax, run in zip(axes, (3, 4, 5)):
    for x, (s, _) in enumerate(starts):
      d = f'dreamer_cdp/{DREAMER[run]}/eval/policy_{s}'
      if not os.path.isdir(os.path.join(RUNS, d)):
        ax.text(x, 3, 'not run', ha='center', color=INK2, fontsize=8)
        continue
      rows = episodes(d)
      # runs 3-4 played on after delivery; only job pay takes the score past 20,000
      k = sum(r['game_score'] >= 20000 or r['end'] == 'paid' for r in rows)
      ax.bar(x, 100 * k / len(rows), width=0.5, color=FLAT)
      ax.text(x, 100 * k / len(rows) + 3, f'{k:,}/{len(rows):,}', ha='center', fontsize=8.5)
    ax.set_xticks(range(len(starts)), [s[1] for s in starts])
    ax.set_ylim(0, 112)
    ax.set_title(f'run {run}', loc='left', fontsize=9.5)
    style(ax, 'y')
  axes[0].set_ylabel('delivered (%)')
  axes[1].set_xlabel('distance from the garage at the start (world units)')
  fig.suptitle('Dreamer delivers only when the episode starts close to the garage', x=0.01,
               ha='left', fontsize=11)
  fig.tight_layout()
  save(fig, 'dreamer_starts.png')


def enter_exit():
  med = lambda rows: 100 * statistics.median(r['enter_exit_frac'] for r in rows)
  rows = [('PPO run 2', 34.7, FLAT)]  # learning/run2/README.md: 3 traced episodes
  rows += [(f'Dreamer run {i}', med(episodes(f'dreamer_cdp/{d}/eval/policy_boot')), FLAT)
           for i, d in DREAMER.items()]
  rows += [('options, scripted v3', med(arm('police', 'opening')), OPT)]
  fig, ax = plt.subplots(figsize=(7.2, 2.9))
  for y, (label, v, c) in zip(range(len(rows))[::-1], rows):
    ax.barh(y, v, height=0.58, color=c)
    ax.text(v + 0.5, y, f'{v:.1f}', va='center', fontsize=8.5, zorder=3,
            bbox=dict(fc='white', ec='none', pad=0.8))
  ax.axvline(100 / 14, color=INK2, lw=1.5, ls=(0, (5, 4)))
  ax.text(100 / 14 + 0.5, 2.95, 'random play: 7.1', color=INK2, fontsize=8)
  ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
  ax.set_xlabel('enter_exit, % of actions, episodes from the game opening')
  ax.set_title('The get-in/get-out button: one press undoes a drive', loc='left', fontsize=11)
  style(ax)
  legend(ax, [('flat policy', FLAT), ('options agent', OPT)], loc='lower right')
  save(fig, 'enter_exit.png')


# -- options ---------------------------------------------------------------------

def architecture():
  fig, ax = plt.subplots(figsize=(8.4, 6.3))
  ax.set_xlim(0, 100)
  ax.set_ylim(0, 78)
  ax.axis('off')

  def box(x, y, w, h, edge, fill='white', lw=1.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2',
                                ec=edge, fc=fill, lw=lw))

  def text(x, y, t, size=9, color=INK, weight='normal', ha='center'):
    ax.text(x, y, t, fontsize=size, color=color, weight=weight, ha=ha, va='center')

  def arrow(x, y0, y1, label, ha):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle='-|>', mutation_scale=11,
                                 color=INK2, lw=1.4))
    text(x + (1.5 if ha == 'left' else -1.5), (y0 + y1) / 2, label, ha=ha)

  box(0, 64, 100, 13, OPT)
  text(50, 74, 'MANAGER: decides what to do next', 12, weight='bold')
  text(50, 70, "follows the game's yellow arrow, plans a route to it, interrupts when the arrow jumps")
  text(50, 66.3, 'today: hand-written   |   next: learned (#9)', 8.5, INK2)
  arrow(32, 63.5, 56.5, 'starts one option with a goal', 'right')
  arrow(68, 56.5, 63.5, 'option ended: success or failure', 'left')
  box(0, 37, 100, 19, OPT)
  text(50, 53, 'WORKER: decides which button to press', 12, weight='bold')
  for x, w, t in ((3, 17, 'walk_to(x, y)'), (22, 17, 'enter_car'), (41, 18, 'drive_to(x, y)'),
                  (61, 17, 'exit_car'), (80, 17, 'wait')):
    box(x, 46, w, 4.2, AXIS, lw=1.4)
    text(x + w / 2, 48.1, t, 8.5)
  text(50, 43, 'an option = a policy + a stopping rule read from RAM + the buttons it may press')
  text(50, 39.4, 'today: hand-written   |   drive_to also trained with PPO', 8.5, INK2)
  arrow(32, 36.5, 29.5, 'one button press per step', 'right')
  arrow(68, 29.5, 36.5, 'positions, vehicle flag, arrow, score', 'left')
  box(0, 18, 100, 11, AXIS, '#f5f5f5')
  text(50, 26, 'GRAND THEFT AUTO (PS1, 1997), emulated', 12, weight='bold')
  text(50, 21.3, '2 MB of console memory (RAM), read on every step; 14 button combinations')

  steps = trace('options/jobs/booth0', 0, 0)
  text(0, 14, f'A recorded delivery of job 1 from the game opening ({len(steps):,} steps), '
       'to scale.', ha='left')
  spans = []
  for r in steps:
    if spans and spans[-1][0] == r['opt']:
      spans[-1][2] = r['t']
    else:
      spans.append([r['opt'], r['t'], r['t']])
  scale = 100 / len(steps)
  for opt, a, b in spans:
    x, w = (a - 1) * scale, (b - a + 1) * scale
    ax.add_patch(Rectangle((x, 6), w, 5.5, fc={'walk_to': '#e0f6f1', 'drive_to': '#e0f6f1'}
                           .get(opt, OPT), ec=OPT, lw=0.8))
    if w > 12:
      text(x + w / 2, 8.75, {'walk_to': 'walk_to ...', 'drive_to': 'drive_to ...'}[opt], 8.5)
  phone = next(r['t'] for r in steps if r['no_job'] == 0)
  car = next(r['t'] for r in steps if r['mode'] == 0 and r['t'] > phone)
  for t, lab, ha in ((phone, 'phone answered', 'center'), (car, "in Jimmy's car", 'center'),
                     (len(steps), 'paid $20,000', 'right')):
    ax.plot([t * scale] * 2, [3.8, 6], color=INK2, lw=1)
    text(t * scale, 2.3, f'{lab} ({t:,})', 8.5, INK2, ha=ha)
  save(fig, 'options_architecture.png')


def city_map():
  """Same manager on the driven-cell map and the city map: steps and wanted levels."""
  names = dict(far='route far', in_car="in Jimmy's car", accepted='job accepted',
               opening='game opening')
  arms = (('driven-cell map', 'v3', '#8fdccb'), ('city map', 'grid15', OPT))
  fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.0), sharey=True)
  for j, (_, key, color) in enumerate(arms):
    for i, s in enumerate(STARTS):
      rows = arm(key, s)
      y = 3 - i + (0.2 if j == 0 else -0.2)
      vals = (statistics.median(r['length'] for r in rows if delivered(r)),
              sum((r['max_wanted'] or 0) > 0 for r in rows))
      for ax, v, pad in zip(axes, vals, (50, 0.07)):
        ax.barh(y, v, height=0.34, color=color)
        ax.text(v + pad, y, f'{v:,.0f}', va='center', fontsize=8.5)
  axes[0].set_yticks(range(4)[::-1], [names[s] for s in STARTS])
  axes[0].set_title('median steps to deliver', loc='left', fontsize=9.5)
  axes[1].set_title('episodes with a wanted level (of 80)', loc='left', fontsize=9.5)
  axes[0].set_xlim(0, 4400)
  axes[1].set_xlim(0, 6)
  for ax in axes:
    style(ax)
  legend(axes[1], [(a[0], a[2]) for a in arms], loc='upper right')
  fig.suptitle('Planning on the city map: shorter trips, and almost no police', x=0.01,
               ha='left', fontsize=11)
  fig.tight_layout()
  save(fig, 'city_map.png')


def learned_driver():
  arms = [('scripted driver (v3)', 'police', OPT), ('run 1', 'learned', LEARNED),
          ('run 3: sees car speeds', 'run3', LEARNED),
          ('run 4: more patrol-car routes', 'run4', LEARNED),
          ('run 5: run 4 + penalty', 'run5', LEARNED),
          ('run 1 + police rule', 'shield', LEARNED), ('run 3 + police rule', 'run3shield', LEARNED)]
  fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), sharey=True)
  for y, (_, key, color) in zip(range(len(arms))[::-1], arms):
    rows = [r for s in STARTS for r in arm(key, s)]
    for ax, v in zip(axes, (sum(map(delivered, rows)),
                            sum((r['max_wanted'] or 0) > 0 for r in rows))):
      ax.barh(y, v, height=0.58, color=color)
      ax.text(v + ax.dataLim.x1 * 0.01 + 1, y, v, va='center', fontsize=8.5)
  axes[0].set_yticks(range(len(arms))[::-1], [a[0] for a in arms])
  axes[0].set_title('episodes that delivered (of 320)', loc='left', fontsize=9.5)
  axes[1].set_title('episodes with a wanted level (of 320)', loc='left', fontsize=9.5)
  axes[0].set_xlim(0, 350)
  axes[1].set_xlim(0, 102)
  for ax in axes:
    style(ax)
  fig.suptitle('The learned driver matches the scripted one only with the police rule on top',
               x=0.01, ha='left', fontsize=11)
  fig.legend(handles=[plt.Line2D([], [], marker='s', ls='', ms=7, color=c, label=n) for n, c in
                      (('scripted driver', OPT), ('learned driver', LEARNED))],
             loc='lower center', ncol=2, frameon=False, fontsize=8, labelcolor=INK2,
             bbox_to_anchor=(0.6, -0.06))
  fig.tight_layout()
  save(fig, 'learned_driver.png')


def job2():
  arms = [('slow arrival, no phone mix-ups', 'job2_walk2'), ('+ ramps entered at their ends', 'job2_ramp'),
          ('+ pull out when shoving', 'job2_shove2')]
  fig, ax = plt.subplots(figsize=(7.2, 2.3))
  for y, (_, key) in zip(range(len(arms))[::-1], arms):
    per = []
    for s in PAIR:
      rows = episodes(f'options/jobs_grid/{key}_{s}')
      assert len(rows) == 16
      per.append(sum(map(delivered, rows)))
    k = sum(per)
    ax.barh(y, 100 * k / 80, height=0.42, color=OPT)
    for v in set(per):
      c = per.count(v)
      for i in range(c):
        ax.plot(100 * v / 16, y + 0.13 * (i - (c - 1) / 2), 'o', ms=6.5, color=INK, mec='white',
                mew=1.2)
    ax.text(66, y, f'{k}/80', va='center', fontsize=9)
  ax.set_yticks(range(len(arms))[::-1], [a[0] for a in arms])
  ax.set_xlim(0, 75)
  ax.set_xlabel('job 2 delivered from the game opening (%); dots: the five seeds, 16 episodes each')
  ax.set_title('Job 2: two map and traffic fixes, and a wide spread between seeds', loc='left',
               fontsize=11)
  style(ax)
  save(fig, 'job2_seeds.png')


def geography():
  fig, ax = plt.subplots(figsize=(7.4, 7.6))
  # cells the Dreamer agents drove: our own log, not the game's map
  import numpy as np
  i, j = np.nonzero(np.load(os.path.join(ROOT, 'config', 'roadmap.npz'))['counts'])
  ax.scatter(32 * i + 16, 32 * j + 16, s=3, marker='s', color='#d3d3d3', lw=0,
             label='driven-cell map (where Dreamer drove)')
  for d, env, ep, color, name in (('options/jobs/booth0', 0, 0, '#00664f', 'job 1'),
                                  ('options/jobs_grid/job2_shove2_s5000', 1, 0, OPT, 'job 2')):
    t = trace(d, env, ep)
    ax.plot(*zip(*[r['pos'] for r in t]), color=color, lw=2,
            label=f'{name}: one delivered episode ({len(t):,} steps)')
  for x, y, name, dx, dy, ha in (
      (6816, 7643, 'start', -160, 120, 'right'), (7951, 8722, 'phones', 170, 260, 'left'),
      (10720, 6240, "job 1: Jimmy's car", 180, -60, 'left'),
      (7328, 6688, "job 1: Dulli's garage", -180, -80, 'right'),
      (3488, 2144, 'job 2: bike', -10, 420, 'center'), (7072, 544, "job 2: Diego's", 200, -60, 'left'),
      (10208, 8544, 'job 3: truck', 200, 60, 'left'), (11744, 2272, 'job 3: precinct', 180, 0, 'left'),
      (864, 14112, 'job 4: crane', 200, 0, 'left')):
    ax.plot(x, y, 'o', ms=8, color=INK, mec='white', mew=2, zorder=5)
    ax.text(x + dx, y + dy, name, ha=ha, va='center', fontsize=9, zorder=6,
            bbox=dict(fc='white', ec='none', alpha=0.75, pad=1))
  ax.set_xlim(0, 14000)
  ax.set_ylim(14800, 0)
  ax.set_aspect('equal')
  ax.set_xlabel('x (world units, west to east)')
  ax.set_ylabel('y (world units, north to south)')
  ax.legend(loc='lower right', frameon=False, fontsize=8.5)
  ax.set_title('Jobs 2-4 lead off the map the first planner knew', loc='left', fontsize=11)
  ax.spines[['top', 'right']].set_visible(False)
  save(fig, 'job_geography.png')


if __name__ == '__main__':
  for chart in (delivery, ppo_run1, dreamer_starts, enter_exit, architecture, city_map,
                learned_driver, job2, geography):
    chart()
