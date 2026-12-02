"""Evaluate GTA1 Dreamer runs from the adapter's per-episode stats.jsonl.

  random   uniform-random baseline through the same adapter, one start state
           .venv/bin/python eval_gta1.py random --start config/boot.state \
               --episodes 40 --sticky 0.1 --out runs/.../eval/random_boot
  analyze  compare arms (each a dir searched for */stats.jsonl), grouped by
           start state: medians and quartiles, never means (score is heavy-
           tailed), and a two-sided Mann-Whitney U test against the first arm
           .venv/bin/python eval_gta1.py analyze random=DIR policy=DIR

Trained policies are evaluated with Dreamer's own eval_only script, which
writes the same stats.jsonl:
  .venv/bin/python dreamerv3/main.py --configs gta1 --script eval_only \
      --run.from_checkpoint RUN/ckpt --logdir OUT --env.gta1.starts START:1 \
      --run.steps 190000 --env.gta1.sticky 0.1
"""

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))


def _worker(job):
  import numpy as np
  from embodied.envs.gta1 import GTA1
  start, seed, episodes, out, length, end_on_pay, sticky = job
  env = GTA1('state', seed=seed, length=length, starts=[f'{start}:1'],
             logdir=os.path.join(out, f'env{seed}'), end_on_pay=end_on_pay,
             sticky=sticky)
  rng = np.random.default_rng(seed)
  n = env.act_space['action'].high
  for _ in range(episodes):
    obs = env.step({'action': 0, 'reset': True})
    while not obs['is_last']:
      obs = env.step({'action': int(rng.integers(n)), 'reset': False})
  env.close()


def random_baseline(args):
  os.chdir(REPO)                       # starts are repo-relative
  per = [args.episodes // args.procs + (i < args.episodes % args.procs)
         for i in range(args.procs)]
  jobs = [(args.start, args.seed + i, k, os.path.abspath(args.out),
           args.length, args.end_on_pay, args.sticky) for i, k in enumerate(per) if k]
  with mp.get_context('spawn').Pool(len(jobs)) as pool:
    pool.map(_worker, jobs)


def load(arm):
  """arm: a directory, or a glob of directories, holding */stats.jsonl."""
  rows = []
  for d in sorted(glob.glob(arm)):
    for path in sorted(glob.glob(os.path.join(d, '**', 'stats.jsonl'),
                                 recursive=True)):
      rows += [json.loads(l) for l in open(path) if l.strip()]
  return rows


def quart(xs):
  xs = sorted(xs)
  if not xs:
    return (float('nan'),) * 3
  import statistics
  q = lambda p: xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
  return q(0.25), statistics.median(xs), q(0.75)


def mannwhitney(a, b):
  """Two-sided U test, normal approximation with tie correction."""
  n1, n2 = len(a), len(b)
  if not n1 or not n2:
    return float('nan')
  pooled = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
  ranks, i, ties = [0.0] * len(pooled), 0, 0.0
  while i < len(pooled):
    j = i
    while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
      j += 1
    for k in range(i, j + 1):
      ranks[k] = (i + j) / 2 + 1
    t = j - i + 1
    ties += t ** 3 - t
    i = j + 1
  r1 = sum(r for r, (_, g) in zip(ranks, pooled) if g == 0)
  u = r1 - n1 * (n1 + 1) / 2
  n = n1 + n2
  var = n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1)))
  if var <= 0:
    return 1.0
  z = (u - n1 * n2 / 2) / math.sqrt(var)
  return math.erfc(abs(z) / math.sqrt(2))


def analyze(args):
  arms = dict(a.split('=', 1) for a in args.arms)
  data = {name: load(d) for name, d in arms.items()}
  starts = sorted({r['start'] for rows in data.values() for r in rows})
  base = next(iter(arms))
  for start in starts:
    print(f'\n== start {start}')
    print(f'{"arm":>10} {"n":>4} {"score q1/med/q3":>22} {"p vs " + base:>9}'
          f' {"phone":>6} {"ret med":>8} {"e/x":>6} {"car":>5}  ends')
    ref = [r['game_score'] for r in data[base] if r['start'] == start]
    for name, rows in data.items():
      rows = [r for r in rows if r['start'] == start]
      if not rows:
        continue
      score = [r['game_score'] for r in rows]
      q1, med, q3 = quart(score)
      p = mannwhitney(ref, score) if name != base else float('nan')
      phone = sum(r['accepted_at'] is not None for r in rows) / len(rows)
      ends = {}
      for r in rows:
        ends[r['end']] = ends.get(r['end'], 0) + 1
      print(f'{name:>10} {len(rows):>4} {q1:>6.0f}/{med:>6.0f}/{q3:>6.0f}  '
            f'{p:>9.3g} {phone:>6.0%} {quart([r["ret"] for r in rows])[1]:>8.2f}'
            f' {quart([r["enter_exit_frac"] for r in rows])[1]:>6.1%}'
            f' {quart([r["in_vehicle_frac"] for r in rows])[1]:>5.0%}  {ends}')


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  r = sub.add_parser('random')
  r.add_argument('--start', required=True)
  r.add_argument('--episodes', type=int, default=40)
  r.add_argument('--procs', type=int, default=4)
  r.add_argument('--seed', type=int, default=1000)
  r.add_argument('--length', type=int, default=4500)
  r.add_argument('--end-on-pay', type=int, default=15000,
                 help='match env.gta1.end_on_pay; 0 = off (runs 1-4)')
  r.add_argument('--sticky', type=float, default=0.0,
                 help='sticky-action probability; 0.1 matches learning/options')
  r.add_argument('--out', required=True)
  a = sub.add_parser('analyze')
  a.add_argument('arms', nargs='+',
                 help='name=dir-or-glob; the first is the reference')
  args = ap.parse_args()
  random_baseline(args) if args.cmd == 'random' else analyze(args)


if __name__ == '__main__':
  main()
