"""Summarise scripted-manager runs: delivery rate with a Wilson 95%
interval, median steps to pay, and how the failures ended (where, in
which ctrl_mode, at what wanted level).

  .venv/bin/python learning/options/summarize.py runs/options/v2/*
"""

import collections
import glob
import json
import math
import os
import statistics
import sys


def wilson(k, n, z=1.96):
  if not n:
    return (0.0, 0.0)
  p = k / n
  c = p + z * z / (2 * n)
  h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
  d = 1 + z * z / n
  return ((c - h) / d, (c + h) / d)


def load(d):
  rows = []
  for path in sorted(glob.glob(os.path.join(d, '**', 'stats.jsonl'), recursive=True)):
    rows += [json.loads(l) for l in open(path) if l.strip()]
  return rows


def main():
  for d in [a for a in sys.argv[1:] if not a.startswith('--')]:
    rows = load(d)
    if not rows:
      continue
    paid = [r for r in rows if r['end'] == 'paid']
    lo, hi = wilson(len(paid), len(rows))
    ends = collections.Counter(r['end'] for r in rows)
    med = statistics.median(r['length'] for r in paid) if paid else float('nan')
    distinct = len({(r['end'], r['length'], r['game_score']) for r in rows})
    ee = statistics.median(r['enter_exit_frac'] for r in rows)
    print(f'{d}: paid {len(paid)}/{len(rows)} (95% {lo:.0%}-{hi:.0%}), '
          f'median steps {med:.0f}, enter_exit {ee:.1%}, '
          f'{distinct} distinct episodes, ends {dict(ends)}')
    if '--brief' in sys.argv:
      continue
    for r in sorted(rows, key=lambda r: (r['end'], r['length'])):
      if r['end'] != 'paid':
        print(f"   {r['end']:>8} t={r['length']:>4} score={r['game_score']:>5} "
              f"pos={r.get('end_pos')} mode={r.get('end_mode')} "
              f"wanted={r.get('max_wanted')} goal_d={r['min_goal_dist']} "
              f"acc={r['accepted_at']} legs={r['legs']}")


if __name__ == '__main__':
  main()
