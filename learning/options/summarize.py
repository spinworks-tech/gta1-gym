"""Summarise scripted-manager runs: delivery rate with a Wilson 95%
interval, median steps to pay, and how the failures ended (where, in
which ctrl_mode, at what wanted level).

  .venv/bin/python learning/options/summarize.py runs/options/v2/*

--first N keeps the first N episodes of each stats.jsonl (one per env
process). Dreamer's eval_only runs to a step budget, so the episode count
varies and the last ones are cut short in favour of short episodes; the
first N per env are an unbiased sample.

Delivered = ended on pay (a one-step score jump of $15,000 or more)
with a job held. Without the job test, a random walk from the opening
counted once: a chain of doubling carnage bonuses (+1,000 ... +16,000
in 200 steps, on foot, no phone answered) trips the pay rule. Pay for a
job other than the one asked for (`--booth`) does not count either: a
random menu player answered job 1's phone in 28 of 80 job 2 episodes, and
borrowed taxis offer jobs of their own.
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
  return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def delivered(r):
  return (r['end'] == 'paid' and not r.get('wrong_job')
          and (r['job_at_start'] or r['accepted_at'] is not None))


def load(d, first=None):
  rows = []
  for path in sorted(glob.glob(os.path.join(d, '**', 'stats.jsonl'), recursive=True)):
    rows += [json.loads(l) for l in open(path) if l.strip()][:first]
  return rows


def main():
  argv = sys.argv[1:]
  first = None
  if '--first' in argv:
    i = argv.index('--first')
    first = int(argv.pop(i + 1))
  for d in [a for a in argv if not a.startswith('--')]:
    rows = load(d, first)
    if not rows:
      continue
    paid = [r for r in rows if delivered(r)]
    lo, hi = wilson(len(paid), len(rows))
    ends = collections.Counter(r['end'] for r in rows)
    med = statistics.median(r['length'] for r in paid) if paid else float('nan')
    distinct = len({json.dumps({k: v for k, v in r.items() if k != 'start'},
                               sort_keys=True) for r in rows})
    ee = statistics.median(r['enter_exit_frac'] for r in rows)
    print(f'{d}: delivered {len(paid)}/{len(rows)} (95% {lo:.0%}-{hi:.0%}), '
          f'median steps {med:.0f}, enter_exit {ee:.1%}, '
          f'{distinct} distinct episodes, ends {dict(ends)}')
    if '--brief' in argv:
      continue
    for r in sorted(rows, key=lambda r: (r['end'], r['length'])):
      if not delivered(r):
        print(f"   {r['end']:>8} t={r['length']:>4} score={r['game_score']:>5} "
              f"pos={r.get('end_pos')} mode={r.get('end_mode')} "
              f"wanted={r.get('max_wanted')} goal_d={r['min_goal_dist']} "
              f"acc={r['accepted_at']} legs={r.get('legs')}")


if __name__ == '__main__':
  main()
