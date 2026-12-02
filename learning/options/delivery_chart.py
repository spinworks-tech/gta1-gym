"""Delivery-rate chart, every arm under one protocol (sticky 0.1, first
10 episodes of each of 4 envs = 40 per start), Wilson 95% intervals.

  .venv/bin/python learning/options/delivery_chart.py \
      learning/options/fig3_delivery_rate_v2.png
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import delivered, load, wilson  # noqa: E402

RUNS = 'runs/options'
ARMS = [('random', 'baselines_sticky/random', '#9aa0a6'),
        ('Dreamer run 5', 'baselines_sticky/dreamer5', '#c98a3d'),
        ('scripted options v1', 'v1_sticky', '#7fa7d9'),
        ('scripted options v2', 'v2', '#1f5fa8')]
STARTS = [('job1_route_far', 'route far\n(846 units)'),
          ('job1_in_car', "in Jimmy's car"),
          ('job1_accepted', 'job 1 accepted'),
          ('boot', 'game opening')]


def main(out):
  fig, ax = plt.subplots(figsize=(14, 6.2))
  w = 0.21
  for j, (name, sub, color) in enumerate(ARMS):
    for i, (start, _) in enumerate(STARTS):
      rows = load(os.path.join(RUNS, sub, start), first=10)
      k, n = sum(map(delivered, rows)), len(rows)
      lo, hi = wilson(k, n)
      x = i + (j - 1.5) * w
      ax.bar(x, 100 * k / n, w * 0.92, color=color, label=name if i == 0 else None)
      ax.vlines(x, 100 * lo, 100 * hi, color='#222', lw=1.2)
      ax.text(x, 100 * hi + 2, f'{k}/{n}', ha='center', fontsize=10)
  ax.set_xticks(range(len(STARTS)), [s[1] for s in STARTS], fontsize=12)
  ax.set_ylabel('job 1 delivered (%)', fontsize=12)
  ax.set_ylim(0, 112)
  ax.spines[['top', 'right']].set_visible(False)
  ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=4, frameon=False,
            fontsize=11)
  ax.set_title('Delivery rate by start state (all arms: sticky actions, 40 episodes;'
               ' lines: Wilson 95%)', pad=34, fontsize=12)
  fig.tight_layout()
  fig.savefig(out, dpi=100)


if __name__ == '__main__':
  main(sys.argv[1])
