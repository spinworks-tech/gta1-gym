"""Job 2 outcomes, old walk against the walk fix (2026-12-18).

  .venv/bin/python learning/options/walk_chart.py \
      learning/options/fig4_job2_walk_fix.png
"""

import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import delivered  # noqa: E402

RUNS = 'runs/options'
ARMS = [  # label, run dirs
    ('development seeds 30000-44000\nold walk',
     ['slow_bike/final_s3*', 'slow_bike/fresh_slow_s4*']),
    ('development seeds 30000-44000\nwalk fix', ['walk/job2b_s*']),
    ('new seeds 50000-54000\nold walk', ['walk/new_base_s*']),
    ('new seeds 50000-54000\nwalk fix', ['walk/new_walk_s*']),
]
OUTCOMES = [('delivered', '#257de0'), ('timeout', '#f47230'),
            ('died', '#00b894'), ('arrested', '#f2a600'), ('other', '#ee7fac')]


def outcome(r):
  if delivered(r):
    return 'delivered'
  return r['end'] if r['end'] in ('timeout', 'died', 'arrested') else 'other'


def main(out):
  fig, ax = plt.subplots(figsize=(11, 4.6))
  for i, (label, pats) in enumerate(ARMS):
    rows = [json.loads(l) for p in pats
            for f in sorted(glob.glob(os.path.join(RUNS, p, 'env*', 'stats.jsonl')))
            for l in open(f) if l.strip()]
    n, left = len(rows), 0.0
    y = len(ARMS) - 1 - i + (0.4 if i < 2 else 0)
    for name, color in OUTCOMES:
      k = sum(outcome(r) == name for r in rows)
      w = 100 * k / n
      ax.barh(y, w, 0.62, left=left, color=color, edgecolor='white', lw=2,
              label=name if i == 0 else None)
      if w >= 6:
        txt = f'{k}/{n}' if name == 'delivered' else str(k)
        ax.text(left + w / 2, y, txt, ha='center', va='center', fontsize=10,
                color='#191919', fontweight='bold' if name == 'delivered' else None)
      left += w
    ax.text(-1, y, label, ha='right', va='center', fontsize=10, color='#191919')
  ax.set_xlim(0, 100)
  ax.set_yticks([])
  ax.set_xlabel('% of episodes (job 2 from the game opening, 9,000 steps)', color='#666')
  for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
  ax.spines['bottom'].set_color('#999')
  ax.tick_params(colors='#666')
  ax.set_title('Walking round stopped cars: job 2 outcomes, scripted manager',
               loc='left', fontsize=13, color='#191919')
  ax.legend(ncol=5, loc='lower left', bbox_to_anchor=(0, -0.32), frameon=False)
  fig.tight_layout()
  fig.savefig(out, dpi=150, bbox_inches='tight')


if __name__ == '__main__':
  main(sys.argv[1])
