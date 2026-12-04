"""Compare drive_to workers on the training env's routes (issue #8):
the scripted DriveTo (v3, police rule on) against a learned checkpoint,
on the same env seeds. Per-episode rows to <out>/<arm>.jsonl and a summary.

  .venv/bin/python learning/options/eval_drive.py \
      --worker runs/options/drive_ppo/run1/final.pt --episodes 40 \
      --out runs/options/drive_ppo/eval/routes
"""

import argparse
import json
import multiprocessing as mp
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _worker(job):
  arm, worker, seed, episodes, max_steps = job
  from drive_env import DriveEnv
  from drive_policy import DrivePolicy
  from options import DriveTo
  env = DriveEnv(seed=seed, max_steps=max_steps)
  pol = DrivePolicy(worker, seed=seed) if arm == 'learned' else None
  rows = []
  for _ in range(episodes):
    obs, _ = env.reset()
    while True:
      if pol is None:
        env.opt.police = True               # v3
        a = DriveTo._act(env.opt, env.prev)
      else:
        a = pol(obs)
      obs, _, term, trunc, info = env.step(a)
      if term or trunc:
        rows.append(info['episode_stats'])
        break
  env.close()
  return rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--worker', required=True)
  ap.add_argument('--episodes', type=int, default=40)
  ap.add_argument('--procs', type=int, default=8)
  ap.add_argument('--seed', type=int, default=5000)
  ap.add_argument('--max-steps', type=int, default=2000)
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  os.makedirs(args.out, exist_ok=True)
  per = [args.episodes // args.procs + (i < args.episodes % args.procs)
         for i in range(args.procs)]
  for arm in ('scripted', 'learned'):
    jobs = [(arm, os.path.abspath(args.worker), args.seed + i, k, args.max_steps)
            for i, k in enumerate(per) if k]
    with mp.get_context('spawn').Pool(len(jobs)) as pool:
      rows = [r for part in pool.map(_worker, jobs) for r in part]
    with open(os.path.join(args.out, f'{arm}.jsonl'), 'w') as fh:
      for r in rows:
        fh.write(json.dumps(r) + '\n')
    L = sum(r['length'] for r in rows)
    acts = [sum(r['acts'][i] for r in rows) for i in range(10)]
    ends = {}
    for r in rows:
      ends[r['end']] = ends.get(r['end'], 0) + 1
    print(f"{arm}: {len(rows)} episodes, dests/1k {1000 * sum(r['dests'] for r in rows) / L:.2f}, "
          f"legs/1k {1000 * sum(r['legs_ok'] for r in rows) / L:.1f}, "
          f"units/step {sum(r['driven'] for r in rows) / L:.2f}, "
          f"median length {statistics.median(r['length'] for r in rows)}, "
          f"wanted/1k {1000 * sum(r['wanted_gained'] for r in rows) / L:.2f}, "
          f"shaping/ceiling {sum(r['shaping'] for r in rows) / sum(r['ceiling'] for r in rows):.3f}, "
          f"ends {ends}, acts {[round(a / sum(acts), 3) for a in acts]}", flush=True)


if __name__ == '__main__':
  main()
