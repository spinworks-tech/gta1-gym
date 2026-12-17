"""Is there anything for a learned manager to gain? Branch job 2 episodes at
the scripted manager's choices (issue #9).

The scripted manager plays an episode through the menu. At some of its
choices the whole process is forked: each copy takes one allowed item, gets
fresh sticky-action randomness, and lets the scripted manager finish. So
every item is judged from the same game state, by deliveries.

  screen:   every allowed item at randomly drawn choices, a few copies each
  .venv/bin/python learning/options/try_choices.py --out runs/options/tries/screen
  confirm:  given items at given choices, many fresh copies each
  .venv/bin/python learning/options/try_choices.py --out runs/options/tries/confirm \\
      --points points.json --reps 24 --salt 1

points.json: [[seed, choice index, [items]], ...]. The scripted item is always
tried too. Picking the best of several items on a few copies favours lucky
ones, so only the confirm numbers say what an item is worth.

One copy per choice keeps the original randomness and must end exactly like
the original episode (`check` rows): that is the test that a fork is a
faithful copy of the game.
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from manager import ITEMS  # noqa: E402
from menu import MenuManager, scripted  # noqa: E402


class Brancher:
  """The scripted policy, which forks tries off at some choices."""

  def __init__(self, env, seed, rate, reps, salt, points=None):
    self.env, self.seed, self.reps, self.salt = env, seed, reps, salt
    self.rate, self.points = rate, points
    self.rng = random.Random(seed)
    self.n = 0                   # choices so far
    self.row = None              # what this process tries; None = the original

  def __call__(self, mgr, st, mask, mid):
    own = scripted(mgr, st, mask, mid)
    i, self.n = self.n, self.n + 1
    if self.row is not None:
      return own
    if self.points is None:
      draw = self.rng.random() < self.rate      # drawn at every choice
      if st['no_job'] or not draw:
        return own
      items = [k for k, ok in enumerate(mask) if ok]
    elif i in self.points:
      items = sorted({own, *(ITEMS.index(k) for k in self.points[i])})
      assert all(mask[k] for k in items), (self.seed, i, items, mask)
    else:
      return own
    at = dict(seed=self.seed, choice=i, t=mgr.t, own=ITEMS[own], mid=mid,
              allowed=[ITEMS[k] for k, ok in enumerate(mask) if ok],
              mode=st['mode'], stage=st['stage'], score=st['score'],
              pos=(round(st['x']), round(st['y'])),
              target=tuple(round(v) for v in st['target']))
    # The emulator maps the console's RAM as shared memory, so a copy writes
    # into ours (everything else is private after a fork). Copies run one at
    # a time, and the RAM is put back after each.
    ram = self.env.ram.copy()
    for item, rep in [(own, -1)] + [(k, r) for k in items for r in range(self.reps)]:
      pid = os.fork()
      if pid == 0:
        self.row = dict(at, item=ITEMS[item], rep=rep, check=rep < 0)
        if rep >= 0:
          # The same randomness for every item of a repeat.
          import numpy as np
          self.env.np_random = np.random.default_rng([self.salt, self.seed, i, rep])
        return item
      _, status = os.waitpid(pid, 0)
      self.env.ram[:] = ram
      if status:
        raise RuntimeError(f'a try died with status {status}: {at}')
    return own


def _worker(job):
  seed, out, args, points = job
  import cv2
  cv2.setNumThreads(0)           # no thread pool to lose in a fork
  from gta1env.env import GTA1Config, GTA1Env
  from roadmap import Roadmap
  from run_scripted import run_episode
  env = GTA1Env(GTA1Config(
      frameskip=4, episode_steps=args.length, noop_max=30, sticky_prob=args.sticky,
      grayscale=True, obs_width=64, obs_height=64, frame_stack=1, cash_scale=0,
      score_scale=0, death_penalty=0, distance_scale=0, novelty_scale=0,
      respawn_distance=0, reward_clip=1e9), seed=seed)
  env.set_boot_states([args.start])
  policy = Brancher(env, seed, args.rate, args.reps, args.salt, points)
  mgr = MenuManager(roadmap=Roadmap.from_grid(args.grid),
                    walkmap=Roadmap.from_grid(args.grid, walk=True), ram=env.ram,
                    take_cars='job', booth=args.booth, policy=policy,
                    slow_bike=args.slow_bike)
  code = 1
  try:
    stats = run_episode(env, mgr, args.length)
    row = dict(policy.row or dict(seed=seed, original=True), stats=stats)
    with open(os.path.join(out, f'{seed}.jsonl'), 'a') as fh:
      fh.write(json.dumps(row) + '\n')
    code = 0
  finally:
    if policy.row is not None:
      os._exit(code)             # a copy: never return into the pool
  env.close()
  print(seed, 'done:', policy.n, 'choices,', stats['end'], flush=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--start', default='config/boot.state')
  ap.add_argument('--booth', type=int, default=1)
  ap.add_argument('--grid', default='config/nyc_grid.npz')
  ap.add_argument('--length', type=int, default=9000)
  ap.add_argument('--sticky', type=float, default=0.1)
  ap.add_argument('--seed', type=int, default=20000)
  ap.add_argument('--episodes', type=int, default=48)
  ap.add_argument('--rate', type=float, default=0.06, help='share of choices to try')
  ap.add_argument('--reps', type=int, default=4, help='copies per item')
  ap.add_argument('--salt', type=int, default=0, help='change it for fresh randomness')
  ap.add_argument('--points', default=None, help='try these choices and items only')
  ap.add_argument('--slow-bike', action=argparse.BooleanOptionalAction, default=True,
                  help='--no-slow-bike: the manager the 2026-12-17 choices were tried on')
  ap.add_argument('--procs', type=int, default=15)
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  os.chdir(REPO)
  out = os.path.abspath(args.out)
  os.makedirs(out, exist_ok=True)
  if args.points:
    per = {}
    for seed, i, items in json.load(open(args.points)):
      per.setdefault(seed, {})[i] = items
    jobs = [(s, out, args, p) for s, p in per.items()]
  else:
    jobs = [(args.seed + k, out, args, None) for k in range(args.episodes)]
  jobs = [j for j in jobs if not os.path.exists(os.path.join(out, f'{j[0]}.jsonl'))]
  # One core per process and one episode per process: forks stay small.
  with mp.get_context('spawn').Pool(args.procs, maxtasksperchild=1) as pool:
    for _ in pool.imap_unordered(_worker, jobs):
      pass


if __name__ == '__main__':
  main()
