"""Run the scripted manager and write per-episode stats.jsonl in the
format of learning/dreamer-cdp/eval_gta1.py, so `eval_gta1.py analyze`
compares it with the random baseline and the Dreamer runs.

  .venv/bin/python learning/options/run_scripted.py \
      --start config/mission_states/job1_in_car.state --episodes 40 \
      --procs 8 --out runs/options/scripted/job1_in_car
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from options import read, rel_angle  # noqa: E402

ENTER_EXIT = 12
# Where the arrow first points after each park phone is answered.
FIRST_TARGETS = {1: (10720, 6240), 2: (3488, 2144), 3: (10208, 8544), 4: (864, 14112)}
# Where a park job pays: Dulli's garage, Diego's garage.
PAID_AT = {1: (7328, 6688), 2: (7072, 544)}


def paid_elsewhere(job, x, y):
  """Pay that arrived away from the job's garage is another job's: a
  borrowed taxi can offer one of its own. Job pay lands within 191 units."""
  at = PAID_AT.get(job)
  return at is not None and math.hypot(x - at[0], y - at[1]) > 400


def job_at(target):
  """The park job whose first target the arrow is on, or None."""
  return next((j for j, (x, y) in FIRST_TARGETS.items()
               if math.hypot(target[0] - x, target[1] - y) < 150), None)


def run_episode(env, mgr, length, trace=None):
  obs, info = env.reset()
  mgr.reset(info)
  name = env.boot_state_names[env._boot_index]
  score0 = int(info.get('score', 0))
  n = ee = car = learned = 0
  accepted_at = job = None
  end = 'timeout'
  job0 = not info.get('no_job', 1)
  min_goal = float('inf')
  wanted = 0
  msgs = []                # (step, channel, text) as each new message appears
  last_msg = {'message': '', 'centre_message': ''}
  while True:
    a = mgr.act(info)
    obs, _, dead, trunc, info = env.step(a)
    a = mgr.executed(env._last_action)   # sticky actions may repeat the last
    n += 1
    wanted = max(wanted, int(info.get('wanted', 0)))
    ee += a == ENTER_EXIT
    car += info.get('ctrl_mode', 2) == 0
    learned += bool(getattr(mgr.option, 'learned', False))
    if not job0 and accepted_at is None and not info.get('no_job', 1):
      accepted_at = n
    st = mgr.prev
    if accepted_at is not None and job is None:
      job = job_at(st['target'])
    g = mgr.goal_of(st)
    min_goal = min(min_goal, math.hypot(g[0] - st['x'], g[1] - st['y']))
    new = {}
    for ch in ('message', 'centre_message'):
      m = info.get(ch, '') or ''
      if m and m != last_msg[ch]:
        new[ch] = m
        msgs.append((n, ch, m))
      last_msg[ch] = m
    if trace is not None:
      opt = mgr.option
      trace.write(json.dumps(dict(
          t=n, a=a, pos=(round(st['x']), round(st['y'])), mode=st['mode'],
          opt=opt and opt.name,
          goal=opt and opt.goal and tuple(round(v) for v in opt.goal),
          h=round(st['heading']), rel=round(rel_angle(st, opt.goal), 2) if opt and opt.goal else None,
          score=st['score'], plan=len(mgr.plan), w=st['wanted'],
          tgt=tuple(round(v) for v in st['target']), stage=st['stage'],
          no_job=st['no_job'], **new)) + '\n')
    out = mgr.outcome(read_state(info), dead)
    if out:
      end = out
      break
    if trunc or n >= length:
      break
  legs = {}
  for nm, _, status, _ in mgr.log:
    legs[f'{nm}_{status}'] = legs.get(f'{nm}_{status}', 0) + 1
  extra = {}
  if hasattr(mgr, 'choices'):
    from manager import ITEMS
    picks = [ITEMS[i] for _, i, _, _ in mgr.choices]
    extra = dict(choices=len(picks), picks={k: picks.count(k) for k in ITEMS if k in picks})
  return dict(
      start=name, length=n, ret=0.0, shaping=0.0,
      game_score=int(info.get('score', 0)) - score0, job_at_start=job0,
      accepted_at=accepted_at, job=job,
      wrong_job=(job is not None and job != mgr.booth + 1
                 or end == 'paid' and not job0
                 and paid_elsewhere(mgr.booth + 1, mgr.prev['x'], mgr.prev['y'])),
      max_stage=int(info.get('mission_stage', 0)),
      min_goal_dist=round(min_goal, 1), enter_exit_frac=round(ee / max(n, 1), 4),
      in_vehicle_frac=round(car / max(n, 1), 4), learned_frac=round(learned / max(n, 1), 4),
      end=end, legs=legs,
      max_wanted=wanted, cars_taken=mgr.cars_taken, end_pos=(round(mgr.prev['x']), round(mgr.prev['y'])),
      end_mode=mgr.prev['mode'], messages=msgs, **extra)


def read_state(info):
  return read(info)


def _worker(job):
  (start, seed, episodes, out, length, trace, sticky, cars, police, worker,
   greedy, shield, booth, grid, menu, slow_bike, walk_fix) = job
  from gta1env.env import GTA1Config, GTA1Env
  from manager import ScriptedManager
  from options import WalkTo
  WalkTo.wide = walk_fix
  os.makedirs(out, exist_ok=True)
  env = GTA1Env(GTA1Config(
      frameskip=4, episode_steps=length, noop_max=30, sticky_prob=sticky, grayscale=True,
      obs_width=64, obs_height=64, frame_stack=1, cash_scale=0, score_scale=0,
      death_penalty=0, distance_scale=0, novelty_scale=0, respawn_distance=0,
      reward_clip=1e9), seed=seed)
  env.set_boot_states([start])
  policy = None
  if worker:
    from drive_policy import DrivePolicy
    policy = DrivePolicy(worker, seed=seed, greedy=greedy)
  roadmap = walkmap = None
  if grid:
    from roadmap import Roadmap
    roadmap = Roadmap.from_grid(grid)
    walkmap = Roadmap.from_grid(grid, walk=True)
  cls, kw = ScriptedManager, {}
  if menu:
    from menu import MenuManager, scripted, uniform
    cls, kw = MenuManager, dict(policy=scripted if menu == 'scripted' else uniform(seed))
  mgr = cls(roadmap=roadmap, walkmap=walkmap, ram=env.ram if cars else None,
                        take_cars='job' if cars == 3 else cars > 1, police=police, worker=policy,
                        shield=shield, booth=booth, slow_bike=slow_bike, **kw)
  tf = open(os.path.join(out, 'trace.jsonl'), 'a') if trace else None
  with open(os.path.join(out, 'stats.jsonl'), 'a') as fh:
    for _ in range(episodes):
      stats = run_episode(env, mgr, length, tf)
      fh.write(json.dumps(stats) + '\n')
      fh.flush()
      print(json.dumps(stats), flush=True)
  env.close()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--start', required=True)
  ap.add_argument('--episodes', type=int, default=40)
  ap.add_argument('--procs', type=int, default=4)
  ap.add_argument('--seed', type=int, default=1000)
  ap.add_argument('--length', type=int, default=4500)
  ap.add_argument('--trace', action='store_true')
  ap.add_argument('--sticky', type=float, default=0.1,
                  help='sticky-action probability: the emulator and the '
                  'manager are deterministic, so this is the diversity')
  ap.add_argument('--cars', type=int, default=1,
                  help='0: no car records; 1: read them (heading, which '
                  'car is the job\'s); 2: also take a standing car for '
                  'long legs on foot (worse from the opening: 16/40); 3: '
                  'the same, but only once a job is held (not on the walk '
                  'to the phones)')
  ap.add_argument('--police', action=argparse.BooleanOptionalAction,
                  default=True,
                  help='drive_to holds back behind a police car ahead '
                  'instead of running into it (needs --cars >= 1); '
                  '--no-police reproduces v2')
  ap.add_argument('--worker', default=None,
                  help='drive_to checkpoint from train_drive.py: drives the '
                  'road-waypoint legs (needs --cars >= 1); issue #8')
  ap.add_argument('--shield', action='store_true',
                  help='the v3 police rule overrides --worker behind a police car')
  ap.add_argument('--greedy', action='store_true',
                  help='argmax actions from --worker (default: sampled, seeded)')
  ap.add_argument('--booth', type=int, default=0, choices=range(4),
                  help='park phone to answer from the opening, west to east; '
                  '0 is job 1')
  ap.add_argument('--grid', nargs='?', default=None,
                  const='config/nyc_grid.npz',
                  help='plan on the city map grid from tools/map_grid.py '
                  'instead of config/roadmap.npz')
  ap.add_argument('--menu', choices=('scripted', 'random'), default=None,
                  help='pick from the manager menu (menu.py): the scripted '
                  'choices (same episodes as without --menu) or random ones')
  ap.add_argument('--slow-bike', action=argparse.BooleanOptionalAction,
                  default=True,
                  help='ride job 2\'s bike to Diego\'s at 12 units per step; '
                  '--no-slow-bike reproduces the runs before 2026-12-17')
  ap.add_argument('--walk-fix', action=argparse.BooleanOptionalAction, default=True,
                  help='a blocked walk squares off and goes further round, twice '
                  'to a side; --no-walk-fix gives the runs before 2026-12-18')
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  os.chdir(REPO)
  per = [args.episodes // args.procs + (i < args.episodes % args.procs)
         for i in range(args.procs)]
  jobs = [(args.start, args.seed + i, k, os.path.join(os.path.abspath(args.out), f'env{i}'),
           args.length, args.trace, args.sticky, args.cars, args.police,
           args.worker and os.path.abspath(args.worker), args.greedy, args.shield,
           args.booth, args.grid and os.path.abspath(args.grid), args.menu,
           args.slow_bike, args.walk_fix)
          for i, k in enumerate(per) if k]
  if len(jobs) == 1:
    _worker(jobs[0])
  else:
    with mp.get_context('spawn').Pool(len(jobs)) as pool:
      pool.map(_worker, jobs)


if __name__ == '__main__':
  main()
