"""Save start states from a traced episode by replaying it exactly.

The emulator is deterministic: replaying a trace's actions from the same
start state and seed reproduces the episode, checked step by step. At each
requested step the emulator state is serialised, so a point a policy reached
on its own becomes a start state (a reverse curriculum without RAM writes).

  .venv/bin/python trace_states.py \
      --trace RUN/trace/job1_in_car/env0/trace.jsonl \
      --start config/mission_states/job1_in_car.state --seed 3453109176 \
      --at 3601:config/mission_states/job1_route_1800.state \
      --at 4001:config/mission_states/job1_route_1200.state

Savestates embed copyrighted game RAM: keep them under config/ (gitignored).
"""

import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--trace', required=True)
  ap.add_argument('--start', required=True)
  ap.add_argument('--seed', type=int, required=True)
  ap.add_argument('--at', action='append', required=True,
                  help='STEP:PATH, saved after step STEP')
  args = ap.parse_args()

  from embodied.envs.gta1 import GTA1
  wanted = {int(s): p for s, p in (a.split(':', 1) for a in args.at)}
  rows = [json.loads(l) for l in open(args.trace)]
  ep = [rows[0]]
  for r in rows[1:]:
    if r['t'] == 1:
      break
    ep.append(r)

  env = GTA1('state', seed=args.seed, length=4500, starts=[f'{args.start}:1'])
  env.step({'action': 0, 'reset': True})
  for r in ep[:max(wanted)]:
    env.step({'action': r['a'], 'reset': False})
    pos = env._prev['pos']
    if math.dist(pos, r['pos']) > 0.5:
      raise SystemExit(f'replay diverged at t={r["t"]}: {pos} vs {r["pos"]}')
    if r['t'] in wanted:
      env._env.save_state(wanted[r['t']])
      print(f't={r["t"]} pos={[round(v) for v in pos]} mode={r["mode"]} '
            f'goal={[round(v) for v in r["goal"]]} -> {wanted[r["t"]]}')
  env.close()


if __name__ == '__main__':
  main()
