# Options with RAM-given termination: scripted manager (v1)

Written for: whoever picks up the options work next (GitHub discussion #3).

First end-to-end deliveries of job 1 from the game opening, with no
training. Options (`walk_to`, `enter_car`, `drive_to`, `exit_car`,
`wait`) terminate on RAM state, `enter_exit` does not exist inside
`drive_to`, and a scripted manager follows the arrow with road waypoints
planned over positions other policies drove. Workers are scripted
tank-style controllers on the same RAM features a learned worker would
see; they are the part meant to be replaced.

## Result (2026-12-01, 20 episodes per start, `runs/options/scripted_v1/`)

Delivered = drove Jimmy's car into Dulli's garage for the +$20,000 (the
episode ends there, as in Dreamer run 5). Random and run 5 numbers are
from `learning/dreamer-cdp/README.md`.

| start | random | Dreamer run 5 | scripted options | median steps to pay |
|---|---|---|---|---|
| route far (846 units) | 0/40 | 15/70 | **20/20** | 118 |
| in Jimmy's car (~3,400 by road) | 0/40 | 0/40 | **17/20** | 949 |
| job 1 accepted | 0/40 | 0/44 | **11/20** | 2,576 |
| game opening | 0/40 | 0/45 | **6/20** | 3,787 |
| `enter_exit` share of actions | 7% | 6% | **0.0-0.4%** | |

Scores by start (q1 / median / q3): opening 100 / 5,110 / 25,020;
accepted 5,130 / 25,015 / 25,030; in car 20,110 / 20,225 / 20,510; far
20,010 flat. All p < 0.003 against random (Mann-Whitney).

This clears the acceptance bar from the discussion (at least 50% from
Jimmy's car, any delivery from the opening). The per-episode numbers are
less independent than they look: the emulator and the manager are both
deterministic, diversity comes only from `noop_max`, and several episodes
are byte-identical repeats (e.g. four identical deaths at step 683 from
the opening). Treat 20 episodes here as fewer.

Where the failures are:

- **Opening: time.** Walking is ~2 units per step, so the phone takes
  600-850 steps and the walk to Jimmy's car ~1,300 more; a delivery needs
  ~3,800 of the 4,500 steps. 9 of 20 opening episodes time out with the
  car reached (score 5,000+), most of them mid-drive. Deaths on foot (5)
  are the walk to the phone along a road.
- **Accepted: arrests and deaths after entering the car** (5 + 4 of 20).
  The drive clips pedestrians and cars; a wanted level plus a stop (stuck
  recovery, a queue) gets the car pulled over.
- **In car: the route**, 3 of 20 stall on the way (the drive crosses
  ~56 waypoints and 2-3 narrow turns).

## How it works

```
learning/options/
  options.py       Option base (budget, stuck detection, gear release),
                   WalkTo, EnterCar, DriveTo, ExitCar, Wait
  roadmap.py       in-vehicle positions from Dreamer replay buffers ->
                   32-unit occupancy grid -> A* waypoints (config/roadmap.npz)
  manager.py       ScriptedManager: picks the option from RAM each step
  run_scripted.py  evaluation harness; writes eval_gta1.py-compatible stats
  snapshot.py      screenshots at chosen steps (what a trace cannot show)
```

**Termination from RAM.** `walk_to`: within radius; fails if `ctrl_mode`
leaves on-foot or on a step budget. `enter_car`: `ctrl_mode` 2 -> 0.
`drive_to`: within radius while `ctrl_mode` is 0; fails when it becomes 2
or on budget; a *waypoint* (not a final goal) within two radii and more
than 1.4 rad off the nose counts as passed. The manager ends the episode
on job pay (score jump >= 15,000), death, an arrest (position jump >=
1,500) or `MISSION FAILED!`, and preempts any option when the arrow target
moves more than 128 units (a job phase change).

**Action masks.** `drive_to`: `{coast, fwd, back, left, right, fwd+turn,
back+turn, brake}`; `walk_to`: `{coast, fwd, back, left, right,
fwd+turn}`; `enter_exit` only in `enter_car` and `exit_car`.

**Manager.** On foot: `walk_to` the arrow target (nearest booth zone
while the target sits on the phone row) along road waypoints; within 48
units of a target with a job accepted: `enter_car`. In a vehicle: plan
waypoints to the target (or to a per-target approach list, see garage),
`drive_to` each with lookahead 140 and radius 80; the last leg slows
down and is patient. If the final goal is reached in a vehicle and the
arrow stays: `wait` 60 steps, then `exit_car` once, then nose in
patiently. Every `drive_to` or `walk_to` failure replans from the
current position.

**Road map.** `config/roadmap.npz` is gitignored (`*.npz`); rebuild it
with `roadmap.py build runs/dreamer_cdp/gta1_state_run*/replay`.
Index 4-5 of the Dreamer state vector is `ctrl_x/y` and
index 8 the in-vehicle flag, so the replay buffers of runs 3-5 (2,916
chunks) give 4,913 visited 32-unit cells, closed morphologically to
5,629. A* costs: 1 for cells driven 8+ times, 2 for 2-7, 4 for 1, 200
for cells the closing added. The last number matters: the rows y 7424-7456
between the roads at y 7360 and y 7520 are closing-filled, and they are a
wall. With cost 25 the planner still cut through them and every drive
from Jimmy's car stalled at ~850 units, exactly where Dreamer run 3's
best episode stalled (862). At 200 it goes round via x ~8000 and delivers.

## Game facts found on the way (now in CLAUDE.md)

- **A forward press straight after a reverse press is ignored for as
  long as it is held.** Reverse 15 steps, then hold forward for 30:
  speed stays 0. One step with neither held (or brake) re-arms it. Every
  stuck recovery that backed out and then drove forward left the car
  dead until this was found; `Option.step` now inserts a coast step on a
  gear change.
- **Jimmy's car is boxed in**: another car is parked against its tail.
  Reversing shoves it along. A forward-first three-point turn works.
- **The arrow leaves Jimmy's car ~25 steps after you get in.** Until
  then it points at the car itself; deciding "wrong vehicle" earlier
  than that makes the manager get out again.
- **The garage door takes ~80 steps to open** while the car waits at
  (7393, ~6720). Cars arriving at y 6665 or y 6760 wedge on the frame;
  the approach used is (7620, 6712) -> (7470, 6700) -> (7328, 6692).
- Walking into a stopped car (it honks and waits) pins the player; back
  away first. Straight lines on foot hit buildings and fences, so
  walking uses the road map too.
- Measured: car turn 10-25 heading units per step at speed, ~5-10 in
  reverse; on foot 48-96 per step; walking ~2 units per step; the
  brake button stops no faster than coasting.

## Next

1. **Learned workers** behind the same masks and terminations: train
   `drive_to` on random road-map goals 300-800 units away (short legs,
   where progress-only shaping is known to work), `walk_to` likewise,
   and plug them in through the `Option.act` interface. The scripted
   manager stays, which isolates the worker comparison.
2. **Speed on foot.** The opening is time-bound. Options: take a
   passing car to Jimmy's (the manager already handles "wrong vehicle"),
   or lengthen the episode for this start.
3. **Learned manager** on mission reward only, choosing waypoints or
   option+waypoint every K steps; the scripted one is the baseline and
   the demonstration source.
4. Run 2-3 seeds (noop ranges) per comparison; the single-seed warning
   from runs 3-5 applies to any learned replacement.
