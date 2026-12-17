# 5. Scripted options: the job delivered

*2026-12-01 → 12-08 · issue [#6](https://github.com/spinworks-tech/gta1-gym/issues/6),
PR [#15](https://github.com/spinworks-tech/gta1-gym/pull/15) ·
[← Dreamer](04-dreamer.md) · [a learned driver →](06-learned-driver.md)*

**Question (Q2).** What does the division into options achieve by itself,
before anything is learned?

Both levels are written by hand in this chapter. The result is a reference
point for learned parts, not a learning result. Design decisions are explained
in [docs/oak-design.md](../oak-design.md), and full tables are in
[learning/options](../../learning/options/README.md).

## Five options

| option | buttons it may press | succeeds when | gives up when |
|---|---|---|---|
| `walk_to` | movement | within reach of the point | no longer on foot, or out of time |
| `enter_car` | movement, get in | in a vehicle | out of time |
| `drive_to` | movement | within reach of the point | out of the car, or out of time |
| `exit_car` | forward, back, get out | on foot | out of time |
| `wait` | forward, back | the time is up | — |

Each test is a value read from memory. The get-in/get-out button exists only
in the two options that need it. Earlier agents were discouraged from pressing
it; this one cannot.

## The manager

The manager follows the yellow arrow. On foot it walks to the target; beside
the target car it gets in; in the car it drives. It plans a route to the
target and hands it out in short legs. If the arrow jumps, the job has moved
on, so it stops the current option and chooses again.

It is judged only on the game's own outcome: paid, dead, arrested, or out of
time. There is no distance reward at this level to exploit.

**The first map came from the failed agents.** Every place a Dreamer agent had
driven is, by definition, drivable. Their recorded positions on a 32-unit grid
gave a road map of 5,094 cells, without using any map data from the game.

## Result: version 1 to version 3

40 episodes per start, sticky actions, one seed:

| start | random | Dreamer run 5 | v1 | v2 | v3 |
|---|---|---|---|---|---|
| in the car, 846 units away | 1 | 13 | 39 | 40 | **40** |
| in Jimmy's car, parked | 0 | 0 | 31 | 35 | **40** |
| job accepted | 0 | 0 | 34 | 35 | **38** |
| game opening | 0 | 0 | 22 | 31 | **37** |
| **all, of 160** | 1 | 13 | 126 | 141 | **155** |

The target set in advance was met by version 1: 31 of 40 from Jimmy's car and
22 of 40 from the opening. Dreamer had delivered from neither.

**v1 → v2** (p = 0.035) fixed failures found by replaying episodes. The main
ones: the map now records which moves were driven, not just which places, so it
no longer plans through fences; and the car lines up with the garage door,
which stays shut if the car is at an angle.

**v2 → v3** (p = 0.005) is one rule.

### The police rule (#6)

In v2, 12 of the 19 failures were arrests. The obvious suspect was pedestrians.
Once police cars could be recognised in memory, the recordings said otherwise:
**all 9 wanted levels logged on the drive from Jimmy's car began with hitting
the same slow patrol car from behind.** It drives the same route as the job.

The rule: when a police car is close ahead and going the same way, slow down
and follow it. Episodes with a wanted level fell from 44 to 10, and arrests
from 12 to 2. Following costs about 60 steps per delivery.

On a second seed v3 delivered 142 of 160, so its total is 297 of 320. The
opening fell from 37 to 29 of 40, a reminder that the first seed was also the
one used during development.

## Planning on the city map (#15)

The driven map covers only the area Dreamer explored, and other jobs lead
elsewhere (chapter 7). The PC version of the game ships its city as a file. With a
converter ([tools/map_grid.py](../../tools/map_grid.py); the file itself is
not in the repository), the manager can plan over the whole city: roads for
driving, pavement for walking, never the railway.

| 80 episodes per start | driven map | city map |
|---|---|---|
| in the car, 846 units away | 79 | 79 |
| in Jimmy's car, parked | 78 | 78 |
| job accepted | 77 | 76 |
| game opening | 61 | **71** |
| **all, of 320** | 295 | **304** |

*The left column is v3 again, re-run with the code of that day, hence 295 and
not 297.*

![Steps to deliver and episodes with a wanted level, on both maps](../images/report/city_map.png)

*Figure: the two maps compared on the same starts and seeds.*

- **Deliveries:** 304 against 295 is within chance (p = 0.20). The opening
  accounts for the difference (p = 0.06).
- **Time:** the median delivery is 20% to 47% shorter, depending on the start.
- **Police:** episodes with a wanted level fall from 14 to 2 (p = 0.004), and
  arrests from 3 to 0. This came out of re-analysing the recordings for this
  report. The cause has not been traced; the new routes may simply meet the
  patrol car less often.

What remains is 9 episodes out of time and 7 deaths in 320.

## Tried and dropped

- **Taking a parked car instead of walking** to the job: 16 of 40 from the
  opening, against 31 of 40 on foot. The borrowed car often stalls on the next
  leg, and the manager cannot tell whether a car it remembers is still there
  ([#7](https://github.com/spinworks-tech/gta1-gym/issues/7)).
- **Steering around ordinary traffic** made no measurable difference on job 1.

## What this settled

The structure carries the job. With the button removed from the drive and
detours given to a planner, simple hand-written steering is enough. The next
question is whether a learned part can take over:
[chapter 6](06-learned-driver.md).
