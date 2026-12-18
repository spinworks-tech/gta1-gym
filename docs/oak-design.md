This page records why the options agent in [`learning/options/`](https://github.com/spinworks-tech/gta1-gym/tree/main/learning/options) is built the way it is: the decisions, what each one was a response to, and what was tried and dropped. Results and how to run it are in the [README there](https://github.com/spinworks-tech/gta1-gym/blob/main/learning/options/README.md). The plan it follows is [discussion #3](https://github.com/spinworks-tech/gta1-gym/discussions/3); progress is in [#4](https://github.com/spinworks-tech/gta1-gym/discussions/4).

Status, 2026-12-17: the manager is scripted. Planning on the game's own city map, it delivers job 1 in 304 of 320 episodes (four starts, two seeds) and job 2 from the game opening in 92 of 160 new ones, riding its bike slowly and walking round stopped cars (39 of 80 before that, [#15](https://github.com/spinworks-tech/gta1-gym/pull/15), [#16](https://github.com/spinworks-tech/gta1-gym/pull/16)). The learned part is a PPO `drive_to` worker ([#14](https://github.com/spinworks-tech/gta1-gym/pull/14), [#17](https://github.com/spinworks-tech/gta1-gym/pull/17)): with the police rule as a shield it ties the scripted worker on job 1, 299/320 against 297/320 (p = 0.88, both on the older road map). The learned manager ([#9](https://github.com/spinworks-tech/gta1-gym/issues/9)) has its menu of choices, and nothing trained yet. "OaK" here means the options part of Sutton's Options and Knowledge architecture: sub-policies with their own goals and termination conditions, and a higher level that chooses among them.

## The problem it answers

Job 1 in GTA 1 is: walk to a phone, walk 3,800 units to a car, get in, drive to a garage 3,400 units away (about 8,700 by road), park in it. Five Dreamer runs with one flat policy over 14 buttons never delivered from the car's starting spot. Two things kept going wrong:

- **Every movement reward was hacked.** Three for three. The worst attractor is the `enter_exit` button: toggling in and out of a car teleports the sprite, and any distance-based bonus pays for it.
- **The task is long and the reward is sparse.** 4,500 steps per episode, two payments (+5,000 and +20,000), nothing in between that cannot be farmed.

## Architecture

```mermaid
flowchart TD
  RAM["PS1 RAM, read every step<br/>position, in-vehicle flag, arrow target,<br/>score, wanted, car records<br/>(incl. police cars)"]
  MAP["Map<br/>the game's city map, or driven cells + moves;<br/>A* waypoints"]
  MGR["Manager<br/>picks the option and its goal,<br/>preempts when the arrow moves"]
  OPT["Option<br/>goal, termination from RAM, step budget,<br/>action mask"]
  WRK["Worker policy inside the option<br/>scripted, or PPO for drive_to"]
  ENV["Emulator: 14 primitive actions"]
  RAM --> MGR
  MAP --> MGR
  MGR -- "option + goal" --> OPT
  RAM --> OPT
  OPT -- "masked action set" --> WRK
  WRK -- "one action" --> ENV
  ENV --> RAM
  OPT -- "success / fail / preempted" --> MGR
```

```mermaid
stateDiagram-v2
  [*] --> walk_to: on foot
  [*] --> drive_to: in a vehicle
  walk_to --> walk_to: waypoint reached, or stuck (replan)
  walk_to --> enter_car: job accepted and within 48 of the target car
  enter_car --> wait: in the car (arrow still on this car)
  enter_car --> walk_to: budget spent
  wait --> drive_to: arrow moved on (preempted)
  wait --> exit_car: arrow did not move, wrong vehicle
  exit_car --> walk_to: on foot again
  drive_to --> drive_to: waypoint reached, or stuck (replan)
  drive_to --> walk_to: pulled out of the car
  drive_to --> wait: final goal reached, no pay yet
  drive_to --> [*]: paid
```

## Design decisions

### 1. Termination comes from RAM, not from a learned predictor

The hard part of options is usually knowing when one has finished. Here the game says so: `ctrl_mode` is 0 in a vehicle and 2 on foot, `ctrl_x/y` is the position, and the yellow arrow's target is a pair of integers. So "entered the car", "reached the waypoint" and "the job moved to its next phase" are exact tests, with no classifier to train and no threshold to tune.

Consequence: the option set is fixed by what RAM can test. Option discovery, the "O" that OaK treats as learned, is not attempted.

### 2. Masks remove attractors instead of penalising them

Inside `drive_to` and `walk_to` the `enter_exit` action does not exist. A penalty or an annealed bonus was tried in earlier runs and the behaviour persisted as a local optimum. A mask cannot be farmed. `enter_exit` went from 6% of actions (Dreamer run 5) to under 0.5%.

Rule of thumb that came out of this: if an action is only ever correct in one phase of the task, give it its own option and delete it everywhere else.

### 3. The manager is judged on game reward only

The manager ends an episode on job pay, death, arrest, `MISSION FAILED!` or the step limit. It has no shaping term, so it has nothing to farm. Job pay is a one-step score jump of 15,000 or more *while a job is held*: without that condition, pedestrians electrocuted on the railway paid a doubling chain up to +16,000 in one step and counted as a delivery ([#12](https://github.com/spinworks-tech/gta1-gym/issues/12)). Any dense signal lives inside a worker, where the goal is 100 units away and the geometric ceiling on shaping is small and checkable.

### 4. The game's own arrow is the goal source

The manager does not know the mission script. It follows the arrow target and treats a jump of more than 128 units as a new phase, preempting whatever option is running. This kept job-specific knowledge down to two things: which booth is job 1, and how to line up on one garage door.

Known traps with the arrow, each of which cost a bug:

- In the job's car, for about 25 steps after getting in, the arrow points at the car itself.
- For a few steps after a job is accepted, it still points at the phone.
- It follows the job's car if something pushes that car.

### 5. The scripted workers see what a learned worker would see

Heading, bearing to the goal, distance, speed, and (since v3) the positions and headings of police cars. No lookahead into game internals beyond that. The point of the scripted version is to be a baseline and a source of demonstrations, so it should not solve the problem with information its replacement will not have: a learned `drive_to` gets the police cars as input too. That turned out to be not quite enough: the PPO worker sees police cars' positions but not their speed, and rear-ends the slow patrol car (279/320 alone, 288/320 with the police rule as a shield). Adding car velocities ([#17](https://github.com/spinworks-tech/gta1-gym/pull/17)) did not cure it: 292/320 alone, 299/320 with the shield, and 84 of 90 traced wanted levels still began with hitting the patrol car. Training on the job's route more often, and a per-step penalty for closing on a police car, both led to more wanted levels. The likely reason is exposure: training rarely puts the worker behind a patrol car. So the police rule stays as a hand-written safety layer.

### 6. The road map began as experience; the city map replaced it

The first map needed no level data. Every in-vehicle position in the Dreamer replay buffers is on a drivable surface, so a histogram of them on a 32-unit grid is a map. Three refinements, each from a specific stall:

- **Record moves, not just cells.** Two driven cells can have a fence between them. A cell-to-neighbour move that no car ever made costs 25 times more.
- **Trust well-driven cells more.** Cost 1 for 8+ visits, 8 for 2-7, 16 for one.
- **Stay off the edge.** Cells next to undriven ones cost more: they are pavements and gaps a car only just fits through.

The planner is A\*. The manager skips a waypoint only when the straight line to the next one stays on driven cells.

That map covers only job 1's part of the city, and no target of jobs 2-4 is on it. `run_scripted.py --grid` plans on the PC version's city map instead (`tools/map_grid.py`; you supply the file, it is not in the repo). On job 1 it delivers 304/320 against 295/320 (p = 0.20) in 20-47% fewer steps, and it made job 2 possible ([#15](https://github.com/spinworks-tech/gta1-gym/pull/15)). The driven map is still the default, and what the learned worker was trained and tested on.

### 7. Evaluation has to manufacture its own variance

The emulator is deterministic and so is the manager. With only a random number of no-op steps at reset there are 31 possible episodes per start, and 20 episodes contained many exact repeats. The first reported results (6/20 from the opening) were wrong by a factor of two for that reason. Evaluation now uses sticky actions (each action repeats the previous one with probability 0.1) and 40 episodes per start, and reports Wilson intervals.

Sticky actions also forced one design change: an option is told which action really ran, because the game ignores a forward press that directly follows a reverse press, and the release in between must be judged on what the game saw.

### 8. Arrests: follow the patrol car, do not pass it

In v2, arrests were 12 of the 19 failures and a wanted level started in about 45% of drives. Issue [#6](https://github.com/spinworks-tech/gta1-gym/issues/6) located the pedestrian array (50 records of 0xA8 bytes; officers have id ≥ 0xE0) and the police cars (car slots 22-32, sprite 0x49). The traces then showed that pedestrians were not the problem: **all 9 logged wanted levels from Jimmy's car began with rear-ending one slow patrol car** that drives the job 1 route, 50-80 units ahead and going the same way.

So the rule is narrow. `drive_to` coasts when a police car is ahead in a ±60-unit lane, going our way and closer than 100 + 10 × speed, and brakes inside 100 + 4 × speed. It does nothing once wanted (stopping is how you get arrested), for oncoming police cars, from a standstill (a parked police car cannot block a leg), or for more than 120 steps per leg.

| start | v2 | v3 (police rule) |
|---|---|---|
| route far | 40/40 | 40/40 |
| in Jimmy's car | 35/40 | 40/40 |
| job 1 accepted | 35/40 | 38/40 |
| game opening | 31/40 | 37/40 |
| all four, seed 1000 | 141/160 | **155/160** (p = 0.005) |

Arrests went 12 → 2 and wanted levels started 44 → 10 (p = 4e-7). A second seed from Jimmy's car agrees: 33/40 → 38/40. The cost is about 60 extra steps per delivery from trailing the patrol car. It is on by default; `run_scripted.py --no-police` gives v2.

The pedestrian reader (`read_peds`) is in the code but no worker uses it yet.

## Tried and dropped

| idea | result | why it is off |
|---|---|---|
| Take a standing car instead of walking, job 1 | 16/40 from the opening, against 31/40 walking | The borrowed car stalls on the next leg; car slots keep stale positions and no liveness byte is known. Job 2 does borrow one (`--cars 3`), only once a job is held: its bike is too far to walk to |
| Drop the police shield from the learned `drive_to` | 292/320 without, 299/320 with; wanted in 53 episodes against 20 | Seeing car speeds is not enough; see decision 5 |
| Steer round and lift off for a car ahead | 35-37/40 with, 37/40 without | No measurable effect; when wanted, slowing is what gets you arrested |
| Shaping toward the arrow target (Dreamer run 1) | farmed: 302 against a ceiling of 145 | The target is a function of the player's own state |
| Annealing a hackable bonus to zero | behaviour persisted | Nothing penalises it afterwards |

## Open questions

- **What is left after the police rule?** 5 failures in 160: 2 arrests at wanted 1 near the garage, 3 timeouts from the opening where the walk to the car ran late. Walking speed (about 2 units per step) is now the bigger limit from the opening.
- **What should a learned manager choose?** Proposed in [#9](https://github.com/spinworks-tech/gta1-gym/issues/9): one option from a masked menu, with waypoints left to the planner. Job 1 has little room left, so job 2 is the test. The menu is built: random choices from it deliver job 2 in 9 of 80 episodes, the scripted ones in 39. Trying every choice from the same game state found moments, at the bike's pick-up, where another choice turns 2-4 deliveries of 24 into 20-23. No fixed rule captures them.
- **Why does job 2 fail half the time?** In the latest 80 episodes, 19 never get the bike and 22 get it but do not deliver. The bike throws its rider about 2.6 times per episode that reaches it. Riding it slowly helps: 158 of 320 new episodes against 127 (p = 0.02), and is now the default. So is a walker that gets round stopped cars: pinned walks had been a tenth of all job 2 time, and fixing them took new episodes from 73 to 92 of 160.
- **How short must a `drive_to` leg be to learn?** Partly answered: PPO trained on routes 300-800 units away, handed out leg by leg as the manager does, learned to drive them faster than the scripted worker (7.8 against 6.4 destinations per 1,000 steps). Progress-only shaping had failed from 3,400.
- **Where does knowledge go?** The "K" in OaK is a model of what each option does. The road map is a hand-built instance of it for `drive_to`. A learned option model would replace the map.

## Tracking issues

In suggested order:

1. [#10](https://github.com/spinworks-tech/gta1-gym/issues/10) Re-run random and Dreamer baselines with sticky actions, so every arm is measured the same way. Done.
2. [#6](https://github.com/spinworks-tech/gta1-gym/issues/6) Find pedestrian and police positions in RAM to cut arrests. Done (v3 police rule, arrests 12 → 2).
3. [#8](https://github.com/spinworks-tech/gta1-gym/issues/8) Learned `drive_to` worker behind the same mask and termination. Closed ([#14](https://github.com/spinworks-tech/gta1-gym/pull/14), [#17](https://github.com/spinworks-tech/gta1-gym/pull/17)): it ties v3 with the police shield. The original goal, matching it without the shield, was not met.
4. [#9](https://github.com/spinworks-tech/gta1-gym/issues/9) Learned manager on mission reward only. In progress: the menu is built (`learning/options/menu.py`), no training yet.
5. [#7](https://github.com/spinworks-tech/gta1-gym/issues/7) Car-slot liveness and car damage, then retry taking a car on foot.
6. [#11](https://github.com/spinworks-tech/gta1-gym/issues/11) Re-record the videos with the v3 manager.

Also done: [#12](https://github.com/spinworks-tech/gta1-gym/issues/12) job pay counts only while a job is held ([#13](https://github.com/spinworks-tech/gta1-gym/pull/13)).
