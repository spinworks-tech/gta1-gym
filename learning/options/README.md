# Options with RAM-given termination: scripted manager

Written for: whoever picks up the options work next (GitHub discussion #3).
Why it is built this way: [docs/oak-design.md](../../docs/oak-design.md).

End-to-end deliveries of job 1 from the game opening, with no training.
Options (`walk_to`, `enter_car`, `drive_to`, `exit_car`, `wait`)
terminate on RAM state, `enter_exit` does not exist inside `drive_to`,
and a scripted manager follows the arrow with road waypoints planned
over positions other policies drove. Workers are scripted tank-style
controllers on the same RAM features a learned worker would see; they
are the part meant to be replaced.

## Architecture

Three layers. Each reads RAM; only the bottom one presses buttons.

```mermaid
flowchart TD
  RAM["PS1 RAM, read every step<br/>ctrl_x/y, ctrl_mode, arrow target,<br/>score, wanted, no_job, car records"]
  MAP["Road map (roadmap.py)<br/>driven cells + driven moves, A* waypoints"]
  MGR["Manager (manager.py)<br/>picks the option and its goal,<br/>preempts when the arrow moves,<br/>ends the episode on pay / death / arrest"]
  OPT["Option (options.py)<br/>goal, termination from RAM, step budget,<br/>action mask"]
  WRK["Worker policy inside the option<br/>scripted controller, or PPO for drive_to"]
  ENV["Emulator: 14 primitive actions, frameskip 4"]
  RAM --> MGR
  MAP --> MGR
  MGR -- "option + goal" --> OPT
  RAM --> OPT
  OPT -- "masked action set" --> WRK
  WRK -- "one primitive action" --> ENV
  ENV --> RAM
  OPT -- "success / fail / preempted" --> MGR
```

The manager as a state machine: one state per option, transitions on RAM
events. From any state, an arrow target that moves more than 128 units
preempts the option and the manager chooses again; pay, death, arrest,
`MISSION FAILED!` and the step limit end the episode.

```mermaid
stateDiagram-v2
  [*] --> walk_to: on foot
  [*] --> drive_to: in a vehicle
  walk_to --> walk_to: waypoint reached, or stuck (replan)
  walk_to --> enter_car: job accepted and within 48 of the target car
  enter_car --> wait: ctrl_mode 2 to 0 (arrow still on this car)
  enter_car --> walk_to: budget spent
  wait --> drive_to: arrow moved on (preempted)
  wait --> exit_car: arrow did not move, this is the wrong vehicle
  exit_car --> walk_to: ctrl_mode 0 to 2
  drive_to --> drive_to: waypoint reached, or stuck (replan)
  drive_to --> walk_to: ctrl_mode 0 to 2 (pulled out, or fell out)
  drive_to --> wait: final goal reached, no pay yet
  drive_to --> [*]: score jump of 15,000 or more (paid)
```

| option | mask (of 14 actions) | succeeds when | fails when |
|---|---|---|---|
| `walk_to(x, y)` | movement only, no `enter_exit`, no fire | within radius | `ctrl_mode` leaves on-foot; budget |
| `enter_car(x, y)` | movement + `enter_exit` | `ctrl_mode` 2 to 0 | budget |
| `drive_to(x, y)` | movement only, no `enter_exit`, no fire | within radius in a vehicle; a waypoint beside the car counts as passed | `ctrl_mode` 0 to 2; budget |
| `exit_car` | coast, fwd, back, `enter_exit` | `ctrl_mode` 0 to 2 | budget |
| `wait` | coast, fwd, back | budget elapsed | |

## The menu: a manager that picks from a list (2026-12-17, issue #9, `runs/options/menu2/`)

Step 1 of the learned manager. `menu.py` puts a policy in the scripted
manager's place; nothing is trained yet. The policy picks one item, and
the planner, the workers and the fixed rules carry it out:

| item | on the list when |
|---|---|
| `walk` | on foot |
| `enter` | on foot, the arrow's vehicle within reach, a job held |
| `take1`, `take2`, `take3` | on foot, that many standing cars within reach and the goal is far (with `--cars 3`: a job held) |
| `drive`, `drive_slow` (12 units per step), `pull_out`, `exit`, `wait` | in a vehicle |

It is asked when a choice ends or a leg fails, when the arrow moves, when
the drive reaches the target, when a vehicle comes within reach, and
after 150 steps at the latest: 57-70 times per job 2 episode (medians per
seed), against ~260 legs. No policy can override the police rule, the
garage approach, the ban on borrowing job vehicles, leaving a borrowed
car that is slower than walking, or running from an armed bomb, and
`enter_exit` is pressed only inside enter, take and exit.

**Gate: the scripted choices through the menu (`--menu scripted`) play the
same episodes as the manager without it.** 400 of 400 are identical in
every logged statistic: job 1 304/320, job 2 39/80. This needs the same
seed and the same `--procs` as the baseline (process i plays seed + i).

**What the choices are worth (`--menu random`: any allowed item).** Job 2
from the opening, 9,000 steps, the same five seeds:

| | random choices | scripted choices |
|---|---|---|
| **delivered** | **9/80** (2, 1, 3, 2, 1) | **39/80** (7, 9, 7, 7, 9) |
| got the bike | 39/80 | 61/80 |
| died / arrested / timed out / failed | 35 / 9 / 22 / 2 | 13 / 6 / 21 / 1 |
| median steps when delivered | 7,890 | 5,360 |
| `enter_exit` share of actions (mean) | 1.4% | 1.7% |

The difference is clear (p < 0.0001). The 9 are what the planner, the
workers and the fixed rules achieve with no sensible choices on top.

**Two wrong numbers on the way.** The first random run read 25/80. 20 of
those were job 1: the menu offered cars before a job was held, which the
scripted manager never does with `--cars 3`, so the player drove up to the
phones from another side and answered the wrong one, and pay for any job
counted as a delivery. The menu now follows `--cars`, `run_scripted.py`
logs which park job was taken, and `summarize.py` does not count pay for
another one. The scripted job 2 runs were rechecked: the 26, 36 and 39
of 80 are all job 2, and one early 5/16 was really 4/16 (corrected
below). The second run was then published as 12/80, but 3 of those were
paid for a *taxi* job: a borrowed taxi offers one, and its target takes
over the arrow. Pay now counts only within 400 units of the intended
job's garage (true deliveries land within 191). **A manager trained on "a
job was paid" would find the same shortcuts: reward the intended job
only.**

## Is there anything to gain from better choices? (2026-12-17, issue #9, `runs/options/tries/`)

Measured before training anything. `try_choices.py` plays job 2 with the
scripted manager, forks the process at some of its choices, takes one
allowed item in each copy and lets the scripted manager finish. Every item
is thus judged from the same game state, by deliveries. One copy per
choice keeps the original randomness; all 160 of those replayed the
original episode exactly.

**Screen:** 45 new episodes (seeds 20000-20044), 6% of the choices after
the phone, every allowed item, 4 copies each: 136 choices, 1,904 tries.
An alternative beat the scripted item by 2 or more of 4 at 24 choices;
shuffling the results gives 23, so on its own this shows nothing. Over all
choices, getting out of the vehicle early is worse (122/264 against
167/264); no other item differs clearly from the scripted one.

**Confirm:** those 24 choices, 24 fresh copies per item. Two choices hold
up (p < 0.0001, 37 comparisons); the rest do not:

| moment, both at the bike's pick-up | scripted item | best alternative |
|---|---|---|
| back on the bike, arrow still on it (seed 20009, t 4,879) | `drive` 4/24, 20 died | `wait` **23/24** |
| borrowed car 39 units from the bike (seed 20010, t 3,832) | `exit` 2/24, 21 timed out, mostly never on the bike | `drive` **20/24** |

Neither is a rule. Over every screened choice on the bike with the arrow
still on it, `wait` did no better than `drive` (41/60 against 46/60), and in
the borrowed car beside it `drive` did no better than `exit` (7/16 against
9/16). What is right depends on what is around the player. The 6% sample
says such moments exist, not how often; and it changes one choice at a
time, so it cannot see gains that take several.

**Riding the bike slowly all the way** is the one longer change tested,
suggested by the screen (56/64 against 49/64 for one choice). Full episodes,
ten new seeds, 32 each (`runs/options/slow_bike/`, `tries/own_s*`):

| | full speed | bike at 12 units per step |
|---|---|---|
| delivered, seeds 30000-34000 | 61/160 (14, 11, 12, 9, 15) | 78/160 (15, 19, 18, 13, 13), p = 0.07 |
| delivered, seeds 40000-44000 | 66/160 (12, 16, 10, 16, 12) | 80/160 (14, 13, 18, 20, 15), p = 0.14 |
| **delivered, both** | **127/320** | **158/320**, p = 0.02 |
| got the bike | 211 | 226 |
| delivered, of those with the bike | 127/211 | 158/226, p = 0.04 |
| falls per episode with the bike | 2.6 | 1.9 |
| died with the bike | 37 | 26 |
| median steps when delivered | 5,735 | 5,080 |

It costs no time, and it is now the default. `--no-slow-bike` gives the
manager behind every earlier job 2 number in this file, including the menu
gate and the choice test above (`try_choices.py` has the same flag). Job 1 is
untouched: 320 of 320 episodes identical to the earlier runs (304 delivered).

**How the first half came to need a second.** The first version, a menu
policy, gave 82/160 (p = 0.02) but did not always ride slowly. Replaying it as
the default showed two gaps. The menu missed an arrow that moved on the very
step a leg ended, and kept the old choice for up to 150 steps; the policy is
now asked then too. And a thrown rider who gets straight back on counts as
having borrowed the bike, so the next leg ran at full speed. With both closed
the same seeds gave 78/160, too weak to decide, so the second half was run on
untouched seeds, with the rule set beforehand that slow riding stays only if it
delivers more there as well. The menu and the plain manager again play
identical episodes (job 2 160/160 on the final code, job 1 320/320). The
random-choice runs and the choice test were made before these fixes.

**At full speed the scripted rate on new seeds is 40% (127/320), not the 49%
(39/80) of the five seeds it was developed on.** The gap is within chance (p =
0.16), but compare with the new-seed number from here on. The bar set for the
learned manager (97/160) assumed 49%; with slow riding the manager is at 49%
on new seeds, and a clear gain (p < 0.05) needs about 98/160. That bar was
raised again by the walking fix below.

## What the two moments were, and a walking fix (2026-12-18, `runs/options/moments/`, `runs/options/walk/`)

The two choices that held up in the confirm run were replayed with the
manager of that run (all 98 copies ended as before), logging the cars and
people near the player for 400 steps and saving screenshots.

- **Back on the bike, `drive` 4/24 against `wait` 23/24.** With the arrow
  still on the bike, `drive` first rolls the bike straight ahead (the
  pull-away), here south onto the pavement; the route from there cuts
  across two cars standing in the road about 200 units east. In all 24
  copies the rider is thrown beside them, and in 18 dies there walking back.
  Waiting ~18 steps lets the arrow move to Diego's first; the bike then
  starts on the planned route and passes north of the cars.
- **Borrowed car beside the bike, `exit` 2/24 against `drive` 20/24.** A
  gang member sits on the job's bike. After getting out, the walk is routed
  down to the pavement and back, and a car that stopped in the lane pins the
  player against its flank: 392 steps on foot, still for ~60% of them,
  never on the bike, 21 timeouts. Driving on, the rider takes the bike ~150
  units away and stops, and the player follows and takes it.

**Pinned walks were 10% of all job 2 time.** Over the 320 slow-bike
episodes, a walk with the player held within 30 units for 200 steps or more
happened 500 times, 277,000 steps in all, in 69 of the 75 timeouts. They
cluster round the bike and by the jammed bridge at y ~2960. `walk_to`'s
recovery backed off 8 steps, turned ~45° and walked 20 steps, alternating
sides: too short to clear a car's flank, and each try undid the last.

**The fix:** turn ~90° (4 steps), walk 20, 30, 40, 50, 60 steps on
successive tries, two tries to a side before switching. Before a job is held
the old short sidestep stays: the first version also used it on the way to
the park phones, and 61 of 320 job 2 episodes then answered job 1's booth,
64 units away. `--no-walk-fix` gives the old walk (it reproduces seed
30000's 32 episodes exactly).

| job 2, 32 episodes per seed | old walk | walk fix |
|---|---|---|
| seeds 30000-44000 (used to find and fix it) | 158/320 | 166/320, p = 0.58 |
| **seeds 50000-54000, untouched** | 73/160 (12, 20, 15, 10, 16) | **92/160** (19, 21, 12, 17, 23), p = 0.04 |
| pinned walks, untouched seeds | 246 (142,000 steps) | 12 (9,000 steps) |
| timeouts / died / arrested, untouched seeds | 40 / 30 / 15 | 13 / 28 / 27 |
| median steps when delivered, untouched seeds | 5,129 | 5,062 |

![Job 2 outcomes, old walk against the walk fix](fig4_job2_walk_fix.png)

(`walk_chart.py`; "other" is pay for the wrong job or a failed job.)

Job 1: 305/320 against 304/320. As set beforehand, the fix stays because it
also delivers more on the untouched seeds. It turns timeouts into deliveries,
but also into deaths and arrests: on the development seeds deaths rose from 53
to 73 (p = 0.06), on the untouched ones they did not (30 to 28).

**The job 2 baseline is now 92/160 (58%) on seeds 50000-54000.** A learned
manager needs about 110/160 on further new seeds to be clearly better.

## Job 2 from the opening with a borrowed car (2026-12-09, `runs/options/jobs_grid/`)

`run_scripted.py --grid --cars 3 --booth 1 --length 9000`: walk to the
booth, then take a standing car for the ~15,000-unit drive round the
river's east end to the bike. Jobs are not timed in the game, so job 2
is judged on 9,000-step episodes: the walk to the booth alone takes
~1,300 steps, and at 4,500 steps the same setup delivered 0/8.

| change | job 2 delivered |
|---|---|
| `--cars 3`: take a car only once a job is held | 3/8 (seed 1000) |
| leave a borrowed car slower than walking (300 units in 200 steps), ban it, walk 300 steps | 4/16 (first published as 5/16; one was job 1) |
| never borrow a job's own vehicle; borrowed cars steer round traffic and pull out round a stopped car | 8/32 |
| got into the wrong car: get out, board the arrow's vehicle from its far side | **13/32** |

16 episodes per seed, seeds 1000 and 3000 (9/16 and 4/16). Job 1 stays
at 304/320 and job 3 from the truck is unchanged.

What the replays showed:

- **The bridge at y ~2960** (x ~6,400-10,400) jams: trucks stop across
  it. Borrowed cars rammed them until they burnt out (deaths in the car
  with no wanted level), or stood wedged for 2,000+ steps (a bus at
  (10640, 4576)). Backing out straight and driving on hits the same car
  again; `drive_to` with `avoid` now backs off 10 steps, releases, and
  pulls out 12 steps on the side away from the car ahead. A player who
  leaves a car there and walks is still pinned by the jam (4 of 32).
- **Job 3's bomb truck** stands on the route at (10208, 8544) and was
  borrowed, then blew up. The jobs' own vehicles (`JOB_CARS`) are never
  taken, and a bomb message in a borrowed car means get out, not drive
  carefully.
- **The wrong car.** A borrowed car is left 90 units short of the bike;
  walking on to the bike, enter_exit got back into the borrowed car, and
  the manager, already at the target, drove it at the bike and shoved
  the bike along for the rest of the episode. After boarding what
  should be the arrow's vehicle, a player more than 24 units from the
  arrow with a vehicle within 16 of it is in the wrong one.
- **The bike** throws its rider where an elevated railway crosses the
  road at x ~3250, y ~1600 (the game, not an action), and the bike rolls
  on; boarding it again repeats this.

Remaining failures then (19 of 32): about 8 near the bike after
getting it, 4 pinned on the bridge on foot, 3 on foot near the bike
without boarding it, 4 others.

Follow-ups (2026-12-10):

- **Deaths at the bike: our own car set it alight.** All four deaths
  near the bike had the same cause. The borrowed car arrived at ~20 units per step:
  waypoint look-ahead started the final leg (the only one with a slow
  zone) just ~120 units out, and getting out braked over 24 steps,
  sliding the car 150 units along the row of parked bikes 25 units
  below them. The job bike burnt from then on; the player rode it 6-10
  steps, came off, and tried to board the wreck until dying. Every
  delivery's slide stopped short of x 3426, every death's past it.
  Within 300 units of its goal with a clear line, a taken car now
  drives straight at it (`TAKEN_SLOW`): no deaths at the bike since,
  job 1 unchanged at 304/320.
- **The wrong booth (4 of 32).** Crossing the road up to booth 2, a
  passing cab pins the player; `WalkTo`'s walk-round then walks 20
  steps blind on a turned heading and answers booth 1 or 3, 64 units
  away. On the last leg to a chosen booth other than job 1's, the walk-round
  stops once it faces more than 0.9 rad from the goal (`no_wander`).
  Applied to every goal within 150 units it broke walking everywhere
  (job 1 opening 71/80 -> 53/80, job 2 5/32): `WalkTo` goals are mostly
  waypoints 48 units ahead.

Five seeds, 16 episodes each, 9,000 steps:

| seed | slow last leg (`f8456f8`) | + booth rule (`4e4f74f`) |
|---|---|---|
| 1000 | 9 | 4 |
| 3000 | 7 | 5 |
| 5000 | 3 | 8 |
| 7000 | 7 | 6 |
| 9000 | 4 | 3 |
| **delivered** | **30/80** | **26/80** |
| wrong job | 4 | 0 |

Job 2 from the opening delivers about a third of the time, and one seed
ranges from 3/16 to 9/16. Seeds 1000 and 3000 were lucky ones: the 13/32
and 16/32 measured on them overstate the rate, and a two-seed difference
of a few episodes is noise. Compare job 2 changes on at least five
seeds.

- **Pinned under the bridge (22 of the 54 failures above).** On foot,
  the walk planner left the pavement for the side of the bridge ramp at
  x ~9870, where the ramp (7-degree slope codes 25-32, rising west over
  x 9856-10367) is almost a cube high. The player walked along the
  ground beside it to under the deck's end at (9797, 2966) and stood
  there, sent west into open air, for the rest of the episode (the
  girders draw over the hidden player). `Roadmap.from_grid` joined a
  ramp block to its neighbours in every direction; now a ramp (codes
  1-40) joins only along its slope axis (1-4 and 9-24 along y, 5-8 and
  25-40 along x; 2,920 adjacent segment pairs agree, 6 do not) or to a
  ramp on the same axis beside it. Codes 41-44 cover 1,000+ blocks and
  are left as they were.

| seed | + booth rule | + ramps entered at their ends |
|---|---|---|
| 1000 | 4 | 9 |
| 3000 | 5 | 7 |
| 5000 | 8 | 7 |
| 7000 | 6 | 5 |
| 9000 | 3 | 8 |
| **delivered** | **26/80** | **36/80** |

Pinned at the bridge's east end: 22 -> 2. Job 1: 304/320, every start
and seed identical.

- **Shoving a truck on the bridge (11 in-car deaths on y ~2960).** A
  borrowed car came up behind a tanker in its lane and pushed it west
  at 3-6 units per step for ~250 steps until the car burnt out with the
  player in it (no wanted level). Moving 18 units in 6 steps never read
  as blocked, and the tanker's car record sat 95 units ahead and 22 to
  the side of the car pushing its tail, beyond what `_ahead` looks at,
  so the steering round cars never engaged either. With `avoid` on
  (borrowed cars), `DriveTo` now also pulls out after 20 steps below 6
  units per step with a car under 45 units ahead in the lane, or with
  the throttle held outside the slow zone (`SHOVE_STEPS`). The first
  condition alone changed nothing (35/80, the replayed death
  identical).

| seed | ramps | + pull out when shoving |
|---|---|---|
| 1000 | 9 | 7 |
| 3000 | 7 | 9 |
| 5000 | 7 | 7 |
| 7000 | 5 | 7 |
| 9000 | 8 | 9 |
| **delivered** | **36/80** | **39/80** |

In-car deaths on the bridge row: 11 -> 1. Job 1: 304/320, identical
again; job 3 from the truck: 8 episodes, still none past Tommy. The
failures moved downstream: time-outs went 13 -> 21, 9 of them holding
the bike on the way to Diego's (four where the bike throws its rider
under the railway at (3240, 1600)), and 7 near the bridge's east end
without a car (x 10180-10700). Deaths at the bike: 8.

**Thrown off the bike (2026-12-10, not fixed).** "Where the hell ya
goin', chickenshit?" marks each fall: 161 over the 61 episodes that
reached the bike (2.6 each), all along the route, not only at the
railway. Seen causes: the bike riding into the back of a stopped bus at
9-22 units per step, again after every re-mount (a car would just
bump it), and a head-on car under the viaduct at (3244, 1578). After
that fall the player can circle the bike 20-40 units away, out of
reach of enter_exit, and now and then gets into one of the other bikes
lying nearby (sprites 0x3B9/0x3C0; cars are 0x32-0x52), gets out and
repeats until time runs out: 2-3 of the 80 episodes. A probe from
that state boards it from 20 units west in 19 steps. Three tries,
all reverted. Each was tested from a savestate taken just after that
fall (`config/mission_states/job2_thrown.state`, gitignored), 16
episodes, against 10/16 delivered by the committed code:

| change | result |
|---|---|
| `enter_car` walks in to 20 units when another vehicle is nearer than its goal | 3/16 |
| a bike gets `avoid` like a borrowed car (sprite >= 0x3B0) | 10/16; five seeds 39/80 vs 39/80, falls 2.6 -> 2.2 per episode |
| each wrong vehicle boarded turns the far-side approach a quarter turn | 11/16, still 5 never back on |

Untried: a speed cap on the bike (as on job 3's truck), which trades
falls for a slower ride on episodes that already run out of time.

The falls also account for most deaths: 8 of the 13 come on foot,
walking back to a thrown bike (stage 1, bike paid), mostly within
x 3000-3500, y 1900-2200. In one replay a car hit the bike seconds
after it pulled away from the pick-up, then stopped on the thrown
player, who died ~30 steps later. Two more died getting out of a
borrowed car at the bike.

## Jobs 2-3 on the city map (2026-12-08, `runs/options/jobs_grid/`)

8 traced episodes per probe, `--grid`. Changes on the way:

- **Railway.** `type_map_ext` bit 7 marks railway cubes (123 of 196 field
  cube types, plus 3 road ones, presumably level crossings). Track is
  never a planner node, and an elevated track overhead leaves the street
  below open. Before this, job 3's route went up onto the elevated line
  at x ~12000 and stalled at (11900, 4530); now it runs north along
  x ~10700. Job 1 unchanged (304/320).
- **Booths.** The pavement walk reached a pinned booth along the booth
  row and answered the first booth it passed (most job 2/3 openings did
  job 1). A booth answers within ~35 units in x, down to y ~8755; the
  walk now goes along y 8850 from x 7760 and turns straight up, with
  tight, unskippable approach points: 13 of 16 openings answered the
  right booth.
- **Walking by water.** No diagonal steps past a blocked cell on the
  walking map, and cells beside water cost as much as grass: job 2's
  walk drowned at (9020, 7040) clipping a river corner.
- **The bomb truck.** Once a message mentions "bomb" or "explosives",
  `drive_to` caps speed at 8 units per step and steers round cars
  ahead (without it, "Too many bumps and they blow!" ended 3 of 4
  drives). On "before she blows!" the player gets out and runs 300
  units from it (standing by it, 3 of 3 died).
- **Boarding from the far side.** Job 3's truck faces north, door on
  the west, and the player came from the east over a strip of pavement
  by the water and drowned (4 of 8). Within 120 units of the arrow's
  vehicle and 96 of open water, a player on the passenger side first
  walks to a point 40 units off the driver's door. Only by water:
  circling Jimmy's car to its door shoved it to face north, and the drive
  stalled at (10784, 6000-6090) (job 1 accepted 76/80 -> 72-73/80).
  Water-gated, job 1 is back to 304/320, identical to before.

Results:

| probe | before (old road map) | now |
|---|---|---|
| job 2 from the bike | 0/8 delivered, wedged off the map | **8/8 paid at Diego's** (+15,000) |
| job 2 from the opening | stuck at the first wall | right booth, then the ~9,000-unit walk to the bike times out at (9900, 3080): needs a car |
| job 3 from the truck | wedged ~900 units in | board and reach the precinct; the bomb arms in 6-8/8 and blows ("Makin' bacon!") in 2-4/8 over three runs; then wanted, killed or arrested before Tommy (7328, 2800) |
| job 3 from the opening | stuck at the first wall | about half board the truck; 2/8 armed the bomb |

Next: a car for job 2's long walk, and getting away from the police
after job 3's bomb.

## Result: city map planner (2026-12-08, `runs/options/grid/`)

`tools/map_grid.py` decodes the PC `NYC.CMP` block map: per block and
level a cube type (air, water, road, pavement, field, building), lane
directions and slope. `Roadmap.from_grid` makes a planner graph of it
at the usual 32-unit cells: a block is a node at every level where a
road, pavement or field cube has air above it; neighbouring blocks join
when they share a level or one is a ramp; everything else is a hard
wall. Goals snap to the nearest cell reachable from the start (garage
interiors, the crane over water). Driving prefers road, then pavement,
then field. Walking uses a second map: pavement, then road, then field,
and nothing below ground level. `run_scripted.py --grid` switches both.

Job 1, 40 sticky episodes per start and seed, seeds 1000 and 3000,
delivered (median steps):

| start | v3 (driven road map) | grid, first | grid, fixed |
|---|---|---|---|
| route far | 79/80 (310) | 76/80 (315) | 79/80 (167) |
| Jimmy's car | 78/80 (1,007) | 79/80 (755) | 78/80 (657) |
| job accepted | 77/80 (2,585) | 69/80 (1,950) | 76/80 (2,034) |
| opening | 61/80 (3,837) | 67/80 (3,324) | 71/80 (2,858) |
| total | 295/320 | 291/320 | 304/320 |

Total p = 0.20, opening p = 0.06 (Fisher). The first grid run failed
two ways, both fixed:

- **Garage approach.** The grid route from Jimmy's car arrives along
  the door's own row from the east, then drove south to the old via
  point (7600, 6840) and back. When the last legs already run along
  the row east of the squaring point (7500, 6702), the manager now goes
  straight there (grid only, so v3 is unchanged).
- **Walking.** With one road-first map the player walked down the
  lanes at x 8320-8576 and was run over at (8323, 8758). A
  pavement-first walk map that ranked field above road then took every
  opening episode onto the railway (0/80): the track at x 7104-7168 is
  field cubes, live, and kills at (7160, 7920). Field last fixed it.

Remaining failures: five deaths in Jimmy's car soon after boarding it,
around (10400-10550, 5860-6170), and about seven timeouts nosed at the
door, (7393-7470, 6664-6722).

## Probe: jobs 2-4 (2026-12-08, `runs/options/jobs/`, `runs/options/jobs_at/`)

**None of jobs 2-4 can be finished with what exists now. The road map
covers only job 1's area (x 6,464-12,160, y 4,544-9,152), and no
target of jobs 2-4 is on a cell of it.** `Roadmap.plan` returns `None`,
so `walk_to` and `drive_to` head straight at the target and wedge on
the first wall.

From the opening (`run_scripted.py --booth 1|2|3`, 8 sticky episodes
each), every booth's phone is answered (steps 809-1,539), then 24 of 24
episodes time out with score 0, each job stuck at one wall for the last
~3,000 steps. Booth 0 (job 1) still delivered 4 of 4.

To see the later phases, `probe_jobs.py` answers the phone, writes the
player 40 units from the job's first target (a diagnostic RAM write, see
`docs/ram-writes.md`) and saves `config/mission_states/job{2,3,4}_at_target.state`.
The manager then ran 4 traced episodes from each:

| job (booth x) | brief | phases seen | what stops it |
|---|---|---|---|
| 2 (7919) | "The Angels wasted one of our guys…" | get on a bike at (3488, 2144), +5,000; "The shit's in the bike's gas tank. Take it to Diego's in North East Hackenslash." → (7072, 544) | On the bike, the manager runs job 1's "at the target in a vehicle: wait, then get out" step. The player ends up off the bike and the arrow points back at it; enter/exit loops until the Angels kill the player ("Where the hell ya goin', chickenshit?"), 3 of 4. The 4th rode off and wedged at (6181, 539), off the map |
| 3 (7983) | "The new police chief wants a bigger cut… Use the truck in South Nixon Island." | get in the truck at (10208, 8544), +5,000; "Head to South No Law Precinct. The bomb will arm when you get there." → (11744, 2272) | `drive_to` wedges at about (10560, 7690), ~900 units in, 4 of 4 |
| 4 (8047) | "We need two yellow cabs for a bank job…" | the first target is the drop-off, a dockside crane over water at (864, 14112) | The arrow never points at a cab; `enter_car` walks into the water and drowns, 4 of 4 |

What each job needs beyond job 1's options:

- **All three: a road map of the wider city.** The routes are thousands
  of units long (job 2's first target is ~7,800 from the phones), so on
  foot they also need a car.
- **Job 2: don't park on the bike.** Done (`PULL_AWAY` in
  `manager.py`, `runs/options/pullaway3/`). The get-out rule was not the
  cause: frames show the bike lost 28 steps into the 60-step `wait`,
  with the manager only coasting, among the Angels. The arrow leaves a
  boarded vehicle only after ~33 steps. Now, after `enter_car` onto the
  arrow's own vehicle, the manager drives 200 units ahead at full speed
  until the arrow moves on, then carries on as before (wait, then get
  out, if it hasn't). Job 2 from its target state: deaths 3/4 → 0/8;
  all 8 ride toward Diego's and wedge off the road map (one reached
  (7068, 502) on foot, 44 units from the target, without pay). Rolling
  at 3 units per step instead: 4/8 died. Getting out as soon as the
  drive arrived: job 1 opening 33/40. Job 1 over seeds 1000 and 3000
  against v3: opening 61/80 vs 66/80 (p = 0.44), accepted 77/80 vs
  74/80 (p = 0.50), pooled 138/160 vs 140/160 (p = 0.87); deliveries
  take ~100-250 steps longer (median).
- **Job 3: probably a get-out-and-run step** once the bomb arms; not
  reached.
- **Job 4: a new skill.** Find a yellow cab with no arrow to guide you,
  twice. Needs the car model from RAM (as for police cars, sprite at car
  `+0xCC`).

Teleport pitfalls: south and west of the job 4 crane is water, and the
player drowns while settling. A death during the settle then reads as an
"arrest" in the next run (the respawn moves the player more than 1,500
units). `probe_jobs.py` now exits if the player died.

```
.venv/bin/python learning/options/run_scripted.py --start config/boot.state \
    --booth 1 --episodes 8 --procs 4 --trace --out runs/options/jobs/booth1
.venv/bin/python learning/options/probe_jobs.py --booth 3 --dx 40 --dy 0 \
    --out config/mission_states/job4_at_target.state
```

The trace now also logs the arrow target, `mission_stage`, `no_job` and
each new on-screen message; `stats.jsonl` gains `messages`.

## Result: car speeds and the patrol car (2026-12-14, issue #8, `runs/options/drive_ppo/run3`-`run5`)

**Run 3 with v3's police rule as a shield is the learned worker to use**:
299/320 deliveries and a wanted level in 20 episodes, against v3's
297/320 and 25 (Fisher p = 0.88 and 0.54). The goal was to drop the
shield. That failed: without it the learned worker still rear-ends the
patrol car, even though it now sees how fast that car is going.

Same recipe as run 1 (4 starts × seeds 1000/3000 × 40 sticky episodes,
`config/roadmap.npz`, no `--grid`), so the run 1 table above compares
directly.

| start | v3 | run 1 | run 3 | **run 3 + shield** | run 4 | run 5 |
|---|---|---|---|---|---|---|
| route far | 79/80 | 80/80 | 80/80 | 80/80 | 80/80 | 80/80 |
| Jimmy's car | 78/80 | 71/80 | 72/80 | 76/80 | 72/80 | 69/80 |
| job accepted | 74/80 | 71/80 | 71/80 | 76/80 | 70/80 | 72/80 |
| opening | 66/80 | 57/80 | 69/80 | 67/80 | 63/80 | 62/80 |
| all | 297 | 279 | 292 | **299** | 285 | 283 |
| episodes wanted | 25 | 68 | 53 | **20** | 77 | 90 |
| arrests | 5 | 19 | 12 | 5 | 17 | 17 |

**Run 3: car speeds.** Each of the 8 nearest cars now also carries its
velocity in our frame. `CarTracker` (`options.py`) averages each slot's
motion over up to 4 steps, because position updates are uneven, and it
drops the history when a slot jumps more than 40 units (a reused slot).
The observation grows from 140 to 148 values. Run 1 and run 2
checkpoints still load and get the old 140; re-running run 1 through
the new code reproduces its episodes step for step. Against run 1:
292 vs 279 (p = 0.13). The gain is all at the opening, 69 vs 57
(p = 0.03), which is odd, because the learned worker drives only 18% of
the steps there. From Jimmy's car, where it drives 70-77% of the steps,
nothing changed (72 vs 71).

**Where the wanted levels start.** All runs 3-4 episodes from Jimmy's car
and job accepted were re-run with the cars and people logged around each
wanted onset. The episodes reproduced exactly. 84 of the 90 onsets were the
learned worker hitting the patrol car (slot 30), the same crash v3 found in
issue #6. It was 40-65 units ahead, same lane and direction, going 6-13
units per step against our 18-19. The other 6 were pedestrians or unclear,
mostly on scripted legs. Seeing the closing speed did not make the worker
brake.

**Run 4: more patrol car encounters** (`--route-frac 0.5`, half the
routes along the job route) made it worse. From Jimmy's car it got wanted
in 37 episodes against run 3's 14 (p = 0.0002). It learned to push past.

**Run 5: a per-step penalty** (`--follow-penalty 0.02`,
`drive_env.closing_on_police`) charges 0.02 × closing speed on every step
a police car is ahead in our lane inside v3's follow zone (the
`DriveTo._hold` geometry). It is a penalty, so it cannot be farmed.
It did not help: wanted in 90 episodes against run 4's 77 (p = 0.28).
Over the last 300 training episodes it cost 0.6 reward per 1,000 steps,
against 51 of progress reward. That is about 30 units of closing on a
police car per 1,000 steps, or a few steps in the follow zone.

**Reading.** Runs 2, 4 and 5 changed the reward or the route mix, and
each got wanted more often than the run it built on. The likely
bottleneck is how rarely training puts the worker behind a patrol car,
not what the reward says when it does. A curriculum
would make the rare case common: writing a car record's position
relocates the car, so the patrol car could start 100-200 units ahead in
our lane. It is untried. It needs placement on road, and the patrol car's
driving may not resume cleanly after the write.

Reproduce:

```
.venv/bin/python learning/options/train_drive.py --out runs/options/drive_ppo/run3
.venv/bin/python learning/options/train_drive.py --route-frac 0.5 --out runs/options/drive_ppo/run4
.venv/bin/python learning/options/train_drive.py --route-frac 0.5 --follow-penalty 0.02 \
    --out runs/options/drive_ppo/run5
.venv/bin/python learning/options/run_scripted.py --start config/mission_states/job1_in_car.state \
    --episodes 40 --procs 4 --seed 1000 --worker runs/options/drive_ppo/run3/final.pt --shield \
    --out runs/options/drive_ppo/eval/run3shield_in_car_s1000
```

## Result: learned drive_to (2026-12-03, issue #8, `runs/options/drive_ppo/`)

**A PPO-trained `drive_to` matches scripted v3 when v3's police rule
backs it up**: 288/320 deliveries against 297/320 (Fisher p = 0.26), 4
starts × 2 seeds × 40 sticky episodes. Without that backup it loses
(279/320, p = 0.025), every traced time for the same reason: it
rear-ends the job-1 patrol car.

**Setup.** The manager is v3 and unchanged. `run_scripted.py --worker
CKPT` gives the learned policy the road-waypoint legs (radius 80, budget
300, the ones the manager skips ahead on). The final leg, the garage
approach and taken-car legs stay scripted. That is 17-33% of the steps from the
opening, job accepted and route far, and 67-70% from Jimmy's car. Mask
(actions 0-9: no `enter_exit`, no fire), termination, budget and the
reverse/forward release are `DriveTo`'s own. `Option.step` is now
`observe()` + `choose()`, so the training env runs the same bookkeeping
(scripted v3 episodes are byte-identical to before).

- *Observation* (`drive_policy.features`, 140 floats, all RAM): goal
  bearing and distance in the car's frame, own speed, stuck indicator,
  leg type, wanted level, last action, the 4 nearest cars (offset,
  relative heading, police flag), and a 10 × 9 patch of the road map
  around the car (which cells cars were driven on).
- *Env* (`drive_env.py`): starts in Jimmy's car (the 7 in-car
  savestates); routes to road-map points 300-800 units away, legs handed
  out as the manager does. Reward: 0.01 per unit of new closest approach
  to the leg's goal, +0.5 per leg, +1 per destination, -1 per wanted
  level gained, -3 and the end on death, arrest, a failed leg or leaving
  the car. Being put out at Dulli's door (a random route delivering job
  1) ends the episode without a penalty.
- *PPO* (`train_drive.py`): MLP 256-256, 16 envs, 5M steps, 1.9 h at
  ~720 steps/s.

**On its own routes the learned worker beats the scripted one**
(`eval_drive.py`, the same 40 routes for both):

| worker | destinations / 1k steps | legs / 1k | units / step | wanted / 1k | shaping / ceiling |
|---|---|---|---|---|---|
| scripted v3 | 6.37 | 54.8 | 6.96 | 0.17 | 0.506 |
| learned (run 1) | **7.77** | 59.6 | 7.80 | 0.17 | 0.503 |

The shaping takes the same share of its ceiling for both, and the
action mixes are close (forward and forward-turns ~75%), so nothing is
being farmed.

**In the job** (manager v3, sticky 0.1, seeds 1000 and 3000; v3 at seed
3000 for the opening, accepted and route far was run for this):

| start | v3 | learned | learned + shield | median steps v3 / learned / shield | wanted episodes v3 / learned / shield |
|---|---|---|---|---|---|
| route far | 79/80 | 80/80 | 80/80 | 313 / **252** / 252 | 0 / 0 / 0 |
| Jimmy's car | 78/80 | 71/80 | **79/80** | 1,012 / 957 / 1,133 | 5 / 22 / 6 |
| job accepted | 74/80 | 71/80 | 72/80 | 2,407 / 2,365 / 2,478 | 11 / 22 / 7 |
| opening | 66/80 | 57/80 | 57/80 | 3,690 / 3,708 / 3,758 | 9 / 24 / 8 |
| all | **297/320** | 279/320 | **288/320** | | 25 / 68 / 21 |

Arrests: v3 5, learned 19, learned + shield 3.

**Why the plain learned worker loses.** All 11 wanted levels traced
from Jimmy's car (seed 3000) started on a learned leg, 7 of them at steps
183-241 around x 9100-9700, y 7300-7570. Re-run with the police cars
logged, every one was the same as v3 found in issue #6: full throttle (15-18
units per step) into the patrol car (slot 30), 39-70 units ahead, same
direction, within ±30 laterally. The policy sees where police cars are but
not how fast they go, and in training a wanted level is cheap: most never
become an arrest.

**Shield** (`--shield`): v3's police rule (`DriveTo._hold`) overrides the
policy while a police car is close ahead in our lane; the policy drives
the rest. No retraining. It removes the gap from Jimmy's car (79/80) and
brings wanted levels below v3's. Its cost is time: trailing the patrol
car takes the median from Jimmy's car to 1,133 steps. From the opening
that time is short: 18 of its 23 failures are timeouts (v3: 11 of 14),
with the job accepted at steps 1,400-2,700 and the car at the door.

**Run 2 made it worse** (`runs/options/drive_ppo/run2`): half the routes
to the job-1 approach point (7600, 6840) and a wanted penalty of 3. In
training, wanted levels went up (0.32 per 1k steps against 0.16), and from
Jimmy's car it delivered 67/80 with wanted in 44 episodes. Seeing the
patrol car more often is no help without its speed.

A first run (`run0_garage_penalised`, stopped at 250k steps) counted
being put out at Dulli's door as leaving the car (-3), which would have
taught the worker to keep away from the garage.

Reproduce:

```
.venv/bin/python learning/options/train_drive.py --envs 16 --total-steps 5000000 \
    --out runs/options/drive_ppo/run1
.venv/bin/python learning/options/eval_drive.py --worker runs/options/drive_ppo/run1/final.pt \
    --episodes 40 --out runs/options/drive_ppo/eval/routes
.venv/bin/python learning/options/run_scripted.py --start config/mission_states/job1_in_car.state \
    --episodes 40 --procs 4 --seed 1000 --worker runs/options/drive_ppo/run1/final.pt --shield \
    --out runs/options/drive_ppo/eval/shield_in_car_s1000
```

## Result v3: police rule (2026-12-02, issue #6, `runs/options/police/`)

The pedestrian and police records are now known (`docs/ram-map.md`,
*People, cars and police*). The finding that mattered is about the cars,
not the pedestrians. **Every wanted level logged on the scripted route,
9 of 9 over 24 drives from Jimmy's car, began with rear-ending the patrol
car** (car slot 30, police sprite `0x49`). It was 50-80 units ahead,
centre to centre, within ±50 laterally, and going the same way at 0-16
units per step against our 12-25. No pedestrian was involved.

`drive_to(police=True)` reads the police cars from RAM. It is **on by
default** since v3: `ScriptedManager(police=True)`, and `run_scripted.py
--no-police` turns it off to reproduce v2. When a police car is ahead
in a ±60-unit lane, going our way and closer than 100 + 10 × speed,
`drive_to` coasts. Inside 100 + 4 × speed it brakes, so it follows the police car and does not pass it. It skips this
once wanted (stopping gets us arrested) and for oncoming police cars. It
holds for at most 120 steps per leg, and never from a standstill, so a
parked police car cannot end a drive. Same protocol as v2: sticky 0.1,
40 episodes per start, 4 env processes. "v2" below is the same code with
`--no-police`; at seed 1000 its stats are byte-identical to
`runs/options/v2/`.

| start | v2 | v3 (police) | wanted started v2 / v3 | arrests v2 / v3 |
|---|---|---|---|---|
| route far | 40/40 | 40/40 | 0 / 0 | 0 / 0 |
| in Jimmy's car, seed 1000 | 35/40 | **40/40** | 19 / 1 | 4 / 0 |
| in Jimmy's car, seed 3000 | 33/40 | **38/40** | 13 / 4 | 6 / 1 |
| job 1 accepted | 35/40 | 38/40 | 13 / 5 | 4 / 2 |
| game opening | 31/40 | 37/40 | 12 / 4 | 4 / 0 |
| all four (seed 1000) | 141/160 | **155/160** | 44 / 10 | 12 / 2 |

Fisher, pooled at seed 1000: deliveries p = 0.005, arrests p = 0.011,
wanted levels started p = 4e-7. From Jimmy's car over both seeds:
arrests 10/80 → 1/80 (p = 0.009), deliveries 68/80 → 78/80 (p = 0.009).
The cost is speed: the median steps to pay from Jimmy's car went from
925 to 980-1,030, from trailing a slow patrol car.

What is left: 3 arrests in 160 + 80 episodes, near the garage
(7415-7480, 6620-6800) and on the leg to Jimmy's car (6838, 7891), all
at wanted 1. The 3 timeouts from the opening finished the walk late
(job accepted at steps 1,594-2,324). Pedestrians were never the cause,
so `read_peds` is not used by any worker yet. A first, buggy version
(the first held step coasted instead of braking) got 78/80 and 2 arrests
from Jimmy's car; it is kept as `police_prefix_s*`.

## Result v2 (2026-12-02, 40 episodes per start, `runs/options/v2/`)

Delivered = drove Jimmy's car into Dulli's garage for the +$20,000
(the episode ends on pay with a job held; see `summarize.py`). Every arm
uses the same protocol: sticky actions 0.1 and 40 episodes per start,
the first 10 of each of 4 env processes. "v1" is the 2026-12-01 manager
re-run that way (`runs/options/v1_sticky/`); random and Dreamer run 5
were re-measured the same way on 2026-12-02
(`runs/options/baselines_sticky/`, issue #10). Intervals are Wilson 95%.

| start | random | Dreamer run 5 | v1 | v2 | v2 95% | v2 median steps to pay | Fisher p v1/v2 |
|---|---|---|---|---|---|---|---|
| route far (846 units) | 1/40 | 13/40 | 39/40 | **40/40** | 91-100% | 306 | 1.00 |
| in Jimmy's car | 0/40 | 0/40 | 31/40 | **35/40** | 74-95% | 925 | 0.38 |
| job 1 accepted | 0/40 | 0/40 | 34/40 | **35/40** | 74-95% | 2,455 | 1.00 |
| game opening | 0/40 | 0/40 | 22/40 | **31/40** | 62-88% | 3,811 | 0.06 |
| all four | 1/160 | 13/160 | 126/160 | **141/160** | | | 0.035 |
| `enter_exit` share | 7.2% | 6.3-6.7% | 0.0-0.5% | 0.0-0.5% | | | |

![delivery rate, all arms](fig3_delivery_rate_v2.png)

Redraw with `delivery_chart.py`. v2 against Dreamer run 5 is p < 1e-10
from every start (Fisher).

**The baselines barely moved under sticky actions**, unlike v1. Dreamer
run 5 from route far: 13/40, was 15/70 without (p = 0.26). From the
opening it still answers a phone (38/40) and gets the +$5,000 for
entering Jimmy's car (33/40, median score 5,270), then leaves it
(in-vehicle time 12%). Random delivered once from route far, at step
3,693. Neither column was pinned low by repeated episodes: all 40
episodes of every arm differ.

**A random walk from the opening ended "paid" once without a job.** On
foot near (6990, 7894) with no phone answered, the score doubled in a
chain: +1,000, then +1,000, +2,000, +4,000, +8,000, +16,000 six steps
apart, and the last step tripped the $15,000 pay rule. On screen it is
pedestrians electrocuted on the railway beside the player (the line at
x ~7000-7130 where #7's on-foot deaths happened). It was never counted as
a delivery (`summarize.delivered` requires a job held), and since #12 the
Dreamer adapter's `end_on_pay` and the manager's pay test don't end the
episode on it either: both use `gta1env.ram.job_paid`, which requires
`no_job == 0`. Of 2,261 recorded `paid` episodes this was the only one
without a job.

`enter_exit` is 0.0-0.5% of actions for the scripted manager. Read the
v1/v2 comparison honestly: only the opening moved by more than noise,
and pooled the gain is modest. The
bigger finding is about v1's numbers. The 6/20 and 11/20 reported on
2026-12-01 were dragged down by byte-identical repeats (deterministic
emulator and manager, 31 possible `noop` counts); with sticky actions the
same code scores 22/40 and 34/40.

What changed in v2, each from a failure cluster in the v1 traces:

- **Road map records moves, not only cells** (`roadmap.py`). Two driven
  cells can have a fence between them; the map now also counts each
  cell-to-neighbour move a car made, and a move never seen costs 25x.
  Thinly driven cells cost more (1 / 8 / 16 by visit count, was 1 / 2 /
  4) and cells at the edge of the driven area cost more (pavements,
  narrow gaps). This removed the stall at (7970, 7525), where v1 squeezed
  through a park path: 11 of v1's 34 failures.
  The v2 map is built from the replay buffers of Dreamer runs 2-5
  (3,884 chunks, 5,094 visited cells); the v1 file is kept beside it as
  `config/roadmap_v1.npz`.
- **A waypoint is skipped only if the straight line to the next one is
  over driven cells** (`clear_line`). Skipping by distance alone cut the
  corner of the park block at (7060, 8700).
- **A reached waypoint is dropped.** A stuck car beside a waypoint
  "passed" it every 4 steps without moving (v1: 800-1,300 `drive_to`
  successes in an episode, 4 timeouts).
- **Garage approach**: slow at (7600, 6840), square up at (7500, 6702),
  then the door. Blocked at the door and more than 0.25 rad off: back out
  14 steps and come in again. The door stays shut for a car at an angle
  (190 steps at 36 degrees off).
- **Heading from the car's own record** while driving. The address
  `0x8002C97E` freezes for 10-30 steps at a time in some cars while the
  car keeps turning; the controller then steers blind.
- **Lift off for sharp turns** (more than 0.9 rad off at more than 9
  units per step), and brake by throttling against the motion.
- **Job 1's booth is pinned** (`--booth` picks another). Each booth is a
  different job; "nearest booth" answered the third one when approached
  from the east.
- **Never `enter_car` at the phones.** For a few steps after a job is
  accepted the arrow still points at the booth; `enter_car` there
  grabbed a passing car, and the manager then drove it nose-first into
  Jimmy's car and pushed it 570 units down the road, arrow and all (8 of
  40 opening episodes in an intermediate build). The manager now tells
  transport from the job's car by the car records.

Tried and not shipped (both stay in the code, off by default):

- **Taking a standing car for long legs on foot** (`--cars 2`): 16/40
  from the opening against 31/40 walking. The phone is reached sooner
  (about 500 steps against about 850), but the borrowed car then stalls on
  the leg to Jimmy's car (some crawl at 2-3 units per step before the
  player dies in them, probably damage), or the record it was picked
  from is stale. Needs a liveness byte for car slots and a damage
  reading before it is worth another try. Under v3 it is 13/40 against
  37/40 walking: most failures answer booth 2-4 instead of job 1's. A
  fix that stopped the borrowed car below booth 1 and walked a lane under
  the other booths' answer zones (2026-12-08, not shipped) made it 15/40
  (p = 0.81 against 13/40). 24 of 40 episodes still never reached
  Jimmy's car; the 25 failures were 17 timeouts, 5 deaths and 3 arrests.
- **Steering round and lifting off for a car ahead** (`avoid=True`):
  35-37/40 from Jimmy's car with it, 37/40 without.

Where v2 still fails (19 of 160):

- **Arrests, 12.** A wanted level starts in ~45% of drives, nearly
  always +10 score at full speed at a handful of fixed spots, e.g.
  (8950, 8090) where the route leaves a pavement into a patrolling
  police car. Most wanted drives still deliver; the arrests are the ones
  that then stall for ~40 steps (the corner at (7040, 8700), the garage
  door). Addressed by the police rule in v3 (see above): 12 → 2.
- **Timeouts, 6**: four from the opening, where a delivery takes a
  median 3,811 of 4,500 steps on foot.
- **One death on foot** on the walk to the phone. The "five identical
  deaths at step 683" in v1 were one traffic event repeated.

## v1 result (2026-12-01, 20 episodes per start, `runs/options/scripted_v1/`)

Superseded by the table above: these were measured without sticky
actions, with repeated episodes. Delivered = drove Jimmy's car into
Dulli's garage for the +$20,000 (the episode ends there, as in Dreamer
run 5). Random and run 5 numbers are from `learning/dreamer-cdp/README.md`.

| start | random | Dreamer run 5 | scripted options | median steps to pay |
|---|---|---|---|---|
| route far (846 units) | 0/40 | 15/70 | **20/20** | 118 |
| in Jimmy's car (~3,400 straight, ~8,700 by road) | 0/40 | 0/40 | **17/20** | 949 |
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
  summarize.py     delivery rate with Wilson interval, failures by place
  delivery_chart.py  the delivery-rate chart, all arms
  snapshot.py      screenshots at chosen steps (what a trace cannot show)
  record.py, metrics_video.py   videos, the second with a live panel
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

**Manager.** On foot: `walk_to` the arrow target (job 1's booth
while the target sits on the phone row) along road waypoints; within 48
units of a target with a job accepted: `enter_car`. In a vehicle: plan
waypoints to the target (or to a per-target approach list, see garage),
`drive_to` each with lookahead 140 and radius 80; the last leg slows
down and is patient. If the final goal is reached in a vehicle and the
arrow stays: `wait` 60 steps, then `exit_car` once, then nose in
patiently. Every `drive_to` or `walk_to` failure replans from the
current position.

**Road map (v1 text below; v2 changes are listed under Result v2).**
`config/roadmap.npz` is gitignored (`*.npz`); rebuild it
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
- **Car records** (found 2026-12-02): 33 slots of 0x23C bytes from
  `0x8001BBA4`; x and y as 16.16 at +0 and +4, heading at +0x84. Slot 3
  is Jimmy's car, slot 7 the car parked 64 units from the spawn point,
  traffic comes and goes in slots 12-21 and 30. A slot keeps its last
  position after its car despawns.
- **The heading at `0x8002C97E` freezes** for 10-30 steps at a time
  while driving; the car record's heading does not.
- **The brake button reverses a stopped car.** Held "until stopped" it
  rolled a car 100 units backwards. Coasting from 20 units per step
  takes 30+ steps to stop; throttle against the motion takes ~6.
- **Each park phone is a different job.** The fourth (east) booth's
  first target is at (864, 14112); see "Probe: jobs 2-4".
- **Ramming the job's car moves the arrow with it.**
- Borrowed cars that strayed to x ~7130 (y 7800-8020) killed the player
  there in 6 episodes: probably the railway line (not checked on screen).

## Next

1. **Learned workers.** `drive_to` done (issue #8): run 3 with the
   police rule as a shield ties v3 (299 vs 297 of 320). Car speeds,
   more patrol car encounters and a per-step following penalty did not
   remove the need for the shield; a curriculum that starts the patrol
   car ahead of us is the untried option. `walk_to` follows the same
   recipe; walking is ~2 units per step, so it is where the opening's
   timeouts are.
2. **Arrests.** Done for the main cause (v3 police rule, 12 → 2 in
   160). The 2-3 left happen at wanted 1 near the garage; `read_peds`
   gives officer positions if a worker should steer clear of them.
3. **Speed on foot.** Car taking needs slot liveness and car damage
   first (see "Tried and not shipped").
4. **Jobs 2-4 before the learned manager** (see "Probe: jobs 2-4"):
   road map of the wider city (job 2's bike fix is done), then job 3
   end to end; job 4 needs cab finding. On job 1 alone a learned
   manager can only re-learn v3's fixed sequence.
5. **Learned manager** on mission reward only, choosing from the menu
   above; the scripted one is the baseline and the demonstration source.
