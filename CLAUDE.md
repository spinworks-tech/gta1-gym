# CLAUDE.md

Working notes for this repo: what the game is, what is known about its
memory, and which mistakes have already been made so they are not made
again. Read `README.md` for setup, `docs/ram-writes.md` for the
probing technique, and `docs/ram-map.md` for every known address with a
screenshot of the state it describes.

## What this project is

The actual 1997 *Grand Theft Auto* (PlayStation) run as a parallel RL
environment, headless, on Linux + CUDA. A pure-`ctypes` libretro frontend
drives the `pcsx_rearmed` core; rewards are read out of PS1 main RAM; PPO
trains on the pixels.

No game data ships with the repo — the user supplies their own disc image
and BIOS. Savestates embed copyrighted game RAM and are gitignored
(`config/boot.state`, `config/boot_states/`, `recordings/`, `media/`).

## The game

Top-down, open-world, Liberty City. The things that matter for RL:

**Missions come from phones.** You start on foot with no objective except
a tutorial line: *"Answer the South Park phones to get jobs."* The South
Park phones are **a row of four booths at y ≈ 8722, x ≈ 7855 / 7919 /
7983 / 8047, all live at game start** (red markers above each); the start
arrow points at them. Standing on one accepts its job (brief in the brief
channel), the markers vanish and the others go quiet. Jobs are not timed
and survive death. Positions are in `config/phones.json`.

The centre-channel message at (6100, 9575) — *"YOU WANT YOUR JOB AT
PIZZA SHED BACK?"* — is a **pager advert, not a phone**: no job starts.
`tools/find_phones.py` detects centre messages, so it finds pagers.

Job 1 (x 7855, "Crazy Jimmy's dumped a car…") has been completed end to
end — see *Mission state* below.

**Score is the HUD dollar figure.** It rises from jobs, and also from
incidental carnage — running people over, explosions, vehicle damage.
Both trained runs so far earned essentially all their score the second
way. Scoring events are rare and enormously skewed: over 128 episodes the
median was 400 and the best 4200, and in that best episode 4000 of the
4200 points arrived inside a 140-step window.

**The yellow objective arrow** points at the current target. It is RGB
(238, 231, 43), luminance 212, and survives the grayscale downscale
easily — +113 median contrast at 128×96, never below +33. It is the
brightest object in the frame. If an agent ignores the objective, that is
not a perception problem.

**Districts** announce themselves with an on-screen banner (Coach,
Jugular, Bulldog, Bus, Stinger, Southwest Park…), readable from RAM.

**`enter_exit` is one toggle button** for both entering and leaving a
vehicle. This matters more than it sounds — see the reward-hacking note
below.

## RAM

PS1 main RAM is 2 MiB, exposed as a **writable** zero-copy numpy view at
`env.ram`. PS1 addresses mirror, so mask with `& 0x001FFFFF` — or just
subtract the `0x80000000` base.

### Known addresses

| what | address | offset | type |
|---|---|---|---|
| `player_x` | `0x8002C96C` | `0x2C96C` | int32, 16.16 fixed point |
| `player_y` | `0x8002C970` | `0x2C970` | int32, 16.16 fixed point |
| `score` | `0x8002C2F0` | `0x2C2F0` | uint32, HUD dollars |
| `lives` | `0x8002C446` | `0x2C446` | uint16; 4 at start, verified 4→3 on death |
| `wanted` | `0x8002C358` | `0x2C358` | byte 0–4; write-verified against the HUD |
| `bonus_mult` | `0x8002C442` | `0x2C442` | uint16; 1 at start |
| `armor` | `0x8002C438` | `0x2C438` | uint16 |
| ammo pistol / mg+rocket / flame | `0x8002C451` / `C452-3` / `C454` | | bytes |
| `cheat_flags` | `0x80026D84` | `0x26D84` | bitmask, see below |
| brief text | `0x800444DC` | `0x444DC` | C string |
| brief on/off | `0x80019FF8` | `0x19FF8` | byte |
| brief kind | `0x8001A00C` | `0x1A00C` | uint32 |
| centre text | `0x800448C8` | `0x448C8` | C string |
| district banner | `0x800443CC` | `0x443CC` | C string |
| `ctrl_mode` | `0x8002C3F0` | `0x2C3F0` | u8; **0 in a vehicle, 2 on foot** |
| status banner | `0x8004431C` | `0x4431C` | C strings: `WASTED!`, `MISSION`+`FAILED!` |

Coordinates are 16.16 fixed point: `world = raw * 1.52587890625e-05`.
Observed play sits around x 5000–9000, y 7000–11000.

**Map blocks are 64 world units** (checked 2026-12-08), on the same axes
with no offset: `block = world // 64`, x 0–255 from the left, y 0–255
from the top. This is the grid PC `mission.ini` files use, `(x,y,z)`
with z 0–5. The evidence is the PARK demo at
projectcerbera.com/gta/1/tutorials/park, which rewrites job 1 on
`nyc.cmp`. Its garage `DOOR` at block (114,104) is Dulli's garage (the
car stops at x ≈ 7393, y 6690–6730, just east of block 114), and its
`PLAYER` at (105,119) is the spawn near (6816, 7643). The site's "128
pixels per cube" is in editor pixels, not RAM units. A PC copy of the
game's `mission.ini` would therefore give phone and job-target
positions directly. Whether the PS1 scripts are identical is unchecked:
verify each position against `target_x/y`.

**The mission scripts are in a database** (2026-12-08). The PC
`MISSION.INI` (from the official installer: unzip it with `7z`, then
`unshield x data1.cab`) goes in `config/mission.ini`, and
`tools/mission_db.py` builds `config/mission.db` from it. Both files are
gitignored, as copyrighted game data. Section 1 is Liberty City. Block
positions convert to the block centre, `64*b + 32`; lines with x or y
above 255 or z above 7 are already world units. Every job 1 arrow target
matches `target_x/y` exactly: Jimmy's car `FUTURECAR 189`, the garage
`DOOR 191`, the no-job phone-row `TARGET 137`, the follow-up phone
`TELEPHONE 72`. So do the spawn and the docks crane. The `arrow_targets`
view lists what each `ARROW`/`ARROWCAR` command points at.
`--fxt config/english.fxt` decodes the brief texts into the `script`
view. Booth jobs start at commands 100, 505, 1000 and 1500, success path
first. Their arrow sequences (world units, pay in brackets; ✓ = matched
in RAM):

| booth | success-path targets |
|---|---|
| 1 | Jimmy's car (10720, 6240) ✓ [5,000] → garage (7328, 6688) ✓ [20,000] → subway phone (7008, 7776) ✓ [2,500, timed] → cab (4960, 13856) [5,000] → pick up Jimmy (8224, 9056) → garage (11104, 5088) [50,000] |
| 2 | bike (3488, 2144) ✓ [5,000] → garage (7072, 544) [15,000] → phone (5216, 3616) [2,500, timed] → drop-off (6720, 2624) [50,000, timed] |
| 3 | truck (10208, 8544) ✓ [5,000] → bomb drop (11744, 2272) ✓ → Tommy (7328, 2800) [50,000] → follow the lawyer (7584, 2656) and kill five men near (6080, 1700) [50,000] |
| 4 | two cabs to the crane (864, 14112) ✓ [20,000] → phone (544, 11488) [2,500, timed] → kill a man near (2900, 2390) [50,000] |

From command 2000 come taxi-driver jobs ("I got a new job for ya… otherwise
get the hell outta my car"); what triggers them is not yet read (Skye: (12948, 8096) → hotel
(13536, 12128) → (10336, 16224) → hotel [40,000]; then two men near
(4540, 13088) → garage (3808, 15776) [30,000]).

The map lives in `config/ram_map.json`; text addresses are in
`gta1env/text.py`.

### Mission state

| what | address | notes |
|---|---|---|
| `ctrl_x`, `ctrl_y` | `0x8002C304/08` int32 | position of whatever the player controls; keeps updating in cars |
| `heading` | `0x8002C97E` u16 | 1024 per turn, 0 south, 256 east, 512 north; write-verified on foot, follows the car when driving |
| `target_x`, `target_y` | `0x800442E0/E4` int32 16.16 | where the yellow arrow points; read-only |
| `mission_stage` | `0x8001A000` u8 | phase byte, **not monotonic** (see below) |
| `no_job` | `0x8001A068` u8 | 1 before the first job, then 0 for good: still 0 after delivery and after `MISSION FAILED!` |
| ~~`jobs_done`~~ | `0x8002C44D` u8 | **not a job counter**: flips 1/255 with the controller input from the first step (renamed `unk_2C44D`). No completion counter is known; job pay arriving as score is the completion signal |
| job brief text | `0x80027FD6` | C string of the current job's brief |

Job 1 played end to end (savestates in `config/mission_states/`,
gitignored):

| event | `mission_stage` | score |
|---|---|---|
| start | 4 | 0 |
| accept at phone (7855, 8722) | 3 | 0 |
| enter Jimmy's car at (10726, 6237) | 2 | +5000 |
| drive it into Dulli's garage, east face of the block at (7396, 6697), front-first heading west | 3 | **+20000** |
| timed follow-up ("talk to Jimmy at the South West Park subway") expires after ~600 steps | 2 | — |

The follow-up countdown shows on the HUD from about step 240.
`mission_timer_hud` (`0x80044A80`, u16 seconds) is only a **display copy**:
writing it doesn't change when the job fails. The value the game checks
is a mission-script register at `0x800354E6`, and its meaning changes
from job to job. A completed job shows no banner; a failed one writes
`MISSION FAILED!` to the status banner.

After that, three park phones are live: the finished job's phone is gone.
**Job pay arrives as score**, so the existing score term already rewards
finishing a job. A pay test is a big one-step jump **while a job is held**
(`gta1env.ram.job_paid`, issue #12): pedestrians electrocuted on the
railway near (6990, 7894) paid a doubling chain up to +16,000 in one step
with no job. `mission_stage` and the job brief do not change on the
paying step, so they can't confirm a delivery.

**`player_x/y` freeze while in a vehicle.** They are the on-foot
position; `ctrl_x/y` follow the car. The movement rewards in runs 1–2
read `player_x/y` — check this against the `enter_exit` exploit before
the next run. `ctrl_mode` tells you which case applies.

**Death vs. arrest.** Death: `lives` −1, status banner `WASTED!`, respawn
at a hospital. Arrest ("BUSTED!"): `lives` **unchanged**, wanted → 0, ammo
cleared, teleport to a police station, brief `"Criminal Record …"`. No
byte was found that is set only during an arrest. Only the position-jump
fallback (`respawn_distance`) catches arrests today. Writing `wanted`
doesn't bring police on its own; held at 4, it gets carjackers arrested.

### Moving a car (diagnostics only)

The car's authoritative position is in its object record, not the copies
next to it. For job 1's car: x `0x8001C258`, y `0x8001C25C` (16.16); writing
both relocates it. The heading copies (`0x8001C2DC` and six others, 1024
per turn, 256 = east, 512 = north) are read-only; to face a direction,
drive a circle and stop when the heading reads right. Placement inside a
building is refused (the car snaps back). The garage door message
("Wait for the garage door to open…") fires near (7560–7600, 6738).

### Car records (found 2026-12-02)

33 slots of 0x23C bytes from `0x8001BBA4`: x and y (16.16) at +0 / +4,
heading (1024 per turn) at +0x84. Slot 3 is Jimmy's car (hence
`0x8001C258`), slot 7 the car parked 64 units from the spawn point at
(6816, 7643); traffic was seen in slots 12-21 and 30. A slot keeps its
last position after its car despawns, and no liveness byte is known.
`learning/options/options.py: read_cars`.

**Police cars** have sprite `0x49` at car `+0xCC` (a copy of the model
record that `+0xD4` points to). Slots 22-32 held all 11 of them in every
state looked at. Most are parked at the map edge; one, usually slot 30,
patrols the job 1 route.

### People (found 2026-12-02, issue #6)

50 records of 0xA8 bytes from `0x8002C6C8`: x/y 16.16 at +4/+8, z at
+0xC (`0x00FEFFFF` = sitting in a car), heading +0x16, id u16 +0x18,
target id +0x1E. **The player is slot 4**, so `player_x` is slot 4's x.
Slots 0-3 hold car occupants and officers. **Officers have id ≥ 0xE0**
(0xE6, 0xE8 seen); car occupants 0xC0-0xDF; the player 0xCF. As with
cars, there is no liveness byte. Details: `docs/ram-map.md`. Readers:
`learning/options/options.py` `read_peds`, `is_police`.

**Use the record's heading when driving.** `heading` (`0x8002C97E`)
freezes for 10-30 steps at a time in a car while the car keeps turning.

### The objective arrow's target

`target_x/y` at `0x800442E0/E4` is the point the yellow arrow points at.
Found by searching RAM for the arrow-triangulated targets of two job
states at once; only this pair matched both. It agrees with triangulation
in five states:

| state | target |
|---|---|
| no job | (7935, 8736) — the middle of the phone row; within ~200 units it cycles through the four booths every ~10 steps |
| job 1 accepted | (10720, 6240) — Jimmy's car |
| in Jimmy's car | (7328, 6688) — Dulli's garage |
| follow-up offered | (7008, 7776) — the South West Park subway phone (triangulated 7014, 7756) |
| follow-up failed | (7935, 8736) — back to the phones |

It is rewritten every frame, so writing it does nothing. Distance from
`ctrl_x/y` to `target_x/y` is a dense objective signal: a shaping term on
its *decrease* rewards heading wherever the game currently wants you.
Watch out for the usual exploits, e.g. a target that jumps (stage changes)
should not pay the jump.

### Driving and walking mechanics (measured 2026-12-01)

- **A forward press straight after a reverse press is ignored** for as
  long as it is held: reverse 15 steps, hold forward 30, speed stays 0.
  One step with neither held (or brake) re-arms it. Any controller or
  action set that goes back -> forward must release in between
  (`learning/options/options.py` inserts a coast step).
- `heading`: `turn_left` raises it, `turn_right` lowers it; a car only
  turns while moving (10-25 units per step at speed, 5-10 reversing);
  on foot 48-96 per step. Walking is ~2 units per step, so the opening's
  phone is 600-850 steps away and Jimmy's car ~1,300 more.
- Brake (r2) stops no faster than coasting, and held on a stopped car
  it reverses it. Coasting from 20 units per step takes 30+ steps to
  stop; throttle against the motion ~6.
- Position updates are uneven (15, 31, 16 units on successive steps at
  steady speed): average speed over 3 steps.
- Each park phone is a different job; job 1 is the west booth. First
  targets: booth 2 a bike at (3488, 2144), booth 3 a truck at (10208,
  8544), booth 4 the docks crane at (864, 14112), over water.
- Ramming the job's car moves it, and the arrow follows it.
- For a few steps after a job is accepted the arrow still points at the
  booth; pressing `enter_exit` there gets into any car standing by.
- Jimmy's car has another car parked against its tail; reversing out
  shoves it along. A forward-first three-point turn gets out.
- The arrow leaves Jimmy's car ~25 steps after entering it; until then
  `target_x/y` is the car itself.
- The garage door opens ~80 steps after a car stops at it (x ~7393,
  y 6690-6730); arriving at y 6665 or 6760 wedges on the frame.
- Walking into a stopped car (it honks and waits) pins the player.
- Rows y 7424-7456 (x 7392-7744) are a wall: the stall point of Dreamer
  run 3's best episode (862 units) and of the first scripted drives. The
  city map says why: the road is block row 114 (y 7296-7360), row 116
  (y 7424-7488) is the sunken railway trench, and rows 115/117 are
  pavement. The way round is east via x ~8000.
- **The railway is field cubes in the city map**, told apart from grass
  only by `type_map_ext` bit 7: at x 7104-7168 it runs at street level from y ~7552 and sunken
  from y 7936. Its track is live; walks along it die at (7160, 7920).

### Still unknown

A job-completion counter (`0x8002C44D` was ruled out, see above). A
byte that is set only during an arrest. A liveness byte for car and ped
slots.

### RAM is writable, and that is a research tool

Writing `player_x`/`player_y` genuinely relocates the player — the scene
changes and the player walks on from the new position. This is how
`tools/find_phones.py` located the first phone at **(6100, 9575)** (zone
x 6000–6200, y 9450–9700) after RAM scanning failed outright: 88,499
constant int32 pairs survive a plausible-coordinate filter.

Use it for diagnostics and for generating start states, **not during
training** — teleporting breaks position continuity, which both the
distance reward and the death heuristic depend on. Full method and
pitfalls: `docs/ram-writes.md`.

## Environment conventions

- **Episode**: starts from a savestate; `terminated` on inferred death,
  `truncated` at `episode_steps` (default 4500). Frameskip 4, so one
  agent step is 4 emulated frames and 4500 steps ≈ 5 minutes of game time.
- **Observation**: grayscale, 4-frame stack. Default 84×84; **128×96 is
  the better choice** — 4:3 so the aspect ratio is not squashed, and 1.7×
  the pixels costs only 13% throughput.
- **Actions**: 14 discrete combinations; index 12 is `enter_exit`.
- **Determinism**: the core is deterministic, all threading disabled.
  Exploration diversity comes from `noop_max` and `sticky_prob`, not the
  emulator.
- **One core per process.** libretro cores hold global state, so N envs
  means N processes (`SubprocVecEnv`), never N objects.

## Hard-won lessons — do not rediscover these

**The death-by-teleport check fired on every long drive.** It read
`player_x/y`, which freeze in a vehicle, so getting out after driving more
than 1500 units snapped them past the threshold: measured 1885 units after
616 steps from `job1_in_car`, episode ended with the death penalty, lives
still 4. Runs 1 and 2 trained under this. Fixed 2026-11-28: the jump test
reads `ctrl_x/y` (test in `tests/test_pipeline.py`).

**Every movement reward so far has been hacked.** Run 1 wedged against
the waterfront and vibrated in place, earning 746 units of "travel" for 15
of net displacement. Run 2 learned to spam `enter_exit`: 34.7% of its
actions, earning 46% of its credited distance at 3.53 units per press
versus 2.48 for actually driving — toggling in and out of a vehicle
teleports the sprite and the shaper pays for it. Before trusting any score
improvement, check the action histogram and per-action distance
attribution.

**Shaping toward the arrow target was hacked too (Dreamer run 1).** The
target is a function of the player's own state: sitting in Jimmy's car the
arrow points at the car itself, and after getting out it flips car <->
garage. Shaping measured against the current goal paid for every unit
driven and for each flip; the policy hopped, got out, got in, repeated
(shaping 302 against an honest ceiling of 145). True potential shaping
fails differently: getting out beside the car jumps phi to ~0. What works:
pay only a new closest approach per distinct goal per episode. Write-up
with charts: `learning/dreamer-cdp/run1/`. **Always compare per-episode
shaping against its geometric ceiling.**

**Annealing a hackable reward to zero does not unlearn it.** The
behaviour persists as a local optimum because nothing penalises it
afterwards. Prefer not shipping a hackable term to annealing one.

**At ~0.002 per-step reward, `ent-coef` is a dominant term, not a
regulariser.** `--ent-coef 0.02` pinned the policy at 93% of uniform and
it learned nothing in 2.5M steps. 0.01 is near the ceiling.

**Score is heavy-tailed; never compare means over few episodes.** One
episode in 40 scored 30× the median. An 8-episode eval reported policy
931 vs random 587; a 40-episode eval of the same checkpoint reported the
reverse. Use medians and quartiles, and at least ~40 episodes per arm.

**Seed the action sampler.** `agent.act()` samples; unseeded, two
evaluations of one checkpoint disagree on which arm won.

**`best.pt` is unreliable on annealed runs.** Selection ranks on the
shaped return, which annealing makes non-stationary, so it freezes early
and never updates. It should rank on `episodic_score`. Still unfixed.

**Beware state leaking between probes.** When sweeping the game for
anything, reset between probes and calibrate settle time against a
known-positive point. Both traps produced confidently wrong answers here
— details in `docs/ram-writes.md`.

## Where things are

```
gta1env/      env.py (Gym env), ram.py (reward shaper), text.py,
              vec.py (SubprocVecEnv), libretro.py (ctypes frontend)
train_ppo.py  PPO (CleanRL-style); train_jepa.py is the model-based path
tools/        drive.py, ram_scan.py, bench.py, eval_policy.py,
              record_policy.py, find_phones.py, play.py, replay.py
learning/     one folder per run that was actually executed, with its
              config, result and failure modes
learning/options/  options with RAM termination + scripted manager
              (options.py, roadmap.py, manager.py, run_scripted.py)
config/nyc_grid.npz  the city map from nyc.cmp (tools/map_grid.py),
              the planner behind run_scripted.py --grid
config/roadmap.npz  32-unit grid of in-vehicle positions from the Dreamer
              replay buffers; A* waypoints for the manager
docs/         ram-writes.md
tests/        test_pipeline.py — run with .venv/bin/python (no pytest)
```

`TODO.md` is local-only and gitignored. The README is for public users —
keep internal deliberation out of it.

## Current state

Run 2 finished: 10M steps, score median 500 vs random's 300 (1.67×,
p=0.001), but a third of its actions are the `enter_exit` exploit and it
has never started a mission. Written up in `learning/run2/`.

Dreamer-CDP run 1 (2026-11-29, `learning/dreamer-cdp/run1/`): first agent
to start a mission. From the opening it answers a phone 46/46 and gets into
Jimmy's car in 41/46 (median score 5,265 vs random 200), but never delivers
and hacked the arrow-target shaping. Run 2 (progress-only shaping) fixed
the hack but got out of the car at once. Run 3 added start states near the
garage: first deliveries (39/41 from 250 units, 31/40 from 850; random 4
and 0), still none from Jimmy's car. Run 4's mid-route starts never
delivered, and `enter_exit` came back (5-11% of actions). Run 5
(`end_on_pay`: the episode ends at job pay) did not fix it: `enter_exit`
~6%, far start 15/70. Details per run in `learning/dreamer-cdp/README.md`.

**Options, scripted manager v1 (2026-12-01, `learning/options/`):**
first end-to-end deliveries with no training. `walk_to` / `enter_car` /
`drive_to` / `exit_car` with RAM termination, `enter_exit` masked inside
`drive_to`, scripted workers, a scripted manager that follows the arrow
over A* road waypoints. Delivered 20/20 from route far, 17/20 from
Jimmy's car, 11/20 from job accepted, 6/20 from the opening (random and
run 5: 0 from all but route far); `enter_exit` 0.0-0.4% of actions.
Opening failures are time (median delivery at step 3,787 of 4,500, on
foot ~2 units/step); accepted failures are arrests/deaths while driving.
Episodes are near-deterministic (diversity only from `noop_max`), so 20
episodes are fewer than they look.

**Scripted manager v2 (2026-12-02):** 40 episodes per start with sticky
actions (`--sticky 0.1`; without them episodes repeat byte for byte and
v1's 6/20 and 11/20 were misleadingly low). v1 re-run that way: far
39/40, in car 31/40, accepted 34/40, opening 22/40. v2: 40/40, 35/40,
35/40, 31/40 (pooled 126 -> 141 of 160, p=0.035; only the opening moved
clearly). Changes: road map records driven moves and penalises edge and
thinly driven cells, line-of-sight before skipping a waypoint, squared
garage approach, heading from the car record, job-1 booth pinned. Tried
and off by default: taking a standing car for the walk (16/40 from the
opening) and steering round traffic (no effect). Remaining failures are
mostly arrests: a wanted level starts in ~45% of drives. Evaluate any
options change with `learning/options/summarize.py` on 40 sticky episodes.

**Police rule, scripted manager v3 (2026-12-02, issue #6):** every logged wanted level on the
scripted route started with rear-ending the slow patrol car, never a
pedestrian. The police rule (`drive_to` follows a police car ahead
instead of passing it) took the four starts at seed 1000 from 141/160 to 155/160
(p = 0.005). Arrests went 12 → 2, and wanted levels started 44 → 10.
From Jimmy's car over two seeds: 68/80 → 78/80. It is **on by default**
(v3); `run_scripted.py --no-police` gives v2. Details in
`learning/options/README.md`.

**Learned drive_to (2026-12-03, issue #8):** PPO on RAM features
(goal in the car's frame, speed, nearby cars with a police flag, a road-map
patch), 5M steps, trained on road routes handed out leg by leg like the
manager does. On those routes it beats the scripted worker (7.8 vs 6.4
destinations per 1k steps, same wanted rate). In the job it rear-ends the
patrol car (279/320 vs v3's 297/320, p = 0.025) because it does not see car
speeds. With v3's police rule as a shield (`run_scripted.py --worker ...
--shield`) it ties v3: 288/320 (p = 0.26), wanted in 21 episodes against 25.
More route time on the patrol car and a 3× wanted penalty made it worse
(run 2). Details in `learning/options/README.md`.
Runs 3-5 (2026-12-14) added the other cars' velocities to the
observation (`CarTracker`, 148 features; old checkpoints still load with
140). **Run 3 + shield is the worker to use: 299/320, wanted in 20
episodes (v3: 297, 25).** Without the shield it still rear-ends the
patrol car at three times its speed: 84 of 90 wanted onsets, traced.
More job-route training (run 4) and a per-step penalty for closing on a
police car (run 5, `--follow-penalty`) both got wanted more often. That
penalty came to only ~0.6 reward per 1k steps against ~51 of progress
reward: training rarely puts the worker behind a patrol car. Fix the exposure (e.g. relocate the patrol
car ahead of us at the start), not the reward.

**Jobs 2-4 probed (2026-12-08):** none can be finished with what
exists now. All their targets lie off the road map (it covers x
6,464-12,160, y 4,544-9,152). Job 2's bike trips job 1's "get out at
the target" rule, job 3 needs a drive to (11744, 2272) and then a bomb,
and job 4's arrow points at the drop-off, not the cabs. Details:
`learning/options/README.md` "Probe: jobs 2-4".

**City map planner (2026-12-08):** `tools/map_grid.py` decodes the PC
`NYC.CMP` (gitignored `config/nyc.cmp` -> `config/nyc_grid.npz`), and
`run_scripted.py --grid` plans on it: road-first for driving, pavement
then road then field (never below ground) on foot. Job 1, 40 sticky
episodes x 4 starts x seeds 1000/3000: 304/320 vs v3's 295/320 (p =
0.20), opening 71/80 vs 61/80 (p = 0.06), and 20-47% fewer steps at
every start. It covers the whole city, so jobs 2-4 are plannable.
Details: `learning/options/README.md` "Result: city map planner".
Jobs 2-3 on it: job 2 delivers 8/8 from the bike to Diego's; job 3's
bomb truck (drive slowly, run when it arms) blows the precinct in 4/8
from the truck, then the wanted level ends the run before Tommy. Railway
cubes carry `type_map_ext` bit 7 and are never planned over. Details:
`learning/options/README.md` "Jobs 2-3 on the city map".
Job 2 from the opening (2026-12-09, `--cars 3`, judged on 9,000-step
episodes since jobs are untimed): 13/32 delivered with a borrowed car
for the drive to the bike; job 1 unchanged at 304/320. The bridge at
y ~2960 jams with stopped trucks, a job's own vehicle (job 3's bomb
truck at (10208, 8544)) must never be borrowed, and the bike throws its
rider under the railway at (3250, 1600). Over five seeds (2026-12-10)
it delivers 39/80 (ramps are now entered at their ends only: walking
onto the bridge ramp's side left players under the deck; a borrowed car
crawling with the throttle held pulls out, where it used to push a
tanker along the bridge until it burnt): one seed ranges from 3/16 to 9/16, so compare job 2
changes on five seeds, not two. A borrowed car must reach its goal
slowly: getting out at speed slid it into the parked bikes and set job 2's bike
alight. Details:
`learning/options/README.md` "Job 2 from the opening with a borrowed car".

**Manager menu (2026-12-17, issue #9 step 1):** `learning/options/menu.py`
lets a policy pick from a masked list (walk, enter, take1-3, drive,
drive_slow, pull_out, exit, wait); `run_scripted.py --menu scripted` plays
the same 400 episodes as without it. `--menu random` delivers job 2 in
9/80 against the scripted 39/80 (p < 0.0001). Earlier counts of 25 and 12
included job 1 and taxi jobs (a borrowed taxi offers its own). Count and
reward only the intended job (`wrong_job` in stats.jsonl; pay must land at
the job's garage). `try_choices.py` forks episodes
at a choice to compare items from the same state; the core maps PS1 RAM as
shared memory, so a fork's RAM must be restored in the parent.

**Choice test (2026-12-17):** of 136 job 2 choices tried from the same
state, two have a much better item (2-4/24 -> 20-23/24), both at the bike's
pick-up, and no fixed rule covers them. Riding the bike slowly
delivers 158/320 against 127/320 on new seeds 30000-44000 (p = 0.02) and is
now the default; `--no-slow-bike` gives the old manager, which every earlier
job 2 number (39/80 included) comes from.

**Walk fix (2026-12-18):** replaying the two moments showed a stopped car
pinning a walking player. That was 10% of all job 2 time and most timeouts.
`walk_to` now squares off and goes further round, twice to a side (the old
short sidestep alternated sides and undid itself); before a job is held it
keeps the short one, or it answers the neighbouring booth.
`--no-walk-fix` gives the old walk. **The job 2 baseline is 92/160 (58%) on
seeds 50000-54000; a learned manager needs ~110/160 on new seeds.**

**Next** (GitHub discussion #3; plan in TODO.md): learned workers behind
the same masks and terminations (short-leg `drive_to` on road-map goals),
then a learned manager on mission reward only; the scripted manager is
the baseline and the demonstration source. Use 2-3 seeds per comparison:
single-seed runs 3-5 could not separate changes from variance.

**Do not tune the PPO reward function (`gta1env/ram.py`) further.** The
objective loop now lives in the Dreamer adapter, `learning/dreamer-cdp/
embodied/envs/gta1.py`.
