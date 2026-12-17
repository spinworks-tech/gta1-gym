# Dreamer-CDP on GTA1

Model-based RL with a reconstruction-free world model: DreamerV3 with
pixel reconstruction replaced by JEPA-style prediction of the next
continuous deterministic embedding (CDP). Chosen over this repo's own
`train_jepa.py` flywheel because it keeps Dreamer's online loop, where the
policy collects its own data and reward/value losses shape the latent from
the start, and because it is published and matched DreamerV3 on Crafter,
an open-world top-down game (Hauri & Zenke, arXiv 2603.07083).

Written for: whoever picks this approach up next.

## Provenance

Vendored from https://github.com/fmi-basel/Dreamer-CDP at commit
`a851fa3` (2026-03-24): `dreamerv3/`, `embodied/`, `LICENSE` (kept),
upstream readme as `UPSTREAM_README.md`. Our changes:

- `dreamerv3/rssm.py` `calculate_encoder_output_dim`: upstream bug fixed.
  It sizes the CDP predictor's output but ignored the size presets,
  dropped the vector part whenever an image was present, and assumed
  square images. Any image + vector run (ours) crashed with a shape
  mismatch. Now mirrors the encoder's own forward pass.
- `dreamerv3/configs.yaml`: `wandb` removed from the default logger
  outputs (it needs an account and sends run data off-machine); logs are
  local `jsonl` + `scope`.
- `requirements.txt`: `nvidia-cudnn-cu12==9.5.1.17` pinned. The 9.28
  that pip resolves fails every convolution on Pascal (cuDNN status
  5003, even a 2x3x16x16 conv); 9.5.1 is what torch 2.6 uses here.

Reconstruction-free as published: the image decoder still trains, but
`dec_grad: False` stops its gradient at the latent, so it is only a
visual probe. It can be switched off for speed.

Runs in its own venv (`learning/dreamer-cdp/.venv`, Python 3.11, JAX
0.4.33 + CUDA 12) so JAX's CUDA libraries cannot clash with the main
PyTorch venv.

## Design: give the agent the state we already know

The image is kept, but everything RAM and the disc already tell us goes in
as an extra vector observation, which DreamerV3 encodes with an MLP and
fuses with the CNN embedding (no architecture change). Addresses are in
`config/ram_map.json`; evidence in `docs/ram-map.md`.

| key | source |
|---|---|
| position, velocity | `ctrl_x/y` (follows the car; `player_x/y` freeze in vehicles) and its step difference |
| in vehicle | `ctrl_mode` `0x8002C3F0`: 0 in a vehicle, 2 on foot |
| heading | `heading` `0x8002C97E` (1024 per turn, follows the car), as cos/sin, plus the goal direction *relative to the heading* (controls are tank-style) |
| objective vector | `target_x/y` `0x800442E0/E4` (the arrow's target, 16.16) minus `ctrl_x/y`: direction + log distance |
| score delta, lives, wanted | `score`, `lives`, `wanted` |
| mission | `mission_stage`, `no_job`, `mission_timer_hud` (seconds left, 0 = none) |
| message id, on, kind | `gta1env/text.py`: id embedded over the fixed string table |

The arrow target replaces both the yellow-pixel detector and the
hard-coded phone vector: it follows the objective through every job phase
(phone row, car, garage, follow-up phone).

Reward, from RAM, chosen to be unhackable by the moves that broke runs 1
and 2:

- potential-based shaping on distance from `ctrl` to the goal, with both
  endpoints of each step measured against the *current* goal. So a new
  objective pays nothing, and any closed loop through the same positions
  nets exactly zero: vibrating, circling and `enter_exit` toggling all
  earn 0. Nothing is gated on `ctrl_mode`: skipping the enter/exit snap
  would make "exit lands you slightly farther away, walk back" farmable,
- **except while `no_job == 1`**: within ~200 units of the phone row the
  RAM target cycles through the four booths every ~10 steps (jumps up to
  192 units the agent did not cause). There the goal is fixed instead to
  the centre of the nearest booth's accept zone (32x32, south-west of the
  corner `config/phones.json` lists), so the potential cannot move on its
  own,
- score delta (job pay arrives as score: +5000 entering Jimmy's car,
  +20000 on delivery; completion shows no banner and no known RAM counter),
- `mission_failed_penalty` on the `"MISSION FAILED!"` status banner,
- scales: shaping 2e-2 per unit, score 1e-2 per dollar. Dreamer's reward
  head has its first non-zero bin at ~0.17 and its return normaliser does
  not scale up returns below 1; at 1e-3 a whole random episode returned
  < 1. Now walking to the phones pays ~30 and job 1 pays 50 + 200,
- death (lives −1) and arrest (position jump with lives unchanged, brief
  `"Criminal Record …"`) both end the episode. Arrest is a `ctrl_x/y`
  jump ≥ 1500 with lives unchanged (police stations were ≥ 4,600 units
  from the arrest point).

Start states (`env.gta1.starts`, `path:weight`): 35% `config/boot.state`,
15% the policy-made `config/boot_states/`, 25% each `job1_accepted` and
`job1_in_car`, so the later legs of job 1 get practice before the first
is solved. Evaluate on `config/boot.state` alone. Each env writes one line
per episode to `logdir/env<i>/stats.jsonl` (start, return, game score,
whether a phone was answered, end reason, `enter_exit` fraction), so
results can be compared by median and per start state.

**Bug found in `gta1env`'s own death check** (now fixed there). It read
`player_x/y`, which freeze in a vehicle: drive 616 steps from
`job1_in_car.state`, get out, and the position jumps 1885 in one step, so
the episode ended with the death penalty while `lives` stayed 4. Every PPO
run so far trained under this. The adapter keeps its own check on
`ctrl_x/y` so that deaths and arrests are logged separately.

## Plan

1. **Feasibility.** JAX on the GTX 1050 Ti (Pascal, 4 GB). If it does not
   run or is too slow, train on Modal; the local GPU stays for smoke tests.
2. **Env adapter** `embodied/envs/gta1.py` wrapping `GTA1Env`, registered
   in `dreamerv3/main.py:make_env` as `gta1_*`.
3. **State-only run** (vector obs, no image): the cheapest test of whether
   the objective loop works at all.
4. **Image + state**, then **image only**, to see how much the state
   carries.

## Measured on the GTX 1050 Ti (2026-11-28)

JAX 0.4.33 sees the GPU (about 2 TFLOP/s fp32 on a matmul). Smoke run on
the built-in dummy env, `size12m`, 64x64 images, batch 8 x 32 (the
default 16 x 64 has not been tried since the cuDNN fix):

| | value |
|---|---|
| trained frames/s | ~620 |
| env steps/s at `train_ratio 32` | ~19 |
| 1M env steps at `train_ratio 32` | ~15 h |
| 1M env steps at `train_ratio 512` (paper's Crafter setting) | ~10 days |

So the local GPU is fine for smoke tests and short state-only runs;
paper-scale runs go to Modal. The emulator (~70 steps/s per core) is not
the bottleneck either way.

## Status

- [x] vendored at `a851fa3`
- [x] JAX GPU check: runs, numbers above
- [x] env adapter: `embodied/envs/gta1.py`, tasks `gta1_state`,
  `gta1_image`, `gta1_both`; config preset `--configs gta1`
- [x] smoke run, `gta1_state` (2026-11-28): `--configs gta1 --run.envs 2
  --batch_size 8 --batch_length 32`, 4000 env steps, exit 0. ~35 env
  steps/s at `train_ratio 32` (so 1M steps ≈ 8 h locally), ~1100 trained
  frames/s. Decoder probe losses falling as the model learns the vector
  obs: `state` 11.2 → 1.0, `message` 6.0 → 1.2, `stage` 2.0 → 0.24. No
  episode finished yet (4500-step episodes), so no score.
- [x] pre-run review (2026-11-28), measured; fixed in the adapter/config:
  - goal was each booth's corner, not its 32x32 accept zone; now the
    zone centre (6 units short of the old goal from north or east did
    nothing, now accepts);
  - `0x8002C44D` (was `jobs_done`) is not a job counter: it flips 1/255
    with the controller input. Removed from the obs and renamed
    `unk_2C44D` in the RAM map; `log/job_accepted` (`1 - no_job`)
    replaces it;
  - `run.debug: True` (upstream default) builds all envs in one process,
    which libretro cannot do; the 2-env smoke run above was made that way
    and its numbers are not trustworthy. `--configs gta1` now sets
    `debug: False` and `float32`;
  - rerun with 4 envs, batch 16 x 64, 300-step episodes: no OOM on 4 GB,
    24 episodes, ~47 env steps/s (1M steps ≈ 6 h), float32 6% faster.
  - random play through the adapter, 6 x 4500 steps: shaping sum equals
    the potential change exactly in every episode; largest one-step move
    58 units (arrest threshold 1500); no deaths; nobody reached a phone
    (closest 784 units); |reward| p90 0.004 per step.
- [x] review follow-ups (2026-11-28): reward scales 20x / 10x; heading
  found (`0x8002C97E`, write-verified) and in the obs, now 20 dims;
  weighted start states; per-episode `stats.jsonl`; `gta1env` death
  check fixed with a test; `jobs_done` docs corrected.
- [x] run 1, `gta1_state`, 1M env steps, seed 0 (2026-11-29, ~5.7 h).
  See *Run 1* below. Policy answers the phone and reaches Jimmy's car;
  never delivers; farmed the shaping.
- [x] shaping replaced by progress-only shaping (below); not yet trained
- [x] run 2, `gta1_state`, progress shaping (2026-11-30, see *Run 2*)

## Run 1 (2026-11-29): `gta1_state`, 1M env steps

Full write-up with charts: [run1/README.md](run1/README.md).

From the game's opening the policy answers a phone in 46/46 episodes and
gets into Jimmy's car (+$5,000) in 41: median score 5,265 vs random 200,
p = 5e-15. It never delivers. It hacked the shaping (median 233 per episode
against an honest ceiling of 176) by driving with itself as the goal and by
get-out/get-in flips between the car and the garage. Fixed with
progress-only shaping; run 2 trains with it.

## Run 2 (2026-11-30): progress-only shaping, 1M env steps

`runs/dreamer_cdp/gta1_state_run2_progress/` (gitignored). Same setup as
run 1 except the shaping.

| start | arm | n | game score q1 / median / q3 | p | shaping median (ceiling) |
|---|---|---|---|---|---|
| game opening | random | 40 | 100 / 200 / 400 | | |
| | policy | 41 | 5,000 / **5,000** / 5,100 | 3e-14 | 106.4 (176) |
| job 1 accepted | random | 40 | 200 / 290 / 400 | | |
| | policy | 42 | 5,000 / **5,000** / 5,100 | 4e-14 | 77.5 (145) |
| in Jimmy's car | random | 40 | 0 / 100 / 200 | | |
| | policy | 40 | 0 / **0** / 0 | 2e-9 (worse) | 0.6 (68) |

**The hack is gone**: shaping per episode equals the honest legs exactly
(phone 31 + car 77 = 106 from the opening; 77 from `job1_accepted`).
Answers the phone 41/41, gets into the car 40/41; deaths fell from 11-13
to 0-2 per arm, arrests from 11 to 0.

**New failure: it gets out of the car at once.** A trace from
`job1_in_car` shows `enter_exit` on step 2, then 998 steps on foot beside
the car. In-vehicle time is 0.1-0.4% of steps. It learned "press
`enter_exit` next to Jimmy's car" (worth +5000 the first time) and fires
it from inside too; once out nothing pays, so it never learns to drive.
The delivery (+20000) never happened in 239 training episodes, and random
driving gains only ~2 shaping per episode toward a garage 3,400 units away
(about 8,700 by road): the reward for driving is too hard to find.

## Run 3 (2026-11-30): route start states, 1M env steps

`runs/dreamer_cdp/gta1_state_run3_route/` (gitignored). Same as run 2
plus three start states with Jimmy's car already on the road east of the
garage, facing roughly west, 248 / 547 / 846 units out (`job1_route_near`
/ `_mid` / `_far`, 25% of training episodes). Exploration unchanged.

| start | arm | n | game score q1 / median / q3 | p | delivered |
|---|---|---|---|---|---|
| game opening | random | 40 | 100 / 200 / 400 | | 0 |
| | policy | 41 | 5,010 / **5,100** / 5,210 | 8e-14 | 0 |
| job 1 accepted | random | 40 | 200 / 290 / 400 | | 0 |
| | policy | 42 | 5,000 / **5,105** / 5,250 | 1e-13 | 0 |
| in Jimmy's car | random | 40 | 0 / 100 / 200 | | 0 |
| | policy | 40 | 0 / **15** / 110 | 0.62 | 0 |
| route far (846) | random | 40 | 100 / 100 / 200 | | 0 |
| | policy | 40 | 20,000 / **20,100** / 20,110 | 6e-7 | **31** |
| route near (248) | random | 40 | 100 / 455 / 710 | | 4 |
| | policy | 41 | 20,100 / **20,100** / 20,150 | 2e-9 | **39** |

**First deliveries.** From the route starts it drives into Dulli's garage
for the +$20,000 in 39/41 (near) and 31/40 (far) episodes; random play
manages 4/40 and 0/40. The opening and `job1_accepted` are unchanged from
run 2 (phone 41/41, car in most episodes), so the extra start states cost
nothing there.

**It stays in the car now.** From `job1_in_car` the median in-vehicle
share went from 0.1-0.4% (run 2) to 97%, and shaping from 0.6 to 25.6 of
an honest 68: it drives about 1,300 units toward the garage, then stalls.
A traced episode (the best in shaping, 54) drives from 3,427 to about
2,000 units in 250 steps, then wanders for 3,300 steps around
(8300-9000, 7900-8300), where the road turns west, before finding the
way to 862 units, the edge of the region `route_far` taught. Score in that
episode is incidental (+300). Shaping stays within the honest legs in
every arm (the route starts also earn the follow-up leg toward the subway
phone after delivery), so no new hack.

## Run 4 (2026-11-30): bridge the middle of the drive

`runs/dreamer_cdp/gta1_state_run4_bridge/`. Adds three start states saved
from that run-3 trace, in Jimmy's car with the garage as goal, at 1,792 /
1,499 / 1,253 units (`job1_route_1800` / `_1500` / `_1250`, made by
`trace_states.py`, which replays a trace exactly and serialises the
emulator at chosen steps: no RAM writes). Route starts are now 36% of
training episodes. The question was whether the delivery chains back to
`job1_in_car`, and from there to the opening. It did not. (The evaluation
was interrupted by a power cut and resumed: `post_eval2.sh` now skips
finished arms.)

| start | arm | n | game score q1 / median / q3 | delivered | ended early |
|---|---|---|---|---|---|
| game opening | random | 40 | 100 / 200 / 400 | 0 | 2 |
| | run 3 | 41 | 5,010 / 5,100 / 5,210 | 0 | 1 |
| | run 4 | 50 | 620 / **5,115** / 5,220 | 0 | **15** |
| in Jimmy's car | run 4 | 44 | 10 / 70 / 200 | 0 | 5 |
| route 1800 (new) | random | 40 | 150 / 200 / 250 | 0 | 0 |
| | run 4 | 40 | 100 / **100** / 200 | **0** | 0 |
| route far (846) | run 3 | 40 | 20,000 / 20,100 / 20,110 | 31 | 0 |
| | run 4 | 61 | 20,200 / **20,530** / 20,730 | **49** | 44 |
| route near (248) | run 3 | 41 | 20,100 / 20,100 / 20,150 | 39 | 1 |
| | run 4 | 55 | 20,300 / **20,520** / 20,690 | **54** | 38 |

Delivery from the near and far starts is as good as or better than run 3,
but nothing transferred to the bridge starts (0 deliveries in 51 training
episodes and 40 eval episodes). Leaving the car came back:
`enter_exit` is 5-11% of actions against 0.8% in run 3, and in-vehicle time
from `job1_in_car` fell from 97% to 47%. A trace from `route_1800` presses
`enter_exit` on step 3 and spends the episode on foot (shaping 0.6 of 36).
From the opening, 15 of 50 episodes end in arrest or death around step
1,400 (run 3: 1 of 41).

**Cause: the post-delivery phase.** A trace from `route_near` delivers at
step 112 without touching `enter_exit`, then spends 3,600 steps on foot,
pressing `enter_exit` on 10.7% of steps and collecting $10-150 of carnage
at a time until it dies. Most of the experience from the route starts is
now this phase, so the habit it trains (get out, cause trouble) spreads to
every start. Carnage is honest game score, not a hack: at 0.01 per dollar,
$500 of it outweighs the 1.0 death penalty.

Next: end the episode when job 1 pays out (a terminal success), so the
route starts train only the drive.

## Run 5 (2026-12-01): end the episode on job pay

`runs/dreamer_cdp/gta1_state_run5_endpay/`. Same as run 4 plus
`env.gta1.end_on_pay: 15000`: a single step paying at least $15,000 (job
1's delivery pays $20,000, getting into the car $5,000) ends the episode
as a success, with no penalty and stats `end: paid`. The route starts then
train only the drive, not the post-delivery rampage. The random baseline
in `eval_gta1.py` uses the same rule (`--end-on-pay`, default 15000), so
the delivered counts compare directly; scores above $20,000 can no longer
occur.

Result (evaluated 2026-12-01; delivered = `end: paid`):

| start | run 3 delivered | run 4 delivered | run 5 delivered | run 5 `enter_exit` | run 5 in car |
|---|---|---|---|---|---|
| game opening | 0/41 | 0/50 | 0/45 | 6.1% | 15% |
| in Jimmy's car | 0/40 | 0/44 | 0/40 | 6.3% | 6% |
| route 1800 | | 0/40 | 0/42 | 6.9% | 10% |
| route far (846) | 31/40 | 49/61 | **15/70** | 6.0% | 25% |
| route near (248) | 39/41 | 54/55 | 1048/1126 (93%) | 0.0% | 94% |

Random play delivers 5/40 from route near and 0 elsewhere. From the
opening it still answers a phone (42/45) and gets the +$5,000 (median
5,270), but then leaves the car: in-vehicle time 15% against run 3's 60%.

**Ending at delivery did not remove the exit habit.** `enter_exit` is
6% of actions from every start except route near, the same as run 4 and
far above run 3's 0.8%, and the far start delivers less often than in
either earlier run. The post-delivery phase is therefore not the whole
explanation: run 3 had that phase too and kept `enter_exit` at 0.8%.
Each run is one seed, and the starts differ between runs 3 and 4/5, so
run-to-run variance cannot be separated from the changes. Pressing
`enter_exit` is a recurring attractor here: PPO run 2, Dreamer runs 2, 4
and 5.

Re-measured 2026-12-02 under the options protocol (sticky actions 0.1,
40 episodes per start, `runs/options/baselines_sticky/`): route far
13/40, opening, accepted and in Jimmy's car 0/40 each; random 1/40 from
route far and 0 elsewhere. Sticky actions changed nothing material. The
comparison with the scripted manager is in `learning/options/README.md`.

Run 5 is the baseline for the options work in `TODO.md`: inside a
`drive_to` option `enter_exit` can simply be masked out, which removes
the attractor from the drive instead of trying to shape it away.
