# Dreamer-CDP on GTA1 (in progress, not yet run)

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
- [ ] run 2, `gta1_state`, progress shaping

## Run 1 (2026-11-29): `gta1_state`, 1M env steps

`runs/dreamer_cdp/gta1_state_20261129/` (gitignored). Evaluated with
`eval_gta1.py`: about 40 full episodes per arm and start state, policy
from the final checkpoint, random baseline through the same adapter.

| start | arm | n | game score q1 / median / q3 | p (U test) | answered a phone |
|---|---|---|---|---|---|
| `boot.state` | random | 40 | 100 / 200 / 400 | | 0% |
| | policy | 46 | 5100 / **5230** / 5440 | 5e-15 | **100%** |
| `job1_accepted` | random | 40 | 200 / 300 / 400 | | (had job) |
| | policy | 48 | 5000 / **5200** / 5390 | 6e-13 | (had job) |
| `job1_in_car` | random | 40 | 0 / 100 / 200 | | (had job) |
| | policy | 44 | 0 / 110 / 210 | 0.29 | (had job) |

What it learned: from the game's opening it walks to the phones, answers
one (median step 475), walks ~3,800 units to Jimmy's car and gets in
(+5000). That is the first time any agent here has started a mission.
`enter_exit` stayed at 8-12% of actions (random 7%).

What it did not: deliver the car (+20000). From `job1_in_car` it is no
better than random. Ends: 11/46 arrests from the boot state, 11-13 deaths
from the job-1 starts.

**The shaping was farmed.** Shaping per episode was a median 233 from the
boot state (max 299) against ~176 for the whole of job 1 done honestly,
and the policy never delivers. A per-step trace (`--env.gta1.trace True`)
of one `job1_accepted` episode showed 1,209 goal changes after it reached
the car, and shaping 302 against ~145 possible:

1. Sitting in Jimmy's car, the arrow target is the car itself. With both
   endpoints measured against the current goal, every unit driven paid,
   in any direction (68 of the 302).
2. After getting out, the target flips between the car and the garage;
   walking a little toward whichever is current paid on every flip (~105).

So the policy drove short hops, got out, got in, and repeated. True
potential shaping (phi(s') - phi(s), each with its own goal) closes
both loops but opens a worse hole: getting out beside the car jumps phi
from -dist(garage) to ~0, worth as much as the delivery drive.

**Fix: progress-only shaping.** Pay only a new closest approach to a goal,
one best-so-far per distinct goal per episode (goals within 128 units are
the same goal, which may drift). No loop can pay, a goal that rides along
with the agent pays nothing, and each goal pays at most its starting
distance. Replayed on the run-1 traces: the honest boot episode keeps all
102; the exploiting episode falls from 302 to 116 (77 for reaching the
car, 33 for the 1,654 units it really drove toward the garage, ~6 from
the moving car target). Random play from `job1_in_car`: 0.4-0.7 per
episode, never negative.
