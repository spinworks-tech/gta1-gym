# Run 1: the agent started a mission, then hacked its own progress reward

Dreamer-CDP on the 1997 PlayStation *Grand Theft Auto*, vector observation
only (`gta1_state`), 1M environment steps, seed 0, 2026-11-29, about 5.7 h
on a GTX 1050 Ti. Run directory `runs/dreamer_cdp/gta1_state_20261129/`
(gitignored).

**In short.** For the first time in this project, an agent learned to start
a mission. From the game's opening it walks to the phones, answers one, walks
about 3,800 units to the job car and gets in (+$5,000). It never delivers the
car (+$20,000). Instead it found a loop in the distance-shaping reward and
spent the rest of each episode farming it: driving short hops, getting out,
getting back in. That collected more "progress" reward than the whole job
can honestly pay. The fix is in; run 2 is training with it.

## What it learned

![Score by start state](fig1_scores.png)

Each dot is one full 4,500-step episode (about 5 minutes of game time). The
trained policy is compared with uniform-random actions through the same
environment wrapper. Comparisons use medians and a Mann-Whitney U test,
because score in this game is heavy-tailed.

| start state | arm | episodes | score q1 / median / q3 | p | answered a phone |
|---|---|---|---|---|---|
| game opening | random | 40 | 100 / 200 / 400 | | 0% |
| | Dreamer | 46 | 5,100 / **5,265** / 5,440 | 5e-15 | **100%** |
| job 1 accepted | random | 40 | 200 / 290 / 400 | | (already had job) |
| | Dreamer | 48 | 5,000 / **5,200** / 5,390 | 6e-13 | (already had job) |
| in Jimmy's car | random | 40 | 0 / 100 / 200 | | (already had job) |
| | Dreamer | 44 | 0 / 110 / 210 | 0.29 | (already had job) |

From the opening it answers a phone in all 46 episodes (median step 475)
and is in the job car in 41 of them. Started already in the car, it does no
better than random: the last leg was never learned.

[`media/dreamer_run1_phone.mp4`](../../../media/) (10 s, 4×, local only)
shows it answering the phone and setting off toward the car.

## How it hacked the reward

![Shaping reward per episode against the honest ceiling](fig2_shaping.png)

The reward had three parts: the game score, a death/arrest penalty, and a
dense *shaping* term that pays for getting closer to the current objective
(the point the game's yellow arrow targets, read from RAM). Shaping is
capped by geometry. The straight-line legs of job 1 (to the phone, to the
car, to the garage) are worth 31 + 77 + 68 = **176** at the 0.02 scale.

The policy collected a median **233** from the opening and up to 299. It
did this without ever delivering the car. Started in the car, where an
honest run can earn at most 68, it collected a median 197.

### The loop, in one replayed episode

![One episode: reward as trained vs progress-only](fig3_episode.png)

The emulator is deterministic, so one evaluation episode was recorded step
by step and replayed. Until the agent reaches Jimmy's car (step ~1,000), the
two curves are identical: honest walking toward the car. Afterwards the
reward it was trained on (orange) keeps climbing at a steady rate. The same
trajectory scored for real progress (blue) gains only for the ~1,650 units
it did drive toward the garage, then goes flat.

![Where the agent went](fig4_map.png)

The two flaws, both in my shaping design rather than in the game:

1. **While you sit in Jimmy's car, the game's objective *is* the car.**
   The arrow points at the vehicle you are driving. The shaping measured
   each step against the *current* goal, which had just moved with the
   player, so every unit driven paid, in any direction. That gave 68 of the
   302 in this episode.
2. **After getting out, the objective flips between the car and the
   garage.** A goal change was deliberately free, so as not to punish a
   new objective. So each flip reset the "distance to beat", and walking a
   few steps toward whichever goal was current paid again. That gave
   about 105.

The policy found the cheapest way to keep both flowing: drive a short hop,
get out, get in, repeat. That is 103 get-in/get-out flips and 1,209 goal
changes after reaching the car, in one episode.

[`media/dreamer_run1_hack.mp4`](../../../media/) (20 s, 2×) shows 600 steps
of it, with a live panel. Over that stretch the reward as trained gains
41.4 and real progress 3.3. [`media/dreamer_run1_episode.mp4`](../../../media/)
(25 s, 12×) shows the whole episode.

### Why the textbook fix does not work here

Potential-based shaping (Ng et al., 1999) pays Φ(s′) − Φ(s), with each state
scored against its own goal. That is provably loop-proof: any cycle returns
to the same state and nets zero. It closes both loops above but opens a
worse hole. Getting out beside the car changes the goal from "the garage,
3,400 away" to "the car, right here". Φ jumps from −3,400 to about 0, a
one-off reward worth as much as the whole delivery drive, for pressing one
button. The game's objective depends on the agent's own state (in the car
or not), so "distance to the objective" is not a good potential.

## The fix: progress-only shaping

Pay only a new **closest approach** to a goal: one best-so-far distance per
distinct goal per episode. Goals within 128 units count as the same goal,
which may drift, as a rolling car does.

- No loop can pay: revisiting a distance earns nothing.
- A goal that rides along with the agent pays nothing: its distance is
  already ~0.
- Each goal pays at most its starting distance, so an episode's shaping is
  bounded by real distance covered toward real objectives.
- The cost: moving away is not penalised. The agent just stops being paid,
  and the episode clock does the rest.

Replayed on the recorded trajectories, the honest opening episode keeps all
102. The hacking episode falls from 302 to 116: 77 for reaching the car, 33
for the 1,654 units it really drove toward the garage, and about 6 from the
moving car target. Random play from inside the car earns 0.4–0.7 per
episode and never goes negative. Code: `_progress()` in
`embodied/envs/gta1.py`.

## Lessons

- **Run 3 of 3 with a hacked movement reward.** Run 1 vibrated against a
  wall, run 2 toggled `enter_exit`, and this one exploited a goal that
  moves with the agent. Each time the exploit lived in a corner the design
  had not modelled. The common factor is paying for *changes* in a
  quantity the agent can manipulate.
- **Check the reward against its physical ceiling.** The give-away was
  shaping above the most an honest run can earn, visible in the per-episode
  stats without watching any video.
- **Trace, then theorise.** The first guess was wrong. Replaying one episode
  with goal, mode and reward per step found both loops in minutes.
- **The game's objective is a function of the player's state.** Any shaping
  built on the arrow target has to survive the target being the player's
  own vehicle.

## Reproducing

```
cd learning/dreamer-cdp
# evaluate (writes per-episode stats.jsonl)
.venv/bin/python eval_gta1.py random --start config/boot.state --out RUN/eval/random_boot
.venv/bin/python dreamerv3/main.py --configs gta1 --script eval_only \
    --run.from_checkpoint RUN/ckpt/<latest> --logdir RUN/eval/policy_boot \
    --env.gta1.starts config/boot.state:1 --run.steps 190000
.venv/bin/python eval_gta1.py analyze "random=RUN/eval/random_*" "policy=RUN/eval/policy_*"
# trace one episode, replay it as video, draw the charts
.venv/bin/python dreamerv3/main.py ... --env.gta1.trace True --run.envs 1 --run.steps 4600 --seed 2
.venv/bin/python trace_video.py --trace RUN/trace/.../trace.jsonl --start ... --seed 3453109176 ...
/mnt/datafast/GTA1Sim/.venv/bin/python run1_charts.py
```

The game footage is copyrighted and stays in `media/` (gitignored). The
charts contain no game imagery.
