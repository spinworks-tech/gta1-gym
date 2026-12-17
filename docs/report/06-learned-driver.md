# 6. A learned driver

*2026-12-03, 12-14 · issue [#8](https://github.com/spinworks-tech/gta1-gym/issues/8),
PRs [#14](https://github.com/spinworks-tech/gta1-gym/pull/14) and
[#17](https://github.com/spinworks-tech/gta1-gym/pull/17) ·
[← scripted options](05-scripted-options.md) · [other jobs →](07-other-jobs.md)*

**Question (Q3).** Can a learned worker replace a hand-written one, with the
manager and everything else unchanged?

The worker is `drive_to`, the one that does most of the work in a car.

## Method

- **What it sees:** up to 148 numbers from memory. Its goal relative to the car,
  its speed, nearby cars with police cars marked, and a small patch of the
  road map. No pixels.
- **What it may press:** the same buttons as the hand-written driver. It cannot
  get out of the car.
- **Training:** PPO for 5 million steps, about 2 hours for run 1, on random
  routes of 300 to 800 units, handed out in short legs as the manager does.
- **Reward:** each new closest approach to the goal of the leg, a bonus for
  arriving, penalties for a wanted level and for failing.
- **Test:** inside the full job, under the v3 manager of chapter 5. The final
  approach to the garage stays hand-written. Starting from Jimmy's car, the
  network drives about 70% of the steps; from the other starts 17% to 33%.

## On its own routes it is better

On 40 identical practice routes, run 1 reached 7.8 destinations per 1,000
steps against 6.4 for the hand-written driver, with the same rate of wanted
levels. Both earned half of the highest possible distance reward, so there is
no sign of a trick.

Chapter 4's agent failed with the same kind of reward over the whole drive.
Over short legs it is enough.

## In the job it hits the patrol car

![Deliveries and wanted levels for each version of the learned driver](../images/report/learned_driver.png)

*Figure: 320 episodes per row, over four starts and two seeds. "Police rule"
means the hand-written rule of chapter 5 takes over while a police car is
close ahead.*

| driver | delivered, of 320 | difference from hand-written | episodes wanted |
|---|---|---|---|
| hand-written (v3) | 297 | — | 25 |
| run 1 | 279 | fewer, p = 0.02 | 68 |
| run 3: also sees the speed of other cars | 292 | within chance, p = 0.56 | 53 |
| run 4: run 3 + half the practice on the job's own route | 285 | within chance, p = 0.13 | 77 |
| run 5: run 4 + a penalty for closing in on a police car | 283 | within chance, p = 0.08 | 90 |
| run 1 + police rule | 288 | within chance, p = 0.26 | 21 |
| **run 3 + police rule** | **299** | within chance, p = 0.88 | **20** |

(Run 2, an earlier attempt at more practice on the job's route with a higher
penalty, was tested only from Jimmy's car. It was worse there: 67 of 80, with
44 episodes wanted.)

The failure is the one the hand-written driver had before its police rule. Of
90 wanted levels traced in runs 3 and 4, 84 began with driving into the back
of the slow patrol car, at 18 to 19 units per step against its 6 to 13.

**Seeing the danger was not enough.** Run 1 saw where police cars were, but not
how fast they moved. Run 3 saw both and still did not brake.

**More practice and a penalty did not help.** Runs 4 and 5 were wanted in more
episodes than run 3 (p = 0.02 and p < 0.001). The likely reason is how rarely practice puts the agent
behind a patrol car: run 5's penalty cost it only about 0.6 reward per 1,000
steps, against 51 for progress. This explanation has not been tested.

## What this settled

The learned driver ties the hand-written one with the police rule on top. The
original goal, matching it *without* the rule, was not met, and #8 was closed
on that basis.

Two limits apply. Each run was trained once, so small differences between them
may be luck. And the driver was tested only on job 1 with the older map, not
on the city map or on other jobs.

Those other jobs are the subject of [chapter 7](07-other-jobs.md).
