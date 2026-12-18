# Learning to do a job in Grand Theft Auto (1997)

A technical report on the work in this repository between 2026-11-26 and
2026-12-17. Full tables and reproduction commands accompany each run under
[learning/](../../learning/).

## Abstract

This project runs the original PlayStation *Grand Theft Auto* as a
reinforcement learning environment and asks for something the game itself
defines: answer a phone, take the job, finish it, get paid. The first job is
to walk to a stolen car and drive it into a garage. Four questions are
addressed.

- **Flat policies.** One network choosing a button at every step does not
  finish the job. Two PPO runs never started it. Five runs with a
  model-based agent (Dreamer) learned to answer the phone and reach the car,
  but none delivered it from where it is parked. Three of the seven runs
  collected reward by a trick instead of progress.
- **Structure.** Splitting the job into *options* (walk to, get in, drive to,
  get out, wait) that end on signals read from the console's memory solves it
  without any training. The hand-written version delivers the car in 304 of
  320 episodes, and in 71 of 80 from the game's opening.
- **Learning inside the structure.** A driver trained with PPO ties the
  hand-written one (299 against 297 of 320), but only with a hand-written
  rule on top that keeps it from hitting police cars.
- **Other jobs.** With the game's city map for route planning, the same
  options finish job 2 in 92 of 160 new episodes from the opening. Jobs 3 and 4
  have not been finished.

The best agent here is therefore mostly written by hand. What has been shown
is that the structure works, and how much of it one learned part can
replace. The manager, the part that decides what to do next, is not learned
yet. Its decisions do matter: made at random, they finish job 2 in 9 of 80
episodes instead of 39.

## How the agent is built

![The manager picks an option; the option's worker presses buttons until it succeeds or fails](../images/report/options_architecture.png)

*Figure: the two levels of the agent. The strip at the bottom is a real
episode, drawn to scale; each block stands for many short options of the same
kind.*

The **manager** chooses a goal and waits. A **worker** presses one button per
step until the goal is reached or it gives up, and control returns to the
manager. A worker together with its stopping rule is an *option*. Each level
can be hand-written or learned separately, so most experiments change one and
hold the other fixed.

## Research questions

The questions were worded for this report, after most of the work was done.
They group the experiments; they were not fixed in advance.

They are not the questions of the sister project on
[Crafter](https://github.com/spinworks-tech/crafter-oak/tree/main/docs/report),
although the labels look alike. Three of the four there depend on recorded
human play: what human data adds, whether the agent behaves like a person, and
how adults and children differ. There is no such dataset for this game, so
none of them can be asked here. Only the first, whether an options agent beats
a flat one, has a counterpart (Q1 and Q2 below).

| | name | question | where |
|---|---|---|---|
| **Q1** | flat policies | Can one policy learn the job from reward read out of the game's memory? | chapters 3, 4 |
| **Q2** | structure | What does splitting the job into options add, before anything is learned? | chapter 5 |
| **Q3** | learned workers | Can a learned worker replace a hand-written one? | chapter 6 |
| **Q4** | other jobs | Do the same options carry over to jobs they were not built for? | chapter 7 |

![Job 1 delivered, every agent, from all four starts and from the opening](../images/report/job1_delivery.png)

*Figure: the main comparison (Q1-Q3). Share of episodes that delivered job 1;
lines are 95% (Wilson) intervals. Grey: random play. Blue: a flat policy. Aqua: the options
agent, hand-written. Orange: the options agent with the learned driver.
PPO is not shown: it never started the job.*

## The agents in the figure

Every agent plays episodes of at most 4,500 steps, about five minutes of game
time. With probability 0.1 the previous button is repeated instead of the
chosen one, so that episodes differ. Four start states are used, from easiest
to hardest: in the car 846 units from the garage, in the car where it is
parked (3,400 units away in a straight line, about 8,700 by road), job just
accepted, and the game's opening.

| row | decides what to do | presses the buttons | learned | game knowledge written in |
|---|---|---|---|---|
| **random play** | — | uniform random | nothing | none |
| **Dreamer run 5** | one flat network | the same network | everything, 1M steps | reward and start states; sees memory values, not pixels |
| **options v1** | hand-written manager | hand-written workers | nothing | the job's phases, the garage approach; routes over roads earlier agents drove |
| **options v2** | as v1 | as v1 | nothing | + stricter route map, fixed phone, squared-up garage approach |
| **options v3** | as v1 | as v1 | nothing | + follow a police car, never pass it |
| **learned driver + police rule** | as v3 | `drive_to` is a PPO network on most road legs; the rest hand-written | the driver, 5M steps | as v3 |
| **on the city map** | as v3 | as v3 | nothing | + routes planned on the PC version's city map |

The aqua rows are not learning results. They measure what the structure plus
knowledge of the game is worth, and they are the reference a learned agent
has to match.

## Chapters

Read them in order: each builds on the one before. The order is also
chronological, except that the learned driver of chapter 6 was worked on both
before and after the other jobs of chapter 7.

| # | chapter | period | issues | question |
|---|---|---|---|---|
| 1 | [Background: the game, the job, the plan](01-background.md) | — | — | motivation and definitions |
| 2 | [Groundwork: reading the game's memory, and measuring fairly](02-groundwork.md) | 11-26 → 12-02 | [#6](https://github.com/spinworks-tech/gta1-gym/issues/6) [#10](https://github.com/spinworks-tech/gta1-gym/issues/10) [#12](https://github.com/spinworks-tech/gta1-gym/issues/12) | reward, state and a fair test |
| 3 | [PPO on pixels: score without a mission](03-ppo-on-pixels.md) | 11-26 → 11-27 | — | Q1 |
| 4 | [Dreamer: the first mission, and the limits of one policy](04-dreamer.md) | 11-29 → 12-01 | — | Q1 |
| 5 | [Scripted options: the job delivered](05-scripted-options.md) | 12-01 → 12-08 | [#6](https://github.com/spinworks-tech/gta1-gym/issues/6) [#15](https://github.com/spinworks-tech/gta1-gym/pull/15) | Q2 |
| 6 | [A learned driver](06-learned-driver.md) | 12-03, 12-14 | [#8](https://github.com/spinworks-tech/gta1-gym/issues/8) [#14](https://github.com/spinworks-tech/gta1-gym/pull/14) [#17](https://github.com/spinworks-tech/gta1-gym/pull/17) | Q3 |
| 7 | [Other jobs](07-other-jobs.md) | 12-08 → 12-10, 12-17 | [#9](https://github.com/spinworks-tech/gta1-gym/issues/9) [#15](https://github.com/spinworks-tech/gta1-gym/pull/15) [#16](https://github.com/spinworks-tech/gta1-gym/pull/16) | Q4 |
| 8 | [Findings](08-findings.md) | — | — | cross-cutting conclusions |
| 9 | [Open problems](09-open-problems.md) | — | [#7](https://github.com/spinworks-tech/gta1-gym/issues/7) [#9](https://github.com/spinworks-tech/gta1-gym/issues/9) | what remains unanswered |

## TL;DR: can it do the job?

Status on 2026-12-18.

| agent | job 1, all four starts | job 1 from the opening | job 2 from the opening |
|---|---|---|---|
| random play | 1/160 | 0/40 | not run |
| Dreamer run 5, flat and learned | 13/160 | 0/40 | not run |
| options, learned driver + police rule | 299/320 | 67/80 | not run |
| options on the city map, random choices | not run | not run | 9/80 |
| **options, hand-written, city map** | **304/320** | **71/80** | **39/80** |

On new seeds the hand-written agent of that table finishes job 2 in 127 of 320
episodes. Riding the bike slowly and walking round stopped cars have raised that
to 92 of 160 on further new seeds (chapter 7).

Job 2 episodes are 9,000 steps long, because the trip to its first target
alone covers about 17,000 units.

**How to read this:**

- **The best agent is not learned.** Its manager and workers are hand-written,
  and people chose the five options, their stopping rules and the buttons each
  may press.
- **The three best job 1 results are statistically level.** 304, 299 and 297
  of 320 cannot be told apart at this sample size (p = 0.20 for the closest
  matched pair, 304 against 295). What the city map clearly improves is trip
  length and contact with the police (chapter 5).
- **Input.** PPO sees the screen. Dreamer and the options agent read
  positions and the arrow's target from memory, which a human player cannot.
  Nothing here shows that the job can be learned from pixels.
- **Tuned and tested on the same episodes.** The hand-written agent was
  improved by studying failures on the same starts and largely the same
  random seeds it is scored on. v3 shows the effect: from the opening it
  delivers 37/40 on the seed used during development and 29/40 on a second
  one.
- **One training run per learned agent.** Differences between Dreamer runs, or
  between driver runs, may be luck.
- **No human baseline.** Nobody has played these starts under the same limits.

## Conventions

- Each chapter states the question, the method, the numbers and the
  interpretation, in that order.
- A *step* is one decision, held for four video frames: 4,500 steps are about
  five minutes of game time. A *unit* is the game's own measure of distance;
  a city block on its map is 64 units. Walking covers about 2 units per step,
  driving 10 to 20.
- *Delivered* means the job's large payment arrived while a job was held.
- Comparisons are counts of episodes with Fisher's exact test, or medians and
  quartiles, because the game's score is too skewed for averages (chapter 2).
- Colours are the same in every chart: **aqua** for the hand-written options
  agent, **orange** for the learned driver, **blue** for flat policies,
  **grey** for random play.
- The charts are drawn from the recorded episodes by
  [tools/report_charts.py](../../tools/report_charts.py). Those recordings are
  not in the repository, so the script runs only where the experiments ran.
  Chapters 1 and 2 show two still frames; gameplay videos are not included because the
  footage is copyrighted.
