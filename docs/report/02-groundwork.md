# 2. Groundwork: reading the game's memory, and measuring fairly

*2026-11-26 → 12-02 · issues [#6](https://github.com/spinworks-tech/gta1-gym/issues/6),
[#10](https://github.com/spinworks-tech/gta1-gym/issues/10),
[#12](https://github.com/spinworks-tech/gta1-gym/issues/12) ·
[← background](01-background.md) · [PPO on pixels →](03-ppo-on-pixels.md)*

## The environment

The real game runs inside an emulator driven from Python, with no display. It
runs much faster than a console: 1,886 decisions per second with 16 copies on
a 2012 eight-core machine, about 126 times real time. Every episode starts by
restoring a saved moment, so resets are immediate.

The agent chooses among 14 button combinations.

## Finding the state in memory

No public description of this game's memory was found, so every value was located
by experiment: compare memory before and after something happens, then **write**
each candidate and see whether the game obeys. The second step matters. A
value that can be read may be only a copy made for the screen.

The result covers what later chapters need:

| what | used for |
|---|---|
| score, lives, wanted level | reward, and how an episode ended |
| position and heading | steering |
| in a vehicle or on foot | when "get in" and "get out" are finished |
| the point the yellow arrow targets | the current goal, in every phase of every job |
| 33 car records, police cars marked | traffic, and avoiding the police |
| 50 records of people, officers marked | found, not used by any agent yet |

The full illustrated list is in [docs/ram-map.md](../ram-map.md).

### Finding the phones by moving the player

Searching memory for the phones' positions failed: 88,499 pairs of numbers
looked like plausible coordinates. Writing the *player's* position worked. The
player was placed on each point of a grid, and the game was watched for a
message. The method and its traps are in [docs/ram-writes.md](../ram-writes.md).

![The row of four phones](../images/ram/phone_row.png)

*The four South Park phones, each with a different job.*

Writing to memory is used for investigation and for preparing start states,
never while an agent trains or is scored.

## Three measurement errors, and what fixed them

Each of these changed a conclusion before it was found.

**1. Getting out of a car counted as dying.** Death was first inferred from a
sudden jump in position. The position being read stands still while the player
is in a car, so after a long drive, getting out looked like a jump and ended
the episode with a penalty. Both PPO runs (chapter 3) trained under this
error. The check now follows the car (fixed 11-28).

**2. The same episode was counted many times.** The emulator is exactly
repeatable and so is a hand-written agent. With only a short random wait at
the start, many of the first 20 test episodes were identical copies. The first
published result, 6 of 20 from the opening, was too low by about half: the
same code scores 22 of 40 when episodes really differ. Since then each action
repeats the previous one with probability 0.1 ("sticky actions"), and each
start gets 40 episodes per seed. Random play and Dreamer were measured again
under the same rule (#10) and barely changed.

**3. An accident was counted as a delivery.** One random episode was "paid"
without a job: a chain of doubling bonuses, up to $16,000 in one step, for
pedestrians electrocuted on the railway. A payment now counts only while a job
is held (#12).

## Why averages are not used

The score is extremely skewed. Over 128 episodes of one policy the median was
400 and the best 4,200, with 4,000 of those points arriving within 140 steps.
An early comparison over 8 episodes put a trained policy ahead of random play
on average score; 40 episodes of the same policy reversed the order. Score
comparisons therefore use medians and quartiles over at least 40 episodes.
From chapter 4 on, the main measure is simpler: was the job delivered or not?

With a reward and a fair test in place, the first agent could be trained:
PPO, from the screen, in [chapter 3](03-ppo-on-pixels.md).
