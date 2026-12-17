# 3. PPO on pixels: score without a mission

*2026-11-26 → 11-27 · [← groundwork](02-groundwork.md) ·
[Dreamer →](04-dreamer.md)*

**Question (Q1).** Does a standard agent that sees the screen and is paid for
the score learn to play?

Both runs used PPO on small greyscale frames for 10 million steps, about 3 to
4 hours each. Full write-ups: [run 1](../../learning/naive/README.md),
[run 2](../../learning/run2/README.md).

## Run 1: paid to move

The score alone arrives too rarely to learn from, so run 1 also paid a little
for every unit of distance travelled. The reward per episode rose from 11.5 to
about 15, then collapsed.

![PPO run 1: shaped return and policy entropy](../images/report/ppo_run1.png)

*Figure: run 1. Entropy measures how varied the agent's choices are. From
about 8M steps it drops sharply, and the return drops with it.*

| | score gained | distance travelled |
|---|---|---|
| random play | 353 | 6,521 |
| run 1, near its peak | 431 (+22%) | 10,501 (+61%) |

*(Means over 12 episodes.)*

**About 80% of the improvement was the movement bonus.** The agent had learned
to keep moving. The bonus meant to get it started had become the goal, and
part of it was earned by shaking in place against the waterfront: 746 units of
"travel" for 15 units of actual displacement.

## Run 2: the trick moves

Run 2 faded the movement bonus out over the first half of training and added a
bonus for reaching new places, which shaking in place cannot earn.

| 40 episodes each | median score | middle half | episodes with no score |
|---|---|---|---|
| random play | 300 | 175-400 | 4 |
| **run 2** | **500** | 200-700 | 0 |

The gain is real (p = 0.001) and it held after the movement bonus had reached
zero. But the policy had found a new trick. Getting in and out of a car shifts
the player a few units each time, and that counted as travel. Pressing that
button became the most common action, 34.7% of all steps, and earned 46% of
the credited distance. **It kept the habit after the payment stopped**, because
nothing made the habit cost anything.

## No mission was ever started

The larger problem is what both runs left out. Over three complete episodes
(13,500 steps) the only mission text on screen was the opening hint to answer
the phones. The agent never answered one.

Visibility is not the reason. The yellow arrow is the brightest thing in the
frame and stays clear after the image is shrunk. Nothing in the reward asked
the agent to follow it.

## What this settled

- Paying for movement gets movement. Further tuning of this reward was
  stopped.
- The next agent needed the objective itself in the reward. That became
  possible once the arrow's target was found in memory.

[Chapter 4](04-dreamer.md) gives a stronger learner that target.
