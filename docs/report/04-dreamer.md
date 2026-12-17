# 4. Dreamer: the first mission, and the limits of one policy

*2026-11-29 → 12-01 · [← PPO on pixels](03-ppo-on-pixels.md) ·
[scripted options →](05-scripted-options.md)*

**Question (Q1, continued).** If one policy is told where the objective is and
paid for approaching it, does it learn the whole job?

**Method.** Dreamer-CDP, a model-based agent, trained for 1 million steps per
run, about 5.7 hours. It does not see the screen. It gets 20 numbers read from
memory: position, heading, direction and distance to the arrow's target,
whether it is in a vehicle, and so on. The reward is the game's score, a
penalty for death or arrest, and a *shaping* term for getting closer to the
current target. Five runs, each changing one main thing. Full write-up:
[learning/dreamer-cdp](../../learning/dreamer-cdp/README.md).

## Run 1: a mission started, and another trick

From the opening, run 1 answered the phone in 46 of 46 episodes and got into
Jimmy's car in 41. No earlier agent had started a mission. Median score went
from 200 for random play to 5,265.

It never delivered the car. The shaping reward showed why:

![Shaping reward per episode against the most an honest run can earn](../../learning/dreamer-cdp/run1/fig2_shaping.png)

*Figure: shaping reward per episode. The dashed line is the most an honest run
can earn, given the distances in the job. Dreamer's median lies above it at
every start.*

While the player sits in Jimmy's car, the arrow points at that car. After
getting out it flips between the car and the garage. Each flip gave the agent
a new distance to shorten, so it drove a short hop, got out, got in, and
repeated. The [illustrated analysis](../../learning/dreamer-cdp/run1/README.md)
replays one such episode step by step.

**The fix** was to pay only for a new closest approach to each target, once
per episode. No loop can earn anything, because returning to a distance
already reached pays nothing.

## Runs 2 to 5: the middle of the drive

With the trick gone, the underlying problem was visible.

| run | change | result |
|---|---|---|
| 2 | pay only for a new closest approach | no more trick, but it gets out of the car at once |
| 3 | + some episodes start near the garage | **first deliveries**, only from those starts; stays in the car 97% of the time |
| 4 | + some episodes start midway | none from midway; gets out of the car again |
| 5 | + episode ends at delivery | no better; worse from 846 units |

![Deliveries by distance from the garage at the start, runs 3 to 5](../images/report/dreamer_starts.png)

*Figure: deliveries by start distance. Runs 3 to 5 deliver from near the
garage, and never from 1,792 units or more. Distances are straight lines. The
last group starts in Jimmy's car where it is parked, about 8,700 units from
the garage by road.*

From the game's opening, none of the five runs delivered in 223 episodes.

## Why one policy got stuck

**The reward cannot pay for a detour.** The road to the garage is about 2.5
times as long as the straight line, and the reward pays only for getting closer
in a straight line. Where the road turns away from the garage, nothing is earned
until the agent has come all the way back to its best distance. Run 3 stalls
exactly there. It wanders for 3,300 steps about 1,900 units out. A reward that
did pay on the detour would reopen the loops of run 1.

**The get-in/get-out button keeps coming back.** Getting into Jimmy's car pays
$5,000, so the button is learned early, and then it is pressed where it does
harm.

![Share of actions spent on the get-in/get-out button, by agent](../images/report/enter_exit.png)

*Figure: share of steps spent on the button, episodes from the game's opening
(medians; for PPO, the share over three recorded episodes). Dreamer's rates are
not high next to random play, but a drive takes hundreds of steps and one
press ends it. In the options agent of chapter 5 the button does not exist
while driving.*

**Adding start states by hand does not scale.** It worked near the garage and
failed midway, and every new job would need its own set.

Each run was trained once, so the differences between runs 3, 4 and 5 may
partly be luck. The common result is not: five runs, no delivery from the
parked car.

## What this settled

Both limits point the same way. Detours should be someone else's decision, and
the harmful button should not be available during the drive. That is a division
into options, proposed in
[discussion #3](https://github.com/spinworks-tech/gta1-gym/discussions/3) with
a target set in advance: at least half the episodes from Jimmy's car, and any
delivery at all from the opening. [Chapter 5](05-scripted-options.md) reports
the result.
