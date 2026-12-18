# 9. Open problems

*[← findings](08-findings.md) · [back to the front page](README.md)*

What remains unanswered, in approximate order of expected value.

## A learned manager ([#9](https://github.com/spinworks-tech/gta1-gym/issues/9))

The manager is still entirely hand-written, and chapter 7 shows the cost: each
job needs new rules. The list it will choose from is built and tested
(chapter 7); nothing has been trained yet. The design, in short:

- It chooses one option at a time from a list of those currently allowed. The
  route planner keeps choosing the roads.
- It is paid for delivering the intended job, plus a smaller amount the first time it gets into
  the job's vehicle. The raw score is left out, because causing damage raises
  it.
- It starts by imitating the hand-written manager and is then improved with
  PPO.
- **It is judged on job 2.** Job 1 has little room left: from 304 of 320, a
  clear improvement needs 314. The condition is fixed in advance: at least 97
  of 160 new job 2 episodes if the hand-written manager stays at 49%, with
  job 1 no worse.

**Is there anything to gain?** Yes, at some moments. Chapter 7 found two
decisions out of 136 where another choice turns 2 to 4 deliveries of 24 into 20
to 23, both at the bike's pick-up. How common such moments are is not known,
and the manager would need to see the traffic around it to recognise them. The
condition above also needs resetting: it assumed 49%. The hand-written manager
now rides the bike slowly, walks round stopped cars, and reaches 58% on new
episodes (92 of 160), so a learned one needs about 110 of 160 to be clearly
better. Replaying the two moments (chapter 7) showed that both came down to
where the bike or the player was relative to stopped cars.

## A driver that brakes for the police without being told

Practice rarely puts the learned driver behind a patrol car (chapter 6). The
untried idea is to place one just ahead at the start of some practice
episodes. Testing the driver on the city map, and on job 2's roads, is also
open.

## Job 2's other half

19 of the 80 episodes never get the bike, and 22 lose it or run out of time
with it (chapter 7). The fall from the bike is the largest single problem.
Riding slowly reduces it and raises deliveries from 127 to 158 of 320 new
episodes, without costing time. It is now the default, but 2 falls per episode
remain. Walking round stopped cars properly turned most timeouts into
deliveries; the deaths and arrests that are left are the next largest group.

## Knowing which cars are there ([#7](https://github.com/spinworks-tech/gta1-gym/issues/7))

The memory record of a car keeps its last position after the car is gone, and
nothing found so far tells the two cases apart, or shows damage. Both would
make borrowing a car more reliable. Walking is the slowest part of every job.

## Learned models of the options

The "Knowledge" in OaK is a learned prediction of what each option will do,
used for planning. Nothing of this exists here: the map is the closest thing,
and it was built by hand. In the sister project on
[Crafter](https://github.com/spinworks-tech/crafter-oak/blob/main/docs/report/05-manager-and-priors.md)
such a model made the manager learn faster, which is a reason to try it here
once a learned manager exists.

## Smaller items

- **More than one training run per agent.** No learned result in this report
  has a second training seed.
- **Fresh test episodes.** The hand-written agent was developed on largely the
  same seeds it is scored on. Job 2 now has new-seed numbers (chapter 7); job 1
  does not.
- **A human reference.** Nobody has been timed on these starts.
- **Pixels.** Every agent that does the job reads the game's memory. Whether it
  can be done from the screen is open.
- **Why the city map avoids the police** (chapter 5) has not been traced.
- **Jobs 3 and 4.** Job 3 needs an escape from the police after the bomb. Job 4
  needs a way to find a yellow cab without the arrow.
