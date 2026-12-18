# 7. Other jobs

*2026-12-08 → 12-10, 12-17 · issue [#9](https://github.com/spinworks-tech/gta1-gym/issues/9), PRs [#15](https://github.com/spinworks-tech/gta1-gym/pull/15)
and [#16](https://github.com/spinworks-tech/gta1-gym/pull/16) ·
[← a learned driver](06-learned-driver.md) · [findings →](08-findings.md)*

**Question (Q4).** The options were built on job 1. Do they carry over to the
jobs at the other three phones?

## First attempt: none

The unchanged agent answered the right phone in all 24 episodes, then got stuck
in every one. The reason was the map.

![Where the jobs lead, and the area the first map covers](../images/report/job_geography.png)

*Figure: the targets of the four jobs, with one delivered episode of job 1 and
one of job 2. Grey marks everywhere the first road map reached. No target of
jobs 2 to 4 is on it.*

This is why the city map of chapter 5 was built. With it, the hand-written
agent was tried on each job:

| job | what it asks | result |
|---|---|---|
| 2 | fetch a motorbike, take it to a garage | **92 of 160** from the opening on new seeds (39 of 80 before the two fixes below); 8 of 8 when started beside the bike |
| 3 | drive a truck bomb to a police station, run, then meet Tommy | never finished; the bomb goes off in 2 to 4 of 8 episodes started beside the truck |
| 4 | collect two yellow cabs | never got past the phone: the arrow points at the drop-off, not at a cab |

## Job 2

The trip to the bike covers about 17,000 units, too far to walk. The manager
therefore borrows a parked car once it has the job. This is the idea that
failed on job 1, where walking was possible. Episodes are 9,000 steps, because
the game does not time this job and at 4,500 steps nothing was delivered
(0 of 8).

Most of the work was finding out from replays why episodes failed. The changes
that mattered:

| problem seen | fix | delivered, of 80 |
|---|---|---|
| the borrowed car slid into the parked bikes and set the job's bike on fire | arrive slowly | 30 |
| crossing the road, the player answered the wrong phone | no blind detours near the phones | 26 |
| the player walked under a bridge ramp and was trapped | enter ramps only at their ends | 36 |
| the borrowed car pushed a tanker along the bridge until the car burnt out | pull out when pushing | **39** |

![Job 2 deliveries after each fix, with the five seeds](../images/report/job2_seeds.png)

*Figure: the last three rows of the table. Each dot is one seed.*

**Two seeds were not enough.** One version scored between 3 and 8 of 16
depending on the seed, and another between 3 and 9. The first two seeds
happened to be good ones, so early results looked better than they were.
Even the step from 26 to 39 of 80 is borderline (p = 0.05).

**What still fails.** Of the 41 failures, 19 never got the bike and 22 got it
and did not deliver. The bike throws its rider about 2.6 times in each episode
that reaches it, and 8 of the 13 deaths came while walking back to it. Three
fixes for this were tried, did not help, and were removed. Riding slowly, tried
later, does help (below).

### How much do the manager's choices matter?

To prepare for a learned manager, the manager's decisions were turned into a
list. Ten items (walk, get in, borrow one of three nearby cars, drive, drive
slowly, pull out of a jam, get out, wait) are offered whenever they are
possible, 57 to 70 times in a typical job 2 episode. The route planner, the
workers and the safety rules stay as they were. Picking what the hand-written
manager would pick reproduces all 400 of its episodes exactly, 320 of job 1 and
80 of job 2.

Picking *at random* from the same list shows what those decisions are worth:

| job 2, 80 episodes each | random choices | hand-written choices |
|---|---|---|
| got the bike | 39 | 61 |
| **delivered it** | **9** | **39** |
| died | 35 | 13 |
| median steps when delivered | 7,890 | 5,360 |

The choices matter (p < 0.0001). The 9 deliveries with no sensible decisions
at all are what the planner and the rules achieve by themselves.

This measurement was wrong twice. It first read 25 of 80, but in 20 of those
the random player had answered the first phone and been paid for job 1. It then
read 12, of which 3 were paid by a taxi job: some borrowed cars are taxis, and
a taxi offers work of its own. Pay now counts only at the intended job's
garage. An agent trained to "get a job paid" would find the same shortcuts.

### Could better decisions do more?

Before training a manager, it is worth knowing whether there is anything to
learn. In 45 new episodes the game was copied at 136 of the manager's decisions.
Each copy took one of the possible choices, and the hand-written manager
finished the episode. Promising choices were then repeated 24 times with fresh
randomness, because the best of several lucky draws always looks good.

Of 24 promising decisions, two held up. Both are at the moment the bike is
picked up:

| situation | hand-written choice | best alternative |
|---|---|---|
| just back on the bike | drive off: 4 of 24, mostly killed nearby | wait: **23 of 24** |
| in the borrowed car beside the bike | get out: 2 of 24, mostly never on the bike | drive on: **20 of 24** |

Making either into a rule would not help: over all the sampled moments of the
same kind, waiting and driving on did no better than the usual choice. The
right decision depends on what is around the player, which is the kind of thing
a learned manager could pick up.

**Riding the bike slowly** was tested over whole episodes on new seeds. It
delivers 158 of 320 against 127 of 320 (p = 0.02). The bike throws its rider
less often (1.9 times instead of 2.6 per episode with the bike), and no time is
lost. The gain showed in both halves of the test, 78 against 61 and 80 against
66 of 160, but neither half would have settled it alone. The hand-written manager now
always does this; the other results in this chapter are from before the change.

**On new seeds that manager, riding at full speed, delivers 40%, not 49%.** The 39 of 80
above was measured on the five seeds used while fixing it. The gap could be
chance (p = 0.16), but 127 of 320 is the fairer number.

**What happens at the two moments.** Replaying them with the surroundings
logged explained both. Driving off at once rolls the bike a short way straight
ahead first, because the arrow is still on it; from there its route crosses two
cars standing in the road, and the rider is thrown beside them. Waiting lets
the arrow move on, and the bike starts on the planned route instead. At the
other moment the player, out of the borrowed car, walks into a car that has
stopped in the lane, and stays pinned against its side for the rest of the
episode.

**Pinned walks.** That last failure turned out to be common: over 320
episodes, players stood pinned for 200 steps or more 500 times, about a tenth of
all the time played, and in 69 of the 75 timeouts. The walker's way round an
obstacle was too short to clear a car and switched sides every try, undoing
itself. Making it turn square, go further each time and try each side twice
raised deliveries on new seeds from 73 to 92 of 160 (p = 0.04), with job 1
unchanged. Its first version went wrong near the phones: the longer sidestep
reached the neighbouring booth and answered job 1 in 61 of 320 episodes, so
before a job is held the walker keeps the old short sidestep.

## Job 3

This job needs things job 1 did not: driving gently, because bumps set the
bomb off, and running away once it is armed. Both were added as rules
triggered by the game's messages. After the explosion the police are alerted,
or time runs out, and no episode has reached the next target.

## Job 4

The arrow is what tells the manager where to go. In job 1 it points at the car
and then at the garage. In job 4 it points from the start at a
crane over the water, where the cabs must be brought, and nothing points at a
cab. The manager walked into the water in every episode of a first test.
Finding a cab without the arrow would be a new skill.

## What this settled

The options and the manager carry over as far as the arrow leads. They needed
a map of the whole city, and each job brought its own problems on top: a
vehicle that throws its rider, a cargo that explodes, a target with no arrow.
Those were fixed one by one, by hand. That does not scale, and it is the
argument for a learned manager ([chapter 9](09-open-problems.md)).
