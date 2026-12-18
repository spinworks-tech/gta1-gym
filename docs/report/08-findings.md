# 8. Findings

*[← other jobs](07-other-jobs.md) · [open problems →](09-open-problems.md)*

The conclusions, grouped by the question they answer, each with the chapter it
comes from.

## On flat policies (Q1)

**1. No flat policy finished the job.** Two PPO runs never answered a phone.
Five Dreamer runs learned to answer it and to reach the car, which no earlier
agent had done, but none delivered from where the car is parked or from the
opening. (Chapters 3, 4.)

**2. Every reward that could be earned repeatedly by moving was exploited.**
PPO shook in place, then got in and out of cars; Dreamer made the target flip
back and forth. Each trick used something the designer had not considered.
(Chapters 3, 4.)

**3. Removing the payment does not remove the habit.** PPO run 2 kept pressing
the get-in/get-out button after the bonus that taught it had faded to zero.
Making the action unavailable did work. (Chapters 3, 5.)

**4. A reward that cannot be exploited may also be too weak.** Paying only for
a new closest approach ended the tricks, but it pays nothing on a detour, and
the drive needs one. The same reward was enough over short legs with a planner
choosing them. (Chapters 4, 6.)

## On structure (Q2)

**5. Dividing the job into options solved it without training.** Deliveries
from all four starts went from 13 of 160 (Dreamer run 5) to 126 of 160 in the
first version and 304 of 320 in the latest. The comparison is not between
equals, since the options agent carries hand-written knowledge of the job.
(Chapter 5.)

**6. Options suit this game because it reveals when they are finished.** In a
vehicle or not, current position, current target: all are exact values in
memory. Games without such signals would have to learn them. (Chapters 1, 5.)

**7. Looking at what actually happened beat guessing.** Arrests were blamed on
pedestrians. The recordings showed one slow patrol car, and one rule about it
cut arrests from 12 to 2. (Chapter 5.)

**8. A better map saves time and avoids police, more clearly than it adds
deliveries.** Trips are 20% to 47% shorter and episodes with a wanted level
fall from 14 to 2 of 320. The gain in deliveries, 295 to 304, could be chance.
(Chapter 5.)

## On learned workers (Q3)

**9. A learned driver can match the hand-written one, with a hand-written
safety rule.** 299 against 297 of 320. Without the rule, the best version
delivers about as often but gets wanted in twice as many episodes (53 against
25). (Chapter 6.)

**10. Being better in practice did not mean being better in the job.** The
first learned driver beat the hand-written one on practice routes and lost to
it in the job, because practice rarely included the one situation that
mattered. (Chapter 6.)

## On other jobs (Q4)

**11. The options carry over as far as the arrow leads.** With a city-wide map
the same agent finishes job 2 in more than half of its episodes (92 of 160). Jobs 3 and 4 need
abilities it does not have. (Chapter 7.)

**12. The manager's decisions matter in job 2.** Random choices from the same
list deliver 9 of 80, the hand-written ones 39. At a few moments a different
decision turns an almost certain failure into an almost certain delivery, but
no fixed rule says when. (Chapter 7.)

## On method

**13. How episodes are sampled can change the conclusion.** Repeated identical
episodes made the first options result look half as good as it was. For job 2,
two lucky seeds made early versions look better than they were. (Chapters 2, 7.)

**14. Compare a shaped reward with the most it could honestly pay.** That check
exposed Dreamer's trick from the summary numbers, without watching a video.
(Chapter 4.)

**15. Check which goal was reached, not only that one was.** Random play of the
manager's list first seemed to finish job 2 in 25 of 80 episodes; 20 of those
were a different, easier job, and the corrected run still counted 3 taxi jobs.
(Chapter 7.)

**16. Test on episodes that were not used for development.** The hand-written
manager finishes job 2 in 49% of the episodes it was developed on and in 40% of
new ones. The gap may be chance, but the second number is the one to
beat. (Chapter 7.)

**17. Replay the decisive moments before learning anything.** The two decisions
where a different choice helped most both came down to a worker problem: a bike
pulling away towards stopped cars, and a walker pinned by one. Fixing the walker
helped more than any choice. (Chapter 7.)
