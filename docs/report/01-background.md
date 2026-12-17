# 1. Background: the game, the job, the plan

*[front page](README.md) · [next chapter →](02-groundwork.md)*

## The game

*Grand Theft Auto* (1997) is an open city seen from above. The player walks,
takes cars, and earns money. The money is the score on screen. It comes from
jobs, and also from damage done along the way: running people over,
explosions, wrecked cars.

Jobs come from telephones. The game opens with the player on foot and one
hint: *"Answer the South Park phones to get jobs."* A yellow arrow points at
the current objective, first the phones, then whatever the job needs next.

![The opening: on foot, the arrow pointing at the phones](../images/ram/start_no_job.png)

*The first controllable frame. The caption bar under the picture shows the
values read from the console's memory in the same frame.*

## The job

The first phone gives job 1, the main test in this report:

| step | straight line | actual route | paid |
|---|---|---|---|
| walk to the phone and answer it | 1,500 units | about 3,800 | — |
| walk to Jimmy's car and get in | 3,800 units | about 5,600 | $5,000 |
| drive it into Dulli's garage | 3,400 units | about 8,700 | **$20,000** |

*(Routes: averages over four recorded deliveries on the first road map. A city
block is 64 units.)*

A successful run takes 3,000 to 4,000 decisions. Three other phones stand
beside the first, each with its own job (chapter 7).

## Why it is hard

- **The reward is sparse and deep.** Two payments in thousands of steps. The
  first is far beyond what random play reaches: in 40 episodes from the
  opening, random play never answered a phone.
- **There is an easier, unrelated reward.** Causing damage pays a little, often.
  An agent that learns from the score learns that first.
- **The city is in the way.** Roads bend away from the target, so the straight
  line to the goal is blocked by walls, fences, a river and a live railway.
- **One button can undo everything.** The same button gets into and out of a
  car. Pressed by accident while driving, it ends the drive.
- **The city reacts.** Traffic blocks the road. Hitting a police car gets the
  player wanted, and an arrest ends the job.

## The tools

**Reinforcement learning (RL)** trains an agent from reward by trial and
error. Two kinds are used here as *flat* policies, one network choosing a
button at every step:

- **PPO** (Schulman et al., 2017) improves a policy directly from its own
  recent play. It is a common, simple baseline.
- **Dreamer** (Hafner et al., 2023) first learns a model of how the game
  responds, then trains the policy inside that model, which needs less play.
  The variant used here, [Dreamer-CDP](https://arxiv.org/abs/2603.07083),
  does not have to reconstruct the screen.

An **option** (Sutton, Precup & Singh, 1999) is an action that lasts: a
*policy* together with a *termination condition* that says when it is over.
With options the agent can decide "drive to that corner" instead of "press
left".

**OaK**, *Options and Knowledge*, is Richard Sutton's name for an agent that
discovers its own options, learns models of them, and plans with those
models. It belongs to the
[Alberta Plan](https://arxiv.org/abs/2208.11173) (Sutton, Bowling & Pilarski,
2022). This project uses only the options part: the options are chosen by
hand, and no models of them are learned.

### Why options fit this game

The usual difficulty with options is knowing when one has finished. Here the
game says so. One byte in memory tells whether the player is in a vehicle;
others give the position and the arrow's target. "Got into the car" and
"reached the corner" are exact tests, with nothing to train.

Options also address each difficulty above. The long job becomes many short
tasks. Detours become the manager's decision, so a worker only ever has a
nearby goal. And the get-out button can be removed from the drive altogether.

## The four questions

1. **Q1 flat policies.** Can one policy learn the job from reward read out of
   the game's memory? (Chapters 3, 4)
2. **Q2 structure.** What does splitting the job into options add, before
   anything is learned? (Chapter 5)
3. **Q3 learned workers.** Can a learned worker replace a hand-written one?
   (Chapter 6)
4. **Q4 other jobs.** Do the same options carry over to jobs they were not
   built for? (Chapter 7)

All of them need a reward, a description of the game's state, and a fair way
to measure success. None of the three came with the game.
[Chapter 2](02-groundwork.md) builds them.
