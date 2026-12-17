"""The manager behind a menu: a policy picks what to do next from a short
masked list, and the scripted manager's machinery carries it out (issue
#9, step 1). Waypoints stay with the planner; a policy never sees them.

  policy(mgr, st, mask, mid) -> item

`mask[item]` says whether the item can be picked now; `mid` is True when
the question comes while the last choice is still being carried out.
`scripted` is the teacher: through the menu it must play exactly the
episodes the scripted manager plays without it.

The policy is asked when
  - an option that is a whole choice ends (enter, take, exit, wait, pull
    out), or any leg fails, or the arrow moves;
  - the drive reaches the arrow's target, or a car to enter or to borrow
    comes within reach;
  - HOLD steps have passed since the last choice.
Otherwise the next waypoint leg of the same choice just follows.

Rules no policy can override: the police rule, the garage approach, the
job's own vehicles are never borrowed, a borrowed car slower than walking
is left, running from an armed bomb, and enter_exit exists only inside
enter, take and exit.
"""

import math
import random

from manager import (DRIVE, ENTER, EXIT, GOAL_MATCH, ITEMS, PULL_OUT, SLOW, TAKE1, TAKE2, TAKE3,
                     WAIT, WALK, ScriptedManager)
from options import IN_CAR

HOLD = 150                       # longest time between two choices
WHOLE = {ENTER, TAKE1, TAKE2, TAKE3, EXIT, WAIT, PULL_OUT}


def scripted(mgr, st, mask, mid):
  """The teacher. It never changes its mind in the middle of a leg."""
  return mgr.item if mid and mask[mgr.item] else ScriptedManager.pick(mgr, st)


def uniform(seed):
  """Any allowed item, at random: a floor, and a test of every item."""
  rng = random.Random(seed)
  return lambda mgr, st, mask, mid: rng.choice([i for i, ok in enumerate(mask) if ok])


class MenuManager(ScriptedManager):

  def __init__(self, *args, policy=scripted, **kw):
    super().__init__(*args, **kw)
    self.policy = policy
    self.item = self.answer = None
    self.choices = []

  def reset(self, info):
    super().reset(info)
    self.item = None             # the choice being carried out
    self.answer = None           # a new choice made in the middle of a leg
    self.t_item = 0              # when the policy was last asked
    self.offers = (False, False)   # enter / take were on the menu last time
    self.goal = None             # the arrow's goal at the last pick
    self.special = False         # carrying out a detour: ask again after it
    self.choices = []            # (t, item, mid, mask)

  def menu(self, st):
    """Which items can be picked now."""
    mask = [False] * len(ITEMS)
    if st['mode'] == IN_CAR:
      for i in (DRIVE, SLOW, PULL_OUT, EXIT, WAIT):
        mask[i] = True
    else:
      mask[WALK] = True
      mask[ENTER] = self._can_enter(st, self.final)
      for i in range(min(3, len(self._can_take(st, self.final)))):
        mask[TAKE1 + i] = True
    return mask

  def _ask(self, st, mask, mid=False):
    item = self.policy(self, st, mask, mid)
    assert mask[item], (ITEMS[item], mask)
    self.choices.append((self.t, item, mid, mask))
    self.t_item = self.t
    return item

  def pick(self, st):
    mask = self.menu(st)
    offers = (mask[ENTER], mask[TAKE1])
    new = any(now and not was for now, was in zip(offers, self.offers))
    self.offers = offers
    # A leg can end on the very step the arrow moves: a success, not a
    # preemption, so the log alone does not show the move.
    moved = self.goal is not None and math.dist(self.goal, self.final) > GOAL_MATCH
    self.goal = self.final
    if self.answer is not None:
      self.item, self.answer = self.answer, None
    elif (self.item is None or self.item in WHOLE or not mask[self.item] or new or moved
        or self.special or not self.log or self.log[-1][2] != 'success'
        or st['mode'] == IN_CAR and (self.reached or self.wrong_at is not None)
        or self.t - self.t_item >= HOLD):
      self.item = self._ask(st, mask)
    # These walks are detours with an end of their own.
    self.special = st['mode'] != IN_CAR and (
        self._fleeing(st) or self.wrong_at is not None)
    return self.item

  def _rechoose(self, st):
    """HOLD steps into a choice: ask again, and drop the running option
    only for a different item."""
    if self.t - self.t_item < HOLD or self.item is None:
      return False
    mask = self.menu(st)
    if not mask[self.item] or self.option.name == 'exit_car' and self.item != EXIT:
      return False               # a reflex is running (getting out)
    item = self._ask(st, mask, mid=True)
    if item == self.item:
      return False
    self.answer = item           # pick() takes it from here
    if item not in (DRIVE, SLOW):
      self.plan = []
    return True
