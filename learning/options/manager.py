"""Scripted manager: follow the arrow with options.

Each step it reads RAM, decides which option should run (walk_to the
arrow target on foot, enter_car beside it, drive_to road waypoints toward
it in a vehicle) and lets that option pick the primitive action from its
own masked action set. Driving legs come from `Roadmap.plan` (positions
other policies drove, A*), so detours are the manager's job and the
worker only ever has a nearby goal.

The manager is judged on game reward only: job pay (score jump >= PAY)
ends the episode as a success; death, arrest and MISSION FAILED end it as
failures. No shaping exists at this level, so there is nothing to farm.
"""

import math

from options import (COAST, IN_CAR, ON_FOOT, DriveTo, EnterCar, ExitCar,
                     Wait, WalkTo, dist, read)
from roadmap import Roadmap

ROW_MID = (7935.0, 8736.0)       # see embodied/envs/gta1.py
ROW_RADIUS = 250.0
BOOTHS = [(7855 - 12.0, 8722 + 12.0), (7919 - 12.0, 8722 + 12.0),
          (7983 - 12.0, 8722 + 12.0), (8047 - 12.0, 8722 + 12.0)]
# Dulli's garage is entered through its east face: the last legs go via a
# point on the road east of it, then a close waypoint that squares the
# car up on the door's centre line (a run-4 delivery crossed (7393, 6724)
# -> (7368, 6688); cars arriving at y 6665 or y 6760 wedge on the frame),
# then the door. Keyed by the arrow target.
APPROACH = {(7328.0, 6688.0): ((7620.0, 6712.0), (7470.0, 6700.0), (7328.0, 6692.0))}
PAY = 15000
ARREST_JUMP = 1500.0
GOAL_MATCH = 128.0           # a target that moves further is a new goal
WAYPOINT_RADIUS = 80.0
LOOKAHEAD = 140.0
WALK_LOOKAHEAD = 48.0
LEG_BUDGET = 300
WAIT_STEPS = 60              # the arrow leaves Jimmy's car ~25 steps after entry


class ScriptedManager:

  def __init__(self, roadmap=None):
    self.roadmap = roadmap or Roadmap.load()
    self.option = None
    self.plan = []
    self.log = []            # (option name, goal, status, steps)

  def reset(self, info):
    st = read(info)
    self.option, self.plan = None, []
    self.log = []
    self.prev = st
    self.start_score = st['score']
    self.legs_failed = 0
    self.final = None        # the arrow goal the current option serves
    self.reached = False     # final goal reached in a vehicle, no pay
    self.waited = False
    self.exited = False

  def final_goal(self):
    approach = APPROACH.get(tuple(self.final))
    return approach[-1] if approach else self.final

  @staticmethod
  def goal_of(st):
    """The arrow target, or the nearest booth zone while it cycles."""
    t = st['target']
    if math.hypot(t[0] - ROW_MID[0], t[1] - ROW_MID[1]) < ROW_RADIUS:
      return min(BOOTHS, key=lambda b: math.hypot(b[0] - st['x'], b[1] - st['y']))
    return t

  def outcome(self, st, dead):
    """Episode-level result from game state, or None while it runs."""
    if st['score'] - self.prev['score'] >= PAY:
      return 'paid'
    if dead:
      return 'died'
    if dist(st, (self.prev['x'], self.prev['y'])) >= ARREST_JUMP:
      return 'arrested'
    if st['failed'] and not self.prev['failed']:
      return 'failed'
    return None

  def _choose(self, st):
    goal = self.goal_of(st)
    if self.final is None or dist(st, goal) > 0 and math.hypot(
        goal[0] - self.final[0], goal[1] - self.final[1]) > GOAL_MATCH:
      self.plan, self.reached, self.waited = [], False, False
      self.exited = False
    self.final = goal
    if st['mode'] == IN_CAR and self.reached:
      # At the target in a vehicle and the arrow has not moved on: it
      # wants us on foot (e.g. the target is another car). Wait first: the
      # target lags a ctrl_mode flip by a few steps, and the door of a
      # garage takes time to open.
      if not self.waited:
        self.waited = True
        return Wait(budget=WAIT_STEPS)
      if not self.exited:
        self.exited = True
        return ExitCar()
      # Already tried on foot and the arrow still points here: it wants
      # the vehicle itself at the target (a garage): nose in and wait.
      return DriveTo(self.final_goal(), radius=8.0, budget=LEG_BUDGET,
                     slow_radius=200.0, patient=200.0)
    if st['mode'] == ON_FOOT:
      if not st['no_job'] and dist(st, goal) <= 48.0:
        self.plan = []
        return EnterCar(goal)
      # Walk along the roads too: buildings block straight lines.
      if not self.plan or self.plan[-1] != goal:
        self.plan = (self.roadmap.plan((st['x'], st['y']), goal) or []) + [goal]
      while len(self.plan) > 1 and dist(st, self.plan[0]) < WALK_LOOKAHEAD:
        self.plan.pop(0)
      last = len(self.plan) == 1
      return WalkTo(self.plan[0], radius=(10.0 if st['no_job'] else 40.0)
                    if last else 24.0, budget=400 if not last else 1500)
    # In a vehicle: plan road waypoints to the target once, then follow.
    approach = APPROACH.get(tuple(goal))
    final = approach[-1] if approach else goal
    if not self.plan or self.plan[-1] != final:
      via = approach[0] if approach else goal
      wps = self.roadmap.plan((st['x'], st['y']), via) or [via]
      self.plan = wps + list(approach[1:] if approach else [])
    # Skip waypoints already near or behind us: aim at the first one
    # beyond LOOKAHEAD (the last one is always kept).
    while len(self.plan) > 1 and dist(st, self.plan[0]) < LOOKAHEAD:
      self.plan.pop(0)
    last = len(self.plan) == 1
    if last and dist(st, self.plan[0]) <= 48.0:
      self.reached = True
      return self._choose(st)
    # Only the final leg slows down: waypoint legs are ~100 units, shorter
    # than the slow radius, and a car held at crawling speed cannot steer.
    return DriveTo(self.plan[0], radius=48.0 if last else WAYPOINT_RADIUS,
                   budget=LEG_BUDGET if not last else 2 * LEG_BUDGET,
                   slow_radius=200.0 if last else 0.0,
                   patient=160.0 if last else 0.0)

  def act(self, info):
    st = read(info)
    if self.option is not None:
      a, status = self.option.step(st)
      goal = self.goal_of(st)
      if status == 'running' and self.final is not None and math.hypot(
          goal[0] - self.final[0], goal[1] - self.final[1]) > GOAL_MATCH:
        status = 'preempted'   # the arrow moved on (job phase changed)
      if status == 'running':
        self.prev = st
        return a
      self.log.append((self.option.name, self.option.goal, status, self.option.t))
      if status == 'fail':
        self.legs_failed += 1
        if self.option.name in ('drive_to', 'walk_to'):
          self.plan = []           # replan from where we got stuck
    self.option = self._choose(st)
    self.option.start(st)
    a, status = self.option.step(st)
    self.prev = st
    return a if status == 'running' else COAST
