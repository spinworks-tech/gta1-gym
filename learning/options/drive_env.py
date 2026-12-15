"""Gymnasium env for training the drive_to worker (issue #8).

An episode starts in a car (the job-1 in-car savestates) and drives
routes: a destination 300-800 units away is sampled from the road map,
A* plans road waypoints to it, and the worker is handed one leg at a time
exactly as the scripted manager hands them out (same look-ahead skipping,
radius, budget, and "passed beside us" rule). A reached destination
draws the next one. Each leg is a DriveTo whose observe()/choose() do the
bookkeeping, so training sees what deployment sees.

Reward, per step:
  + SHAPE per unit of new closest approach to the current leg's goal.
    Goals come only from the plan, in order, and a plan only from a
    reached destination, so the shaping of an episode is bounded by the
    sum of its legs' start distances (logged as `ceiling`; compare).
  + LEG on a leg's success, + DEST on a destination.
  - WANTED per wanted level gained (rear-ending the patrol car is how the
    arrests on the job-1 route started).
  - follow_penalty x closing speed (units per step) on every step a police
    car is ahead in our lane inside v3's follow zone (DriveTo._hold's
    geometry) and we are gaining on it. A wanted level on its own is too
    rare a signal: runs 3-4 saw the patrol car's speed and still rear-ended
    it at three times its speed (84 of 90 wanted onsets). 0 by default.
  - CRASH and the episode ends on death, arrest (a position jump of 1500
    or more), leaving the car, or a leg failing (budget). Being put out at
    Dulli's door (job 1 delivered) ends it with no penalty. In deployment
    the manager replans after a failed leg; here that would hand out new
    goals for getting stuck, which the shaping would pay for.
"""

import math
import os
import sys

import gymnasium as gym
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, REPO):
  if p not in sys.path:
    sys.path.insert(0, p)

from drive_policy import N_ACTIONS, OBS_DIM, features  # noqa: E402
from manager import LEG_BUDGET, LOOKAHEAD, REACHED, WAYPOINT_RADIUS  # noqa: E402
from gta1env.ram import job_paid  # noqa: E402
from options import IN_CAR, CarTracker, DriveTo, dist, face_angle, read, wrap  # noqa: E402
from roadmap import CELL, Roadmap  # noqa: E402

STARTS = ['config/mission_states/job1_in_car.state',
          'config/mission_states/job1_route_near.state',
          'config/mission_states/job1_route_mid.state',
          'config/mission_states/job1_route_far.state',
          'config/mission_states/job1_route_1250.state',
          'config/mission_states/job1_route_1500.state',
          'config/mission_states/job1_route_1800.state']
GARAGE = (7328.0, 6688.0)           # no destinations here: it ends the job
# A car that stops at Dulli's door is taken in (job 1 delivered: the player
# is put out on foot at x 7368-7403, y 6688-6716). Routes pass the door, so
# that ends an episode without a penalty: it is not the worker's failure.
DOOR, DOOR_RADIUS = (7396.0, 6700.0), 60.0
# The manager's job-1 route ends at this point east of the garage (the
# scripted approach legs take over there). route_frac of the routes go to
# it, so the worker learns the job route and its patrol car (run 2).
JOB_VIA = (7600.0, 6840.0)
ARREST_JUMP = 1500.0
SHAPE, LEG, DEST, WANTED, CRASH = 0.01, 0.5, 1.0, 1.0, 3.0


def closing_on_police(st):
  """How fast (units per step) we gain on a police car that is ahead in
  our lane inside DriveTo._hold's follow zone; 0 when there is none, when
  we are not gaining, or once wanted. Velocities from st['car_vel']."""
  if st.get('wanted') or st['mode'] != IN_CAR:
    return 0.0
  vel = st.get('car_vel', {})
  own = next((k for k, x, y, _ in st.get('cars', ())
              if abs(x - st['x']) + abs(y - st['y']) < 16.0), None)
  ovx, ovy = vel.get(own, (0.0, 0.0))
  speed = math.hypot(ovx, ovy)
  face = face_angle(st['heading'])
  c, s = math.cos(face), math.sin(face)
  worst = 0.0
  for k, cx, cy, h in st.get('police', ()):
    dx, dy = cx - st['x'], cy - st['y']
    f, lat = dx * c + dy * s, dy * c - dx * s
    if (f <= 12.0 or abs(lat) > DriveTo.HOLD_LANE
        or f > DriveTo.HOLD_GAP + 10.0 * speed
        or abs(wrap(face_angle(h) - face)) > 2.0):
      continue
    pvx, pvy = vel.get(k, (0.0, 0.0))
    worst = max(worst, (ovx - pvx) * c + (ovy - pvy) * s)
  return worst


class DriveEnv(gym.Env):

  def __init__(self, seed=0, starts=STARTS, sticky=0.1, max_steps=2000,
               dest_range=(300.0, 800.0), route_frac=0.0, wanted_penalty=WANTED,
               follow_penalty=0.0):
    from gta1env.env import GTA1Config, GTA1Env
    os.chdir(REPO)
    self.env = GTA1Env(GTA1Config(
        frameskip=4, episode_steps=max_steps + 1000, noop_max=30,
        sticky_prob=sticky, grayscale=True, obs_width=64, obs_height=64,
        frame_stack=1, cash_scale=0, score_scale=0, death_penalty=0,
        distance_scale=0, novelty_scale=0, respawn_distance=0,
        reward_clip=1e9), seed=seed)
    self.env.set_boot_states(list(starts))
    self.ram = self.env.ram
    self.roadmap = Roadmap.load()
    self.max_steps = max_steps
    self.dest_range = dest_range
    self.route_frac = route_frac
    self.wanted_penalty = wanted_penalty
    self.follow_penalty = follow_penalty
    self.rng = np.random.default_rng(seed)
    c = self.roadmap.counts
    ij = np.argwhere((c >= 8) & self.roadmap.free)
    pts = (ij + 0.5) * CELL
    far = np.hypot(pts[:, 0] - GARAGE[0], pts[:, 1] - GARAGE[1]) > 300.0
    self.dests = pts[far]
    self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
    self.action_space = gym.spaces.Discrete(N_ACTIONS)

  # -- routes and legs, as the scripted manager does them ----------------

  def _new_route(self, st):
    pos = np.array([st['x'], st['y']])
    d = np.hypot(*(self.dests - pos).T)
    cand = self.dests[(d >= self.dest_range[0]) & (d <= self.dest_range[1])]
    if (self.route_frac and math.dist(tuple(pos), JOB_VIA) > self.dest_range[0]
        and self.rng.random() < self.route_frac):
      plan = self.roadmap.plan((st['x'], st['y']), JOB_VIA)
      if plan:
        self.plan = plan
        self.routes += 1
        return True
    for _ in range(20):
      if not len(cand):
        break
      dest = tuple(map(float, cand[self.rng.integers(len(cand))]))
      plan = self.roadmap.plan((st['x'], st['y']), dest)
      if plan:
        length = sum(math.dist(a, b) for a, b in zip([tuple(pos)] + plan, plan))
        if length < 3.0 * math.dist(tuple(pos), dest):
          self.plan = plan
          self.routes += 1
          return True
    return False

  def _new_leg(self, st):
    """The manager's in-car leg choice, for waypoint legs."""
    pos = (st['x'], st['y'])
    while len(self.plan) > 1 and (
        dist(st, self.plan[0]) < REACHED or (
            dist(st, self.plan[0]) < LOOKAHEAD
            and self.roadmap.clear_line(pos, self.plan[1]))):
      self.plan.pop(0)
    self.opt = DriveTo(self.plan[0], radius=WAYPOINT_RADIUS, budget=LEG_BUDGET,
                       slow_radius=0.0, patient=0.0)
    self.opt.start(st)
    self.best = dist(st, self.plan[0])
    self.ceiling += self.best
    return self.opt.observe(st)

  def _advance(self, st):
    """After a leg succeeded: next leg, or next route. Returns the bonus,
    or None when no route could be planned from here."""
    bonus = LEG
    for _ in range(8):
      if len(self.plan) > 1:
        self.plan.pop(0)
      else:
        bonus += DEST
        self.dests_reached += 1
        if not self._new_route(st):
          return None
      if self._new_leg(st) == 'running':
        return bonus
      bonus += LEG                 # already there (or past it)
      self.legs_ok += 1
    return bonus

  # -- gym API -----------------------------------------------------------

  def reset(self, seed=None, options=None):
    for _ in range(5):
      _, info = self.env.reset()
      self.tracker = CarTracker()
      st = read(info, self.ram)
      st['car_vel'] = self.tracker.update(st)
      self.t = 0
      self.routes = self.dests_reached = self.legs_ok = 0
      self.shaping = self.ceiling = self.driven = 0.0
      self.wanted_gained = 0
      self.follow_cost = 0.0
      self.acts = np.zeros(N_ACTIONS, np.int64)
      if st['mode'] == IN_CAR and self._new_route(st):
        self._new_leg(st)
        self.prev = st
        return features(st, self.opt, self.roadmap), {}
    raise RuntimeError('no in-car start with a route')

  def step(self, action):
    a = self.opt.choose(int(action))
    _, _, dead, trunc, info = self.env.step(a)
    ran = self.env._last_action        # sticky actions repeat the last one
    self.opt.last = ran
    if 0 <= ran < N_ACTIONS:
      self.acts[ran] += 1
    st = read(info, self.ram)
    st['car_vel'] = self.tracker.update(st)
    prev, self.prev = self.prev, st
    self.t += 1
    jump = math.hypot(st['x'] - prev['x'], st['y'] - prev['y'])
    arrested = not dead and jump >= ARREST_JUMP
    if not dead and not arrested:
      self.driven += jump
    reward, end = 0.0, None
    gained = max(0, st['wanted'] - prev['wanted'])
    self.wanted_gained += gained
    reward -= self.wanted_penalty * gained
    if self.follow_penalty:
      cost = self.follow_penalty * closing_on_police(st)
      reward -= cost
      self.follow_cost += cost
    status = self.opt.observe(st)
    d = dist(st, self.opt.goal)
    if d < self.best and not arrested:
      reward += SHAPE * (self.best - d)
      self.shaping += SHAPE * (self.best - d)
      self.best = d
    if dead:
      end = 'died'
    elif arrested:
      end = 'arrested'
    elif st['mode'] != IN_CAR:
      paid = job_paid(st['score'] - prev['score'], prev['no_job'])
      end = 'delivered' if paid or dist(st, DOOR) < DOOR_RADIUS else 'left_car'
    elif status == 'fail':
      end = 'leg_failed'
    elif status == 'success':
      self.legs_ok += 1
      bonus = self._advance(st)
      if bonus is None:
        end = 'no_route'
      else:
        reward += bonus
    terminated = end is not None and end != 'no_route'
    if terminated and end != 'delivered':
      reward -= CRASH
    truncated = not terminated and (end == 'no_route' or trunc
                                    or self.t >= self.max_steps)
    info = {}
    if terminated or truncated:
      info['episode_stats'] = dict(
          length=self.t, end=end or 'timeout', legs_ok=self.legs_ok,
          dests=self.dests_reached, shaping=round(self.shaping, 3),
          ceiling=round(self.ceiling * SHAPE, 3), driven=round(self.driven, 1),
          wanted_gained=self.wanted_gained,
          follow_cost=round(self.follow_cost, 3), acts=self.acts.tolist())
    obs = features(st, self.opt, self.roadmap)
    return obs, reward, terminated, truncated, info

  def close(self):
    self.env.close()
