"""Learned drive_to worker (issue #8): features, network, and the option.

The worker sees what the scripted one sees, from RAM: its goal relative
to the car, its own speed, the cars around it (police flagged), the wanted
level, and an egocentric patch of the road map (which cells cars have been
driven on, since there are no pixels to see walls with). The same
`features` builds the observation in training (drive_env.py) and in
deployment (LearnedDriveTo under the scripted manager), from the same
Option bookkeeping, so the two cannot drift apart.

The action set is DriveTo.allowed, which is exactly actions 0-9 (no
enter_exit, no fire), so the policy's output index is the game action.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from options import DriveTo, IN_CAR, dist, face_angle, rel_angle, wrap

N_ACTIONS = 10                      # COAST .. BRAKE; see DriveTo.allowed
assert DriveTo.allowed == frozenset(range(N_ACTIONS))
N_CARS = 4                          # nearest other cars in the observation
CAR_RANGE = 250.0
# Road-map patch in the car's frame: forward -64 .. +224, lateral -128 ..
# +128, one sample per 32-unit cell.
PATCH_F = np.arange(-64.0, 225.0, 32.0)
PATCH_L = np.arange(-128.0, 129.0, 32.0)
CAR_V1, CAR_V2 = 6, 8               # per-car floats without / with velocity
PATCH = len(PATCH_F) * len(PATCH_L)
OBS_DIM_V1 = 16 + N_ACTIONS + CAR_V1 * N_CARS + PATCH   # run 1 and 2 checkpoints
OBS_DIM = 16 + N_ACTIONS + CAR_V2 * N_CARS + PATCH


def features(st, opt, roadmap, car_vel=True):
  """Observation for the option `opt` (a DriveTo) in state `st`, after
  opt.observe(st). Everything is in the car's own frame.

  car_vel: each car's velocity too, forward and lateral in our frame,
  from st['car_vel'] (options.CarTracker). Without it, run 1 rear-ended
  the job-1 patrol car: it saw where police cars were, not how fast they
  went. False builds the run 1/2 observation (OBS_DIM_V1)."""
  goal = opt.goal
  d = dist(st, goal)
  rel = rel_angle(st, goal)
  speed = opt.moved(3) / 3.0 if len(opt.hist) > 3 else opt.moved(1)
  speed = 0.0 if math.isinf(speed) else speed
  moved6 = opt.moved(6)
  moved6 = 30.0 if math.isinf(moved6) else min(moved6, 30.0)
  f = [
      math.sin(rel), math.cos(rel), min(d, 800.0) / 200.0,
      math.log1p(d / 32.0) / 4.0,
      opt.velocity(st) / 20.0, speed / 20.0, moved6 / 30.0,
      min(opt.t / max(opt.budget, 1), 1.0),
      opt.radius / 80.0, float(opt.passable), float(opt.patient > 0),
      min(opt.patient, 200.0) / 200.0, float(opt.slow_radius > 0),
      opt.cruise / 10.0 if opt.slow_radius > 0 else 0.0,
      min(st.get('wanted', 0), 4) / 4.0,
      float(st.get('mode', IN_CAR) == IN_CAR),
  ]
  last = [0.0] * N_ACTIONS
  if 0 <= opt.last < N_ACTIONS:
    last[opt.last] = 1.0
  f += last
  # Other cars: forward / lateral offset, relative heading, police flag,
  # then (car_vel) forward / lateral velocity.
  face = face_angle(st['heading'])
  c, s = math.cos(face), math.sin(face)
  police = {c[0] for c in st.get('police', ())}
  vels = st.get('car_vel', {}) if car_vel else None
  width = CAR_V2 if car_vel else CAR_V1
  near = []
  for k, cx, cy, h in st.get('cars', ()):
    dx, dy = cx - st['x'], cy - st['y']
    dd = math.hypot(dx, dy)
    if dd < 12.0 or dd > CAR_RANGE:       # our own car, or far away
      continue
    ang = wrap(math.atan2(dy, dx) - face)
    rh = wrap(face_angle(h) - face)
    row = [dd * math.cos(ang) / CAR_RANGE, dd * math.sin(ang) / CAR_RANGE,
           math.cos(rh), math.sin(rh), float(k in police), 1.0]
    if car_vel:
      vx, vy = vels.get(k, (0.0, 0.0))
      row += [(vx * c + vy * s) / 20.0, (vy * c - vx * s) / 20.0]
    near.append((dd, row))
  near.sort(key=lambda r: r[0])
  for i in range(N_CARS):
    f += near[i][1] if i < len(near) else [0.0] * width
  # Road map around the car.
  counts = roadmap.counts
  n = counts.shape[0]
  for fw in PATCH_F:
    for lat in PATCH_L:
      # lateral is to the left of the facing (atan2 frame: +90 degrees)
      x = st['x'] + fw * c - lat * s
      y = st['y'] + fw * s + lat * c
      i, j = int(x / 32.0), int(y / 32.0)
      f.append(float(0 <= i < n and 0 <= j < n and counts[i, j] > 0))
  return np.asarray(f, np.float32)


def layer_init(layer, std=math.sqrt(2), bias=0.0):
  nn.init.orthogonal_(layer.weight, std)
  nn.init.constant_(layer.bias, bias)
  return layer


class ActorCritic(nn.Module):

  def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, hidden=256):
    super().__init__()
    def trunk():
      return nn.Sequential(
          layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
          layer_init(nn.Linear(hidden, hidden)), nn.Tanh())
    self.pi = nn.Sequential(trunk(), layer_init(nn.Linear(hidden, n_actions), std=0.01))
    self.v = nn.Sequential(trunk(), layer_init(nn.Linear(hidden, 1), std=1.0))

  def value(self, obs):
    return self.v(obs).squeeze(-1)

  def logits(self, obs):
    return self.pi(obs)


class DrivePolicy:
  """A trained ActorCritic for inference on the CPU, one step at a time.
  Sampling uses its own seeded generator: unseeded, two evaluations of
  one checkpoint disagree (CLAUDE.md)."""

  def __init__(self, path, seed=0, greedy=False):
    torch.set_num_threads(1)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    self.net = ActorCritic(**ck.get('net_kw', {}))
    self.net.load_state_dict(ck['model'])
    self.net.eval()
    self.gen = torch.Generator().manual_seed(seed)
    self.greedy = greedy
    # Run 1/2 checkpoints were trained without car velocities.
    self.car_vel = self.net.pi[0][0].in_features == OBS_DIM

  @torch.no_grad()
  def __call__(self, obs):
    logits = self.net.logits(torch.from_numpy(obs)[None])[0]
    if self.greedy:
      return int(logits.argmax())
    p = torch.softmax(logits, -1)
    return int(torch.multinomial(p, 1, generator=self.gen))


class LearnedDriveTo(DriveTo):
  """drive_to with the learned policy in place of the scripted `_act`.
  Mask, termination, budget and the reverse/forward release are
  DriveTo's own.

  shield: the scripted police rule (DriveTo._hold, v3) overrides the
  policy while a police car is close ahead in our lane. Run 1's policy
  started every traced wanted level by rear-ending the job-1 patrol car
  at 15-18 units per step, 39-70 units behind it: it sees where police
  cars are but not how fast they go."""
  name = 'drive_to'

  def __init__(self, goal, policy, roadmap, shield=False, **kw):
    super().__init__(goal, **kw)
    self.policy = policy
    self.roadmap = roadmap
    self.shield = shield
    self.learned = True

  def _act(self, st):
    if self.shield:
      speed = self.moved(3) / 3.0 if len(self.hist) > 3 else self.moved(1)
      hold = self._hold(st, 0.0 if math.isinf(speed) else speed)
      if hold is not None:
        return hold
    return self.policy(features(st, self, self.roadmap,
                                getattr(self.policy, 'car_vel', True)))
