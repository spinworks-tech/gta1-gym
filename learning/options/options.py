"""Options for GTA1 with RAM-given termination, and scripted workers.

An option is an initiation set, a policy and a termination condition
(Sutton, Precup & Singh 1999). Here the termination is read straight out
of PS1 RAM, which is the part that is usually hard:

  walk_to(x, y)   on foot; succeeds within `radius` of the goal
  enter_car       on foot next to a car; succeeds when ctrl_mode goes 2 -> 0
  drive_to(x, y)  in a vehicle; succeeds within `radius` of the goal while
                  still in the vehicle; fails when ctrl_mode goes 0 -> 2

Each option also owns an action mask: inside drive_to, enter_exit (action
12) does not exist, which removes the attractor every run so far has
fallen into rather than trying to shape it away. The workers here are
scripted tank-style controllers on the same RAM features a learned worker
would see (heading, goal direction relative to heading, distance). A
learned worker replaces `act` and keeps the mask and the termination.

Facts these controllers rest on (measured 2026-12-01, frameskip 4):
  heading is 1024 per turn, 0 south, 256 east, 512 north, 768 west;
  turn_left RAISES it, turn_right lowers it;
  a car only turns while moving (10-25 heading units per step at speed);
  on foot a turn is 48-96 units per step and walking is ~2 units per step;
  a forward press that directly follows a reverse press is ignored for as
  long as it is held (the car sits at speed 0); one step with neither
  held re-arms it, so gear changes go through a COAST step.
"""

import math

# action indices from gta1env.ram.DEFAULT_ACTIONS
COAST, FWD, BACK, LEFT, RIGHT, FWD_L, FWD_R, BACK_L, BACK_R, BRAKE = range(10)
FIRE, FWD_FIRE, ENTER_EXIT, NEXT_WEAPON = 10, 11, 12, 13
ON_FOOT, IN_CAR = 2, 0

# The game's car records (found 2026-12-02 from job 1's car at 0x8001C258):
# 33 slots of 0x23C bytes from 0x8001BBA4, x and y as 16.16 at +0 / +4,
# heading (1024 per turn) at +0x84. Slot 3 is Jimmy's car, slot 7 the one
# parked beside the spawn point; traffic was seen in slots 12-21 and 30. A slot keeps its last position when
# its car despawns, so a listed car may not be there.
CAR_BASE, CAR_STRIDE, CAR_COUNT = 0x1BBA4, 0x23C, 33


def read_cars(ram):
  """[(slot, x, y, heading)] for every slot with a position on the map."""
  out = []
  for k in range(CAR_COUNT):
    o = CAR_BASE + k * CAR_STRIDE
    x = int.from_bytes(bytes(ram[o:o + 4]), 'little', signed=True) / 65536.0
    y = int.from_bytes(bytes(ram[o + 4:o + 8]), 'little', signed=True) / 65536.0
    if 256.0 < x < 16128.0 and 256.0 < y < 16128.0:
      out.append((k, x, y, int(ram[o + 0x84]) | int(ram[o + 0x85]) << 8))
  return out


# Car +0xCC (u16) is the model's sprite number, copied from the model
# record that +0xD4 points to. 0x49 is the police car: every officer seen
# got out of one, and slots 22-32 hold the 11 of them (most parked at the
# map edge; one patrols the job-1 route, and all 9 wanted levels logged
# over 24 drives from Jimmy's car started by rear-ending it).
CAR_SPRITE, POLICE_SPRITE = 0xCC, 0x49


def is_police(ram, slot):
  o = CAR_BASE + slot * CAR_STRIDE + CAR_SPRITE
  return (int(ram[o]) | int(ram[o + 1]) << 8) == POLICE_SPRITE


class CarTracker:
  """Velocity of every car slot over the last few steps, in world units
  per step: {slot: (vx, vy)}. Positions update unevenly (15, 31, 16 units
  on successive steps at a steady speed), so it averages over up to SPAN
  steps. A slot that jumps more than JUMP in a step (a car despawned and
  the slot reused elsewhere) starts again from there. Feed it every step,
  not only while one option runs."""
  SPAN, JUMP = 4, 40.0

  def __init__(self):
    self.hist = []

  def update(self, st):
    now = {k: (x, y) for k, x, y, _ in st.get('cars', ())}
    self.hist = (self.hist + [now])[-(self.SPAN + 1):]
    vel = {}
    for k, (x, y) in now.items():
      ox, oy, n = x, y, 0
      for snap in reversed(self.hist[:-1]):
        p = snap.get(k)
        if p is None or math.hypot(p[0] - ox, p[1] - oy) > self.JUMP:
          break
        ox, oy = p
        n += 1
      vel[k] = ((x - ox) / n, (y - oy) / n) if n else (0.0, 0.0)
    return vel


# The game's people (found 2026-12-02): 0xA8-byte records from 0x8002C6C8,
# x and y as 16.16 at +4 / +8 (so player_x at 0x8002C96C is slot 4's x),
# z at +0xC (0x00FE0000 on the ground, 0x00FEFFFF sitting in a car),
# sprite frame u16 at +0x14, heading u16 at +0x16, id u16 at +0x18, remap
# (palette) byte at +0x1A, target id u16 at +0x1E. Slots 0-3 hold car
# occupants and officers, 4 the player, 5 up walkers. Other data starts
# at slot 50; at most 21 slots were in use over 24 drives. Officers have
# ids 0xE0 and up (0xE6, 0xE8 seen); car occupants 0xC0-0xDF, walkers
# below 0xC0. As with cars, a slot keeps its last values after its ped
# despawns.
PED_BASE, PED_STRIDE, PED_COUNT, PLAYER_SLOT = 0x2C6C8, 0xA8, 50, 4
PED_IN_CAR = 0x00FEFFFF


def read_peds(ram):
  """[(slot, x, y, officer, in_car)] for every slot with a position on
  the map, the player's own slot excluded."""
  out = []
  for k in range(PED_COUNT):
    o = PED_BASE + k * PED_STRIDE
    x = int.from_bytes(bytes(ram[o + 4:o + 8]), 'little', signed=True) / 65536.0
    y = int.from_bytes(bytes(ram[o + 8:o + 12]), 'little', signed=True) / 65536.0
    if k == PLAYER_SLOT or not (256.0 < x < 16128.0 and 256.0 < y < 16128.0):
      continue
    z = int.from_bytes(bytes(ram[o + 0xC:o + 0x10]), 'little')
    pid = int(ram[o + 0x18]) | int(ram[o + 0x19]) << 8
    out.append((k, x, y, 0xE0 <= pid < 0x100, z == PED_IN_CAR))
  return out


# What the game tells us. Built from the env's info dict once per step.
def read(info, ram=None):
  st = _read(info, read_cars(ram) if ram is not None else [])
  st['police'] = [c for c in st['cars'] if is_police(ram, c[0])]
  if st['mode'] == IN_CAR:
    # The heading at 0x8002C97E freezes for stretches of 10-30 steps in a
    # car while the car goes on turning (18 of 140 steps in one borrowed
    # car); the car's own record does not.
    for _, x, y, h in st['cars']:
      if abs(x - st['x']) + abs(y - st['y']) < 16.0:
        st['heading'] = float(h)
        break
  return st


def _read(info, cars):
  return dict(
      cars=cars,
      x=float(info.get('ctrl_x', 0.0)), y=float(info.get('ctrl_y', 0.0)),
      mode=int(info.get('ctrl_mode', ON_FOOT)),
      heading=float(info.get('heading', 0.0)),
      target=(float(info.get('target_x', 0.0)), float(info.get('target_y', 0.0))),
      score=int(info.get('score', 0)), lives=int(info.get('lives', 0)),
      wanted=int(info.get('wanted', 0)),
      no_job=int(info.get('no_job', 1)), stage=int(info.get('mission_stage', 0)),
      message=info.get('message', '') or '',
      failed='FAILED' in (info.get('status_banner', '') or ''))


def face_angle(heading):
  """Facing as a world angle in the atan2(dy, dx) frame."""
  return math.radians(90.0 - 360.0 * heading / 1024.0)


def wrap(a):
  return (a + math.pi) % (2 * math.pi) - math.pi


def rel_angle(st, goal):
  """Goal bearing relative to the facing: negative = turn left."""
  dx, dy = goal[0] - st['x'], goal[1] - st['y']
  return wrap(math.atan2(dy, dx) - face_angle(st['heading']))


def dist(st, goal):
  return math.hypot(goal[0] - st['x'], goal[1] - st['y'])


FORWARD = {FWD, FWD_L, FWD_R, FWD_FIRE}
BACKWARD = {BACK, BACK_L, BACK_R}


def gear(a):
  return 1 if a in FORWARD else -1 if a in BACKWARD else 0


class Option:
  """Base: subclasses set `allowed` and implement `_act` / `_status`."""
  name = 'option'
  allowed = frozenset(range(14))

  def __init__(self, goal=None, radius=32.0, budget=600):
    self.goal = goal
    self.radius = radius
    self.budget = budget
    self.t = 0
    self.hist = []           # recent positions, for stuck detection

  def start(self, st):
    self.t = 0
    self.hist = [(st['x'], st['y'])]
    self.recover = 0
    self.last = COAST
    self.start_dist = dist(st, self.goal) if self.goal else 0.0
    self.best_dist = self.start_dist

  def step(self, st):
    """Returns (action, status); status in running / success / fail."""
    status = self.observe(st)
    if status != 'running':
      return COAST, status
    return self.choose(self._act(st)), 'running'

  # step() is observe() then choose(_act()). The learned worker's training
  # env (drive_env.py) calls the two halves itself, with the policy's
  # action in between, so training and deployment share this bookkeeping.
  def observe(self, st):
    """Record the new state; returns running / success / fail."""
    self.t += 1
    self.hist.append((st['x'], st['y']))
    del self.hist[:-12]
    if self.goal:
      self.best_dist = min(self.best_dist, dist(st, self.goal))
    status = self._status(st)
    if status == 'running' and self.t > self.budget:
      status = 'fail'
    return status

  def choose(self, a):
    """The action to send for a chosen one: masked, and with a release
    between reverse and forward."""
    assert a in self.allowed, (self.name, a)
    if gear(a) and gear(self.last) and gear(a) != gear(self.last):
      a = COAST            # release between reverse and forward
    self.last = a
    return a

  def velocity(self, st):
    """Units per step along the facing: negative = rolling backwards."""
    if len(self.hist) < 2:
      return 0.0
    (ax, ay), (bx, by) = self.hist[-2], self.hist[-1]
    f = face_angle(st['heading'])
    return (bx - ax) * math.cos(f) + (by - ay) * math.sin(f)

  def stop(self, st):
    """Action that brings a car to rest: throttle against the motion.
    (BRAKE is no use: it stops no faster than coasting, and held on a
    stopped car it reverses it.)"""
    v = self.velocity(st)
    return BACK if v > 2.0 else FWD if v < -2.0 else COAST

  def moved(self, n=6):
    if len(self.hist) <= n:
      return float('inf')
    a, b = self.hist[-1 - n], self.hist[-1]
    return math.hypot(a[0] - b[0], a[1] - b[1])


class WalkTo(Option):
  name = 'walk_to'
  allowed = frozenset({COAST, FWD, BACK, LEFT, RIGHT, FWD_L, FWD_R})
  wide = True    # the wider walk-round (run_scripted.py --no-walk-fix: the old one)

  def __init__(self, goal, radius=16.0, budget=1500, no_wander=False):
    super().__init__(goal, radius, budget)
    self.no_wander = no_wander

  def start(self, st):
    super().start(st)
    self.maneuver = []       # committed actions (stuck recovery)
    self.settle = 0
    self.bumps = 0
    self.held = 0            # steps spent holding back behind police

  def _status(self, st):
    if st['mode'] != ON_FOOT:
      return 'fail'
    return 'success' if dist(st, self.goal) <= self.radius else 'running'

  def _act(self, st):
    if (self.maneuver and self.maneuver[0] == FWD and self.no_wander
        and abs(rel_angle(st, self.goal)) > 0.9):
      # The blind walk-round must not wander off the last leg to a park
      # phone: they are 64 units apart, and 20 steps sideways answered
      # the neighbouring booth.
      self.maneuver = []
      self.settle = 10
      self.hist = self.hist[-1:]
    if self.maneuver:
      a = self.maneuver.pop(0)
      if not self.maneuver:
        self.settle = 10
        self.hist = self.hist[-1:]
      return a
    if self.settle:
      self.settle -= 1
    elif self.t > 6 and self.moved(5) < 3.0:
      # Blocked (a wall, or a car that stopped against us and honks).
      # Back away, then try walking round.
      self.bumps += 1
      if self.no_wander or st.get('no_job') or not self.wide:
        # Near the park phones a long sidestep can reach the wrong booth
        # (they are 64 units apart): 61 of 320 job 2 episodes did job 1.
        turn = LEFT if self.bumps % 2 else RIGHT
        self.maneuver = [BACK] * 8 + [turn] * 2 + [FWD] * 20
      else:
        # Square off and go further each time, twice to a side: a short
        # sidestep to alternating sides undid itself, and the flank of a
        # stopped car pinned players for hundreds of steps (job 2: about
        # 10% of all steps, in most timeouts).
        turn = LEFT if (self.bumps - 1) // 2 % 2 == 0 else RIGHT
        self.maneuver = [BACK] * 8 + [turn] * 4 + [FWD] * (20 + 10 * min(self.bumps - 1, 4))
      return self.maneuver.pop(0)
    rel = rel_angle(st, self.goal)
    if abs(rel) > 0.9:
      return LEFT if rel < 0 else RIGHT
    if abs(rel) > 0.3:
      return FWD_L if rel < 0 else FWD_R
    return FWD


class EnterCar(Option):
  """Walk up to the car at `goal` and press enter_exit until inside. If
  pressing does nothing (wrong side of the car), step around it."""
  name = 'enter_car'
  allowed = frozenset({COAST, FWD, BACK, LEFT, RIGHT, FWD_L, FWD_R, ENTER_EXIT})

  def __init__(self, goal, radius=40.0, budget=400):
    super().__init__(goal, radius, budget)
    self.walker = WalkTo(goal, radius)
    self.pressed = 0

  def start(self, st):
    super().start(st)
    self.walker.start(st)
    self.pressed = 0
    self.side = 0

  def _status(self, st):
    return 'success' if st['mode'] == IN_CAR else 'running'

  def _act(self, st):
    d = dist(st, self.goal)
    if d > self.radius:
      self.pressed = 0
      self.walker.t = self.t
      self.walker.hist = self.hist
      return self.walker._act(st)
    # Within reach: press; every 10 presses without effect, walk around.
    self.pressed += 1
    if self.pressed % 10 == 0:
      self.side += 1
    if self.side % 2 == 1 and self.pressed % 10 < 6:
      return FWD_L if self.side % 4 == 1 else FWD_R
    return ENTER_EXIT if self.pressed % 2 else COAST


SHOVE_STEPS = 20    # pushing a car ahead this long: pull out round it


class DriveTo(Option):
  name = 'drive_to'
  CORNER_REL, CORNER_SPEED = 0.9, 9.0
  # enter_exit is masked out: it is not an action inside drive_to.
  allowed = frozenset({COAST, FWD, BACK, LEFT, RIGHT, FWD_L, FWD_R,
                       BACK_L, BACK_R, BRAKE})

  def __init__(self, goal, radius=64.0, budget=400, slow_radius=200.0,
               cruise=9.0, patient=0.0, passable=True, avoid=False,
               police=False, max_speed=None):
    super().__init__(goal, radius, budget)
    # max_speed: lift off above this many units per step, everywhere (job
    # 3's truck is a bomb: "Too many bumps and they blow!").
    self.max_speed = max_speed
    # police: follow a police car that is ahead in our path instead of
    # running into it. Every wanted level in 24 logged drives from
    # Jimmy's car began as +10 for rear-ending the patrol car, 50-80 units
    # centre to centre, while it went our way at 0-16 units per step.
    self.police = police
    # passable: a waypoint that ends up beside or behind the car counts
    # as reached. Off for the points that square the car up on a door.
    self.passable = passable
    # avoid: steer round and lift off for a car in the lane ahead. Off by
    # default: over 40 episodes from Jimmy's car it changed nothing
    # (37/40 without, 35-37/40 with).
    self.avoid = avoid
    self.slow_radius = slow_radius
    self.cruise = cruise      # units per step allowed near the goal
    # Within `patient` units of the goal a blocked car keeps nosing
    # forward instead of backing out: a garage door takes ~80 steps to
    # open (the run-4 delivery sat at (7393, 6724) from step 26 to 101).
    self.patient = patient

  def start(self, st):
    super().start(st)
    self.maneuver = []       # committed actions
    self.turning = False     # the maneuver is a reverse turn (ends early)
    self.msteps = 0
    self.turns = 0
    self.settle = 0
    self.bumps = 0
    self.held = 0            # steps spent holding back behind police
    self.passing = False     # the maneuver pulls out round a stopped car
    self.shove = 0           # steps spent pushing a car ahead

  def _status(self, st):
    if st['mode'] != IN_CAR:
      return 'fail'
    d = dist(st, self.goal)
    if d <= self.radius:
      return 'success'
    # A waypoint (not a final goal) that is close but beside or behind
    # us has been passed: circling back to touch it is pointless (the
    # turning circle at speed is wider than the waypoint radius).
    if (self.passable and not self.patient and d <= 2 * self.radius
        and abs(rel_angle(st, self.goal)) > 1.4 and self.t > 3):
      return 'success'
    return 'running'

  def _act(self, st):
    rel = rel_angle(st, self.goal)
    d = dist(st, self.goal)
    # Positions update unevenly (15, 31, 16 units on successive steps at a
    # steady speed), so speed is averaged over three steps.
    speed = self.moved(3) / 3.0 if len(self.hist) > 3 else self.moved(1)
    # Reversing with the wheel turned swings the nose the other way from
    # a forward turn: forward-left raises the heading, reverse-left lowers
    # it. So to bring a goal on the left (rel < 0) round, reverse-right.
    rev_turn = BACK_R if rel < 0 else BACK_L
    fwd_turn = FWD_L if rel < 0 else FWD_R
    turn = LEFT if rel < 0 else RIGHT
    hold = self._hold(st, speed) if self.police else None
    if hold is not None:
      return hold
    if self.maneuver:
      a = self.maneuver.pop(0)
      self.msteps += 1
      if self.turning and abs(rel) < 1.3:
        # Half-way round: stop reversing. The forward turn finishes the
        # swing and the throttle kills the reverse momentum (a car that
        # reversed until aligned rolled 60 units back into the kerb).
        self.maneuver = []
      # (A pass stops while it switches from reverse to forward.)
      if self.msteps > (16 if self.passing else 5) and self.moved(4) < 3.0:
        self.maneuver = []       # blocked mid-maneuver: give up on it
      if not self.maneuver:
        self.passing = False
        self.settle = 8
        self.turning = False
        self.hist = self.hist[-1:]
      return a
    # Shoving: crawling with a car's tail just ahead in our lane, or with
    # the throttle held outside the slow zone. Job 2's borrowed cars
    # pushed a tanker along the bridge at 3-5 units per step for 250
    # steps until they burnt out; moving that much never reads as
    # blocked, and a tanker's record is ~95 units from its tail.
    ahead = self._ahead(st, 0.0, lane=20.0) if self.avoid else None
    self.shove = (self.shove + 1 if self.avoid and speed < 6.0 and (
        (ahead is not None and ahead[0] < 45.0)
        or (self.last in FORWARD and d > self.slow_radius)) else 0)
    if self.settle:
      self.settle -= 1
    elif self.shove > SHOVE_STEPS:
      self.shove = 0
      return self._pull_out(rel, ahead)
    elif self.t > 8 and self.moved(6) < 6.0 and d < self.patient:
      if abs(rel) > 0.25 and d > self.radius:
        # Blocked at the door and not square to it: the door does not
        # open for a car at an angle (190 steps at 36 degrees off, shut).
        # Back straight out and come in again steering.
        self.maneuver = [BACK] * 14
        self.msteps = 0
        return self.maneuver.pop(0)
      self.hist = self.hist[-7:]
      return FWD if self.t % 2 else COAST
    elif self.t > 8 and self.moved(6) < 6.0:
      self.bumps += 1
      blocker = self._ahead(st, 0.0, lane=40.0) if self.avoid else None
      if blocker is not None:
        return self._pull_out(rel, blocker)
      # Against something. Back straight out, or back out swinging the
      # nose toward the goal, alternately.
      self.maneuver = [BACK] * 8 if self.bumps % 2 else [rev_turn] * 10
      self.msteps = 0
      return self.maneuver.pop(0)
    if abs(rel) > 2.0 and speed < 6.0:
      # Goal behind and slow: turn round. Forward-first three-point turn
      # (swing the nose across the road, reverse while still swinging,
      # then drive off), alternating with a reverse-first turn when that
      # was blocked: Jimmy's car has another car parked against its tail,
      # and reversing into it only shoves it along.
      self.turns += 1
      if self.turns % 2:
        self.maneuver = [fwd_turn] * 10 + [rev_turn] * 14
      else:
        self.maneuver = [rev_turn] * 25
        self.turning = True
      self.msteps = 0
      return self.maneuver.pop(0)
    # Steering. A car at speed turns ~20 heading units (7 degrees) per
    # step, so small corrections are pulsed: turn on alternate steps.
    if abs(rel) > 0.5:
      steer = 2
    elif abs(rel) > 0.08:
      steer = 1 if self.t % 2 else 0
    else:
      steer = 0
    slow = d < self.slow_radius and speed > self.cruise
    # Only at speed: a slot keeps its position when its car despawns, and
    # steering round a car that is not there at walking pace gets nowhere.
    ahead = (self._ahead(st, speed)
             if self.avoid and d > self.patient and speed >= 4.0
             and not st.get('wanted') else None)   # wanted: do not lift off
    if ahead:
      # A car in our path. Steer to the side it is not on (toward the
      # goal's side when it is dead ahead), and lift off when it is close:
      # rear-ending a police car is how most arrests here started.
      f, lat = ahead
      left = (rel < 0) if abs(lat) < 6.0 else lat > 0
      if f < 28.0 + 3.0 * speed and speed > 3.0:
        return LEFT if left else RIGHT
      return FWD_L if left else FWD_R
    if slow:
      if speed > 1.6 * self.cruise and self.velocity(st) > 0:
        return BACK            # coasting sheds ~1 unit per step per 5 steps
      return turn if steer else COAST
    if abs(rel) > self.CORNER_REL and speed > self.CORNER_SPEED:
      # A sharp turn at speed: lift off and steer. Flat out, the turning
      # circle is ~250 units, wide enough to leave the road (one car
      # swung off the avenue at (6800, 7800) onto the railway at x 7130).
      return turn
    if self.max_speed is not None and speed > self.max_speed:
      return turn if steer else COAST
    return fwd_turn if steer else FWD

  HOLD_LANE, HOLD_GAP, HOLD_MAX = 60.0, 100.0, 120

  def _hold(self, st, speed):
    """Brake or coast behind a police car ahead in our path; None when
    there is none. Not once wanted (stopping gets us arrested), not while
    a maneuver runs, and not for more than HOLD_MAX steps per leg (a
    parked patrol car must not end the drive)."""
    if (st.get('wanted') or self.maneuver or self.held >= self.HOLD_MAX
        or speed < 1.0 and self.held == 0):
      return None
    face = face_angle(st['heading'])
    for _, cx, cy, h in st.get('police', ()):
      dx, dy = cx - st['x'], cy - st['y']
      dd = math.hypot(dx, dy)
      if dd < 12.0 or dd > self.HOLD_GAP + 10.0 * speed + self.HOLD_LANE:
        continue                 # our own car, or far away
      ang = wrap(math.atan2(dy, dx) - face)
      f, lat = dd * math.cos(ang), dd * math.sin(ang)
      oncoming = abs(wrap(face_angle(h) - face)) > 2.0
      if f <= 0.0 or abs(lat) > self.HOLD_LANE or oncoming:
        continue
      if f > self.HOLD_GAP + 10.0 * speed:
        continue                 # ahead, but far enough at this speed
      self.held += 1
      a = self.stop(st) if f < self.HOLD_GAP + 4.0 * speed else COAST
      self.hist = self.hist[-1:]   # holding still is not being stuck
      return a
    return None

  def _pull_out(self, rel, blocker):
    """Behind a stopped car (job 2's bridge jams: backing out straight
    and driving on rammed the same truck until the car burnt out). Back
    off, release, and pull out to the side it is not on."""
    lat = blocker[1] if blocker is not None else 0.0
    left = (rel < 0) if abs(lat) < 6.0 else lat > 0
    self.maneuver = [BACK] * 10 + [COAST] + [FWD_L if left else FWD_R] * 12
    self.msteps = 0
    self.passing = True
    return self.maneuver.pop(0)

  def _ahead(self, st, speed, lane=30.0):
    """(forward distance, lateral offset) of the nearest car in the lane
    ahead, lateral negative = to the left; None when the way is clear."""
    look = 50.0 + 5.0 * speed
    best = None
    for _, cx, cy, _ in st.get('cars', ()):
      dx, dy = cx - st['x'], cy - st['y']
      dd = math.hypot(dx, dy)
      if dd < 12.0 or dd > look + lane:      # ourselves, or far away
        continue
      ang = wrap(math.atan2(dy, dx) - face_angle(st['heading']))
      f, lat = dd * math.cos(ang), dd * math.sin(ang)
      if 0.0 < f < look and abs(lat) < lane and (best is None or f < best[0]):
        best = (f, lat)
    return best


class PullOut(Option):
  """Back off, release, and pull out to the side the nearest car ahead is
  not on (with none ahead: toward the goal). DriveTo._pull_out as an
  option of its own, for the menu's pull_out (issue #9)."""
  name = 'pull_out'
  allowed = DriveTo.allowed
  BACK_STEPS, OUT_STEPS = 10, 12

  def __init__(self, toward):
    super().__init__(None, 0.0, self.BACK_STEPS + self.OUT_STEPS + 1)
    self.toward = toward

  def start(self, st):
    super().start(st)
    ahead = DriveTo._ahead(self, st, 0.0, lane=60.0)
    lat = ahead[1] if ahead else 0.0
    left = rel_angle(st, self.toward) < 0 if abs(lat) < 6.0 else lat > 0
    self.out = FWD_L if left else FWD_R

  def _status(self, st):
    return ('fail' if st['mode'] != IN_CAR else
            'success' if self.t >= self.budget else 'running')

  def _act(self, st):
    return (BACK if self.t <= self.BACK_STEPS else
            COAST if self.t == self.BACK_STEPS + 1 else self.out)


class ExitCar(Option):
  """Get out of the vehicle: press enter_exit until ctrl_mode reads
  on-foot. Used when the arrow's target is reached in a vehicle that is
  not the one the job wants (e.g. a passing car taken to reach Jimmy's)."""
  name = 'exit_car'
  allowed = frozenset({COAST, FWD, BACK, ENTER_EXIT})

  def __init__(self, budget=90):
    super().__init__(None, 0.0, budget)

  def _status(self, st):
    return 'success' if st['mode'] == ON_FOOT else 'running'

  def _act(self, st):
    if len(self.hist) < 3 or self.moved(2) > 3.0:
      return self.stop(st)
    return ENTER_EXIT if self.t % 3 == 1 else COAST


class Wait(Option):
  """Coast for `budget` steps. The manager uses it to let the arrow
  settle after entering a vehicle before deciding the vehicle is the
  wrong one: the target lags the ctrl_mode flip by a few steps."""
  name = 'wait'
  allowed = frozenset({COAST, FWD, BACK})

  def __init__(self, budget=12):
    super().__init__(None, 0.0, budget)

  def _status(self, st):
    return 'success' if self.t >= self.budget else 'running'

  def _act(self, st):
    return self.stop(st)
