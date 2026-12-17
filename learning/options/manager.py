"""Scripted manager: follow the arrow with options.

Each step it reads RAM, decides which option should run (walk_to the
arrow target on foot, enter_car beside it, drive_to road waypoints toward
it in a vehicle) and lets that option pick the primitive action from its
own masked action set. Driving legs come from `Roadmap.plan` (positions
other policies drove, A*), so detours are the manager's job and the
worker only ever has a nearby goal.

The manager is judged on game reward only: job pay (a score jump >= PAY
while a job is held, gta1env.ram.job_paid) ends the episode as a success;
death, arrest and MISSION FAILED end it as failures. No shaping exists at
this level, so there is nothing to farm.
"""

import math

from gta1env.ram import JOB_PAY as PAY, job_paid
from options import (CarTracker, COAST, IN_CAR, ON_FOOT, DriveTo, EnterCar, ExitCar,
                     PullOut, Wait, WalkTo, dist, face_angle, read)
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
# The road comes up from the south along x ~7600 at 20 units per step: the
# first point slows the car before the turn, the second squares it up
# (the door stays shut for a car 36 degrees off west), the third is inside.
APPROACH = {(7328.0, 6688.0): ((7600.0, 6840.0), (7500.0, 6702.0), (7328.0, 6692.0))}
BOOTH_SET = set(BOOTHS)
# The opening walk comes from the west. Along the booths' own pavement
# row (y ~8736) it answers the first booth it passes: a booth answers
# within ~35 units in x, down to y ~8755. A pinned booth is reached along
# y 8850 from a point west of the row, then straight up, and the two
# approach points are walked to tightly (a 24-unit radius cut corners
# onto booth 1 at y 8816).
BOOTH_BELOW = 8850.0             # not a cell centre (16 mod 32): tests below key on it
BOOTH_ENTRY = (7760.0, BOOTH_BELOW)
BOOTH_VIA_RADIUS = 12.0
STRICT_RADIUS = 36.0         # approach points are driven to, not passed
TAKE_MIN = 500.0             # on foot further than this from the goal: take a car
TAKE_RANGE = 300.0           # ... if one is standing this close
TAKE_STILL = 15              # steps a car must have stood still to count
TAKEN_STOP = 90.0            # leave a taken car this far short of the goal
TAKEN_SLOW = 300.0           # ... and drive its last leg from this far
# A taken car that moves slower than walking (~2 units per step) is
# abandoned and banned, and no other car is taken for a while, so the
# walk clears the jam first. Job 2 from the opening: taken cars stood
# wedged against traffic for 2,000+ steps (a bus at (10640, 4576)), or
# rammed a stuck truck on the y ~2960 bridge until they burnt out.
SLOW_STEPS = 200
SLOW_DIST = 300.0
NO_TAKE_STEPS = 300
# The jobs' own vehicles, where they stand: never taken as transport.
# Job 2 from the opening took job 3's bomb truck (10208, 8544) and blew
# up in it. Job 1: Jimmy's car; job 2: the bike (mission.ini).
JOB_CARS = ((10720.0, 6240.0), (3488.0, 2144.0), (10208.0, 8544.0))
JOB_CAR_RADIUS = 96.0
WRONG_FAR = 48.0             # board from this far beyond the arrow's vehicle
ARREST_JUMP = 1500.0
GOAL_MATCH = 128.0           # a target that moves further is a new goal
WAYPOINT_RADIUS = 80.0
LOOKAHEAD = 140.0
REACHED = 56.0               # a waypoint this close is behind us
WALK_LOOKAHEAD = 48.0
LEG_BUDGET = 300
WAIT_STEPS = 60              # the arrow leaves Jimmy's car ~25 steps after entry
# Just boarded the vehicle the arrow points at: drive this far ahead
# while the arrow catches up instead of parking. Job 2's bike, parked
# for the wait among the Angels, was lost 28 steps in (the arrow left
# it at ~33), and the player killed while trying to get back on.
# At full speed: rolling at 3 units per step let the Angels catch up
# (4 of 8 died). If it arrives before the arrow moves, the usual wait
# and exit follow; getting out at once lost job 1 deliveries.
PULL_AWAY = 200.0
# Job 3's truck carries a bomb ("Head to South No Law Precinct. The bomb
# will arm when you get there."; "Take it easy with vehicles packed with
# explosives. Too many bumps and they blow!"). Once a message mentions
# it, drive slowly and steer round the cars ahead for the rest of the
# episode. Unless the truck was only taken as transport (job 2 from the
# opening took it from its spot and blew up in it): then get out and
# ban it.
# Near the arrow's vehicle and near water, a player on its passenger side
# walks to its driver's door before entering. Job 3's truck faces north
# with its door on the west; the player came at it from the east, over a
# strip of pavement by the water at x ~10304, and was pushed in (4 of 8
# drowned there). Only by water: circling Jimmy's car to its door shoved
# it to face a wall, and the drive stalled (job 1 accepted 76 -> 73/80).
DOOR_NEAR = 120.0
DOOR_OFFSET = 40.0
DOOR_RADIUS = 12.0
# "Move ya sorry ass, before she blows!": get out and run. Players who
# stood by the truck died in the blast (3 of 3).
FLEE_WORDS = ('she blows',)
FLEE_DIST = 300.0
FLEE_STEPS = 200
CAREFUL_WORDS = ('bomb', 'explosives')
CAREFUL_SPEED = 8.0
SLOW_SPEED = 12.0            # menu item drive_slow (full throttle is ~20)
# Job 2's bike throws its rider at full speed. Ridden to Diego's garage at
# drive_slow it is delivered in 158 of 320 episodes instead of 127.
DIEGO = (7072.0, 544.0)


# The menu a manager picks from (issue #9): what to do next, not where to
# drive; waypoints stay with the planner. menu.py has the manager that
# asks a policy; ScriptedManager.pick is the scripted answer.
WALK, ENTER, TAKE1, TAKE2, TAKE3, DRIVE, SLOW, PULL_OUT, EXIT, WAIT = range(10)
ITEMS = ('walk', 'enter', 'take1', 'take2', 'take3', 'drive', 'drive_slow',
         'pull_out', 'exit', 'wait')


class ScriptedManager:

  def __init__(self, roadmap=None, ram=None, take_cars=True, police=True,
               worker=None, shield=False, booth=0, walkmap=None,
               slow_bike=True):
    self.booth = booth       # which park phone to answer (0 = job 1, west)
    self.roadmap = roadmap or Roadmap.load()
    self.careful = False
    self.door_ok, self.door_walk, self.bomb = True, False, None
    self.t = self.t_bomb_at = 0
    self.message = ''
    self.taken = False
    self.wrong_at = None
    self.tracker = CarTracker()
    self.taken_track = []
    self.no_take_until = 0
    self.walkmap = walkmap or self.roadmap
    self.police = police     # drive_to follows police cars (needs ram)
    # worker: a drive_policy.DrivePolicy that drives the road-waypoint
    # legs (issue #8). The final leg and the garage approach stay scripted.
    self.worker = worker
    self.shield = shield     # the v3 police rule overrides the worker
    self.ram = ram           # env.ram, for the car records; None = no cars
    self.take_cars = take_cars
    self.option = None
    self.slow = False        # menu item drive_slow: cap the speed
    self.slow_bike = slow_bike   # ride job 2's bike to Diego's at drive_slow
    self.plan = []
    self.log = []            # (option name, goal, status, steps)

  def reset(self, info):
    self.tracker = CarTracker()
    st = read(info, self.ram)
    st['car_vel'] = self.tracker.update(st)
    self.option, self.plan = None, []
    self.log = []
    self.prev = st
    self.start_score = st['score']
    self.legs_failed = 0
    self.final = None        # the arrow goal the current option serves
    self.reached = False     # final goal reached in a vehicle, no pay
    self.waited = False
    self.exited = False
    self.boarded = False     # entered the arrow's own vehicle, arrow not moved yet
    self.pulled = False      # pulled away from the boarding spot for this goal
    self.still = {}          # car slot -> (x, y, steps it has not moved)
    self.banned = set()      # slots that could not be entered
    self.taking = None       # slot enter_car is going for
    self.taken = False       # in a car that is not the job's
    self.cars_taken = 0
    self.careful = False     # carrying a bomb: slow, steer round cars
    self.door_ok = True      # walking to a vehicle's door has not failed
    self.door_walk = False
    self.wrong_at = None     # got into the wrong car here: get out, go round
    self.bomb = None         # where the armed bomb is, once it is
    self.t = 0
    self.t_bomb_at = 0
    self.message = ''        # last message seen (careful keys on new ones)
    self.taken_track = []    # positions while in a taken car, one per step
    self.no_take_until = 0   # t before which no car is taken

  def _watch_cars(self, st):
    for k, x, y, _ in st['cars']:
      px, py, n = self.still.get(k, (x, y, -1))
      if n < 0:
        n = TAKE_STILL - 4     # first sight: a few steps settle it
      self.still[k] = (x, y, n + 1 if abs(x - px) + abs(y - py) < 1.0 else 0)

  def _pick_car(self, st, goal):
    """Nearest car that is standing still within reach, or None."""
    return next(iter(self._standing_cars(st, goal)), None)

  def _standing_cars(self, st, goal):
    """[(distance, slot, (x, y))] of the cars that may be taken, nearest
    first (slot order on a tie)."""
    out = []
    for k, x, y, _ in st['cars']:
      d = dist(st, (x, y))
      if (k in self.banned or d > TAKE_RANGE or d < 4.0
          or self.still.get(k, (0, 0, 0))[2] < TAKE_STILL
          or math.hypot(x - goal[0], y - goal[1]) < 64.0
          or any(math.hypot(x - jx, y - jy) < JOB_CAR_RADIUS for jx, jy in JOB_CARS)):
        continue
      out.append((d, k, (x, y)))
    return sorted(out, key=lambda c: c[0])

  def _wrong_car(self, st, goal):
    """In a vehicle while the arrow points at a different car: this one
    is only transport. Driving it up to the target would ram the job's
    car (one pushed Jimmy's 570 units down the road, arrow and all)."""
    own = target = None
    for k, x, y, _ in st['cars']:
      if abs(x - st['x']) + abs(y - st['y']) < 16.0:
        own = k
      if abs(x - goal[0]) + abs(y - goal[1]) < 48.0 and (
          target is None or k != own):
        target = k
    if not st['cars']:
      return self.taken          # no car records: trust the flag
    return target is not None and target != own

  def final_goal(self):
    approach = APPROACH.get(tuple(self.final))
    return approach[-1] if approach else self.final

  def goal_of(self, st):
    """The arrow target, or the chosen booth while it cycles over the row.
    Each booth is a different job (the fourth one's first target is at
    (864, 14112)); booth 0 (west) is job 1."""
    t = st['target']
    if math.hypot(t[0] - ROW_MID[0], t[1] - ROW_MID[1]) < ROW_RADIUS:
      return BOOTHS[self.booth]
    return t

  def outcome(self, st, dead):
    """Episode-level result from game state, or None while it runs."""
    if job_paid(st['score'] - self.prev['score'], self.prev['no_job'], PAY):
      return 'paid'
    if dead:
      return 'died'
    if dist(st, (self.prev['x'], self.prev['y'])) >= ARREST_JUMP:
      return 'arrested'
    if st['failed'] and not self.prev['failed']:
      return 'failed'
    return None

  def _choose(self, st):
    """The next option: sync to the arrow, pick a menu item, carry it out."""
    self._sync(st)
    return self._run(self.pick(st), st)

  def _sync(self, st):
    """Follow the arrow; a goal that moved is a new phase."""
    goal = self.goal_of(st)
    if self.final is None or dist(st, goal) > 0 and math.hypot(
        goal[0] - self.final[0], goal[1] - self.final[1]) > GOAL_MATCH:
      self.plan, self.reached, self.waited = [], False, False
      self.exited = self.boarded = self.pulled = False
    self.final = goal
    if st['mode'] == ON_FOOT:
      self.taken = self.boarded = False
      self.taking = None

  def _at_phones(self, goal):
    return math.hypot(goal[0] - ROW_MID[0], goal[1] - ROW_MID[1]) < ROW_RADIUS

  def _fleeing(self, st):
    return self.bomb is not None and st['t_bomb'] < FLEE_STEPS and dist(
        st, self.bomb) < FLEE_DIST

  def _door_of(self, st, goal):
    """The driver's door to walk to first (only by water), or None."""
    if (not st['no_job'] and not self._at_phones(goal)
        and dist(st, goal) <= DOOR_NEAR and self.door_ok
        and self.walkmap.near_water(st['x'], st['y'])):
      return self._door(st, goal)
    return None

  def _can_enter(self, st, goal):
    """The arrow's vehicle is close enough to get into."""
    return not st['no_job'] and not self._at_phones(goal) and (
        dist(st, goal) <= 48.0 or self._door_of(st, goal) is not None)

  def _can_take(self, st, goal):
    """The standing cars that may be borrowed for the way to the goal."""
    if not self.take_cars or self.take_cars == 'job' and st['no_job']:
      return []
    if dist(st, goal) <= TAKE_MIN or self.t < self.no_take_until:
      return []
    return self._standing_cars(st, goal)

  def pick(self, st):
    """The scripted manager's choice from the menu."""
    item = self._pick(st)
    # Not self.taken: a thrown rider near the bike gets back on with a take,
    # and the flag is only put right once the drive starts.
    if (item == DRIVE and self.slow_bike
        and math.hypot(st['target'][0] - DIEGO[0], st['target'][1] - DIEGO[1]) < 400.0
        and not self._wrong_car(st, self.final)):
      return SLOW
    return item

  def _pick(self, st):
    goal = self.final
    if st['mode'] == ON_FOOT:
      if self._fleeing(st) or self.wrong_at is not None:
        return WALK
      if self._can_enter(st, goal):
        return ENTER
      # Walking is ~2 units per step: a long leg on foot costs most of
      # the episode. Take a car that is standing nearby instead.
      if self._can_take(st, goal):
        return TAKE1
      return WALK
    if self.wrong_at is not None:
      return EXIT
    if not self.reached:
      return DRIVE
    if self.taken and not self.exited:
      return EXIT              # a taken car: its job was the trip
    # At the target in a vehicle and the arrow has not moved on: it
    # wants us on foot (e.g. the target is another car). Wait first: the
    # target lags a ctrl_mode flip by a few steps, and the door of a
    # garage takes time to open.
    if self.boarded and not self.pulled:
      return DRIVE
    if not self.waited:
      return WAIT
    if not self.exited:
      return EXIT
    # Already tried on foot and the arrow still points here: it wants
    # the vehicle itself at the target (a garage): nose in and wait.
    return DRIVE

  def _run(self, item, st):
    """The option that carries out a menu item from here."""
    goal = self.final
    self.slow = item == SLOW
    if st['mode'] == IN_CAR and item == EXIT:
      if self.wrong_at is None:
        self.exited = True
      return ExitCar()
    if st['mode'] == IN_CAR and item == WAIT:
      self.waited = True
      return Wait(budget=WAIT_STEPS)
    if st['mode'] == IN_CAR and item == PULL_OUT:
      return PullOut(self.final_goal())
    if st['mode'] == IN_CAR and self.reached:
      if self.boarded and not self.pulled:
        # The arrow is on the vehicle we sit in: roll on until it moves
        # on (which preempts this option) rather than sit still.
        self.pulled = True
        a = face_angle(st['heading'])
        ahead = (st['x'] + PULL_AWAY * math.cos(a),
                 st['y'] + PULL_AWAY * math.sin(a))
        return DriveTo(ahead, radius=48.0, budget=WAIT_STEPS,
                       slow_radius=0.0, police=self.police,
                       max_speed=CAREFUL_SPEED if self.careful else
                       SLOW_SPEED if self.slow else None)
      return self._drive(self.final_goal(), radius=8.0, budget=LEG_BUDGET,
                         slow_radius=200.0, patient=200.0)
    if st['mode'] == ON_FOOT:
      at_phones = self._at_phones(goal)
      if self._fleeing(st):
        # The bomb is armed: run straight away from it first.
        dx, dy = st['x'] - self.bomb[0], st['y'] - self.bomb[1]
        d = math.hypot(dx, dy) or 1.0
        away = (self.bomb[0] + FLEE_DIST * 1.2 * dx / d,
                self.bomb[1] + FLEE_DIST * 1.2 * dy / d)
        self.plan = []
        return WalkTo(away, radius=40.0, budget=60)
      wrong, self.wrong_at = self.wrong_at, None
      if wrong is not None and item == WALK:
        wx, wy = wrong
        ux, uy = goal[0] - wx, goal[1] - wy
        u = math.hypot(ux, uy) or 1.0
        far = (goal[0] + WRONG_FAR * ux / u, goal[1] + WRONG_FAR * uy / u)
        self.plan = []
        return WalkTo(far, radius=12.0, budget=200)
      if item == ENTER:
        self.plan = []
        door = self._door_of(st, goal)
        if door is not None and dist(st, door) > DOOR_RADIUS:
          # The arrow's vehicle: walk to its driver's door, not its middle
          # (walking at job 3's truck slid the player round it into the
          # water). A failed walk falls back to entering from where we are.
          self.door_walk = True
          return WalkTo(door, radius=DOOR_RADIUS, budget=150)
        return EnterCar(goal)
      if item in (TAKE1, TAKE2, TAKE3):
        d, self.taking, xy = self._can_take(st, goal)[item - TAKE1]
        self.plan = []
        return EnterCar(xy, budget=int(d / 1.5) + 120)
      # Walk along the roads too: buildings block straight lines.
      if not self.plan or self.plan[-1] != goal:
        vias = []
        if st['no_job'] and tuple(goal) in BOOTH_SET and self.booth:
          vias = [BOOTH_ENTRY, (goal[0], BOOTH_BELOW)]
        first = vias[0] if vias else goal
        self.plan = (self.walkmap.plan((st['x'], st['y']), first) or []) + vias + [goal]
      while (len(self.plan) > 1 and dist(st, self.plan[0]) < WALK_LOOKAHEAD
             and not (st['no_job'] and self.plan[0][1] == BOOTH_BELOW)):
        self.plan.pop(0)
      last = len(self.plan) == 1
      via = st['no_job'] and self.plan[0][1] == BOOTH_BELOW
      return WalkTo(self.plan[0], radius=(10.0 if st['no_job'] else 40.0)
                    if last else BOOTH_VIA_RADIUS if via else 24.0,
                    budget=400 if not last else 1500,
                    no_wander=bool(last and st['no_job'] and self.booth))
    # In a vehicle: plan road waypoints to the target once, then follow.
    self.taken = self._wrong_car(st, goal) or (self.taken and bool(st['no_job']))
    approach = APPROACH.get(tuple(goal))
    final = approach[-1] if approach else goal
    if not self.plan or self.plan[-1] != final:
      via = approach[0] if approach else goal
      wps = self.roadmap.plan((st['x'], st['y']), via) or [via]
      self.plan = wps + list(approach[1:] if approach else [])
      if approach and self.roadmap.hard_edges:
        # A route that already runs along the door's row from beyond the
        # squaring point needs no detour to the via point and back.
        sq = approach[1]
        direct = self.roadmap.plan((st['x'], st['y']), sq) or []
        if len(direct) >= 3 and all(abs(w[1] - sq[1]) < 64 and w[0] > sq[0]
                                    for w in direct[-3:-1]):
          self.plan = direct + list(approach[2:])
    # Skip waypoints already near or behind us: aim at the first one
    # beyond LOOKAHEAD (the last one is always kept). Approach points are
    # not skipped: each is driven to, slowly.
    strict = len(approach) if approach else 1
    pos = (st['x'], st['y'])
    while len(self.plan) > strict and (
        dist(st, self.plan[0]) < REACHED or (
            dist(st, self.plan[0]) < LOOKAHEAD
            and self.roadmap.clear_line(pos, self.plan[1]))):
      self.plan.pop(0)
    while 1 < len(self.plan) <= strict and dist(st, self.plan[0]) < STRICT_RADIUS:
      self.plan.pop(0)
    # A taken car aims straight at a near goal so the final leg's slow
    # zone applies: at full speed it slid 150 units on getting out, past
    # job 2's bike, and set the bike alight.
    if (self.taken and strict == 1 and len(self.plan) > 1
        and dist(st, self.plan[-1]) < TAKEN_SLOW
        and self.roadmap.clear_line(pos, self.plan[-1])):
      self.plan = self.plan[-1:]
    last = len(self.plan) == 1
    stop = TAKEN_STOP if self.taken else 48.0
    if last and dist(st, self.plan[0]) <= stop:
      self.reached = True
      return self._choose(st)
    if self.taken and last:
      return self._drive(self.plan[0], radius=stop, budget=2 * LEG_BUDGET,
                         slow_radius=260.0)
    if not last and len(self.plan) <= strict:
      return self._drive(self.plan[0], radius=STRICT_RADIUS, budget=LEG_BUDGET,
                         slow_radius=220.0, cruise=6.0, passable=False)
    # Only the final leg slows down: waypoint legs are ~100 units, shorter
    # than the slow radius, and a car held at crawling speed cannot steer.
    return self._drive(self.plan[0], radius=48.0 if last else WAYPOINT_RADIUS,
                       budget=LEG_BUDGET if not last else 2 * LEG_BUDGET,
                       slow_radius=200.0 if last else 0.0,
                       patient=160.0 if last else 0.0)

  def _door(self, st, goal):
    """A point DOOR_OFFSET units off the driver's (left) side of the
    vehicle standing at goal; None when no car slot is there, or when the
    player is already on that side (hovering at a door beside Jimmy's car
    shoved it round to face a wall, 7 of 80 accepted starts lost)."""
    for _, x, y, h in st['cars']:
      if abs(x - goal[0]) + abs(y - goal[1]) < 24.0:
        a = face_angle(h) - math.pi / 2
        lx, ly = math.cos(a), math.sin(a)
        if (st['x'] - x) * lx + (st['y'] - y) * ly > 0.0:
          return None   # already on the door side: enter as before
        return (x + DOOR_OFFSET * lx, y + DOOR_OFFSET * ly)
    return None

  def _abandon(self, st):
    """Get out of the taken car we sit in, ban it, and walk for a while."""
    for k, x, y, _ in st['cars']:
      if abs(x - st['x']) + abs(y - st['y']) < 16.0:
        self.banned.add(k)
    self.no_take_until = self.t + NO_TAKE_STEPS
    self.taken_track = []
    self.plan = []
    self.option = ExitCar()
    self.option.start(st)

  def _drive(self, goal, **kw):
    if self.taken and not self.careful and not self.slow:
      # A borrowed car: steer round traffic, and pull out round a stopped
      # car instead of ramming it (job 2's jammed bridge at y ~2960).
      kw.setdefault('avoid', True)
      return DriveTo(goal, police=self.police, **kw)
    if self.careful or self.slow:
      kw.setdefault('max_speed', CAREFUL_SPEED if self.careful else SLOW_SPEED)
      kw.setdefault('avoid', True)
      return DriveTo(goal, police=self.police, **kw)
    if (self.worker is not None and kw.get('passable', True)
        and kw.get('slow_radius', 200.0) == 0.0 and not kw.get('patient')):
      from drive_policy import LearnedDriveTo
      return LearnedDriveTo(goal, self.worker, self.roadmap, shield=self.shield,
                            police=self.police, **kw)
    return DriveTo(goal, police=self.police, **kw)

  def _rechoose(self, st):
    """Drop the running option for another? The scripted manager never
    does: it picks when an option ends or the arrow moves."""
    return False

  def executed(self, a):
    """Tell the running option which action the env really ran (sticky
    actions can repeat the previous one), so the release between reverse
    and forward is judged on what the game saw."""
    if self.option is not None:
      self.option.last = a
    return a

  def act(self, info):
    st = read(info, self.ram)
    st['car_vel'] = self.tracker.update(st)
    self.t += 1
    new_msg = st['message'] != self.message
    self.message = st['message']
    if new_msg and any(w in st['message'].lower() for w in CAREFUL_WORDS):
      if self.taken and st['mode'] == IN_CAR:
        self._abandon(st)        # a bomb taken as transport: leave it
      else:
        self.careful = True
    if self.taken and st['mode'] == IN_CAR and not (
        self.option is not None and self.option.name == 'exit_car'):
      self.taken_track.append((st['x'], st['y']))
      if len(self.taken_track) > SLOW_STEPS:
        x0, y0 = self.taken_track[-SLOW_STEPS - 1]
        if math.hypot(st['x'] - x0, st['y'] - y0) < SLOW_DIST:
          self._abandon(st)      # slower than walking: wedged or wrecked
    else:
      self.taken_track = []
    if self.bomb is None and any(w in st['message'].lower() for w in FLEE_WORDS):
      self.bomb, self.t_bomb_at = (st['x'], st['y']), self.t
      if self.option is not None:
        self.option = None       # drop whatever runs: get out and go
        if st['mode'] == IN_CAR:
          self.option = ExitCar()
          self.option.start(st)
    st['t_bomb'] = self.t - self.t_bomb_at
    self._watch_cars(st)
    if self.option is not None:
      a, status = self.option.step(st)
      goal = self.goal_of(st)
      if status == 'running' and self.final is not None and math.hypot(
          goal[0] - self.final[0], goal[1] - self.final[1]) > GOAL_MATCH:
        status = 'preempted'   # the arrow moved on (job phase changed)
      if status == 'running' and self._rechoose(st):
        status = 'preempted'   # the manager changed its mind (menu.py)
      if status == 'running':
        self.prev = st
        return a
      self.log.append((self.option.name, self.option.goal, status, self.option.t))
      if (self.option.name == 'enter_car' and status == 'success'
          and self.taking is None):
        g = self.goal_of(st)
        if dist(st, g) > 24.0 and any(
            math.hypot(x - g[0], y - g[1]) < 16.0 for _, x, y, _ in st['cars']):
          # Got into another car standing by (job 2: the borrowed car,
          # parked short of the bike, and then shoved the bike along).
          # Get out and come at the job's vehicle from its far side.
          self.wrong_at = (st['x'], st['y'])
        else:
          self.boarded = True
      if self.option.name == 'walk_to' and self.door_walk:
        self.door_walk = False
        if status == 'fail':
          self.door_ok = False   # the door side is blocked: enter as before
      if self.option.name == 'enter_car' and self.taking is not None:
        if status == 'success':
          self.taken = True
          self.cars_taken += 1
        elif status == 'fail':
          self.banned.add(self.taking)
        self.taking = None
      if (status == 'success' and len(self.plan) > 1
          and self.option.goal == self.plan[0]):
        self.plan.pop(0)         # reached (or passed): never aim at it again
      if self.option.name == 'exit_car' and status == 'fail':
        self.exited = False      # still inside: try again
      if status == 'fail':
        self.legs_failed += 1
        if self.option.name in ('drive_to', 'walk_to'):
          self.plan = []           # replan from where we got stuck
    self.option = self._choose(st)
    self.option.start(st)
    a, status = self.option.step(st)
    self.prev = st
    return a if status == 'running' else COAST
