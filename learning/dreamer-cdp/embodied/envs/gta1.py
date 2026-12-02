"""GTA1Sim (the 1997 PS1 Grand Theft Auto) as a DreamerV3 / embodied env.

Tasks:
  gta1_state  vector observation only (RAM + message id), no image
  gta1_image  image only
  gta1_both   image + vector

The reward is computed here, not by gta1env's RewardShaper (whose scales
are all set to zero). See learning/dreamer-cdp/README.md for the design;
addresses and evidence in docs/ram-map.md.

Reward per step:
  shape_scale * progress   paid only when the distance from ctrl_x/y to a
      goal reaches a new minimum for that goal this episode. Goals are told
      apart by position (within GOAL_MATCH units = the same goal, which may
      drift, e.g. a rolling car). A new goal sets its baseline and pays
      nothing. So no loop can pay, a goal that rides along with the agent
      (Jimmy's car is the target while you sit in it) pays nothing, and
      each goal pays at most its starting distance.
      Run 1 used phi(s') - phi(s) against the CURRENT goal instead; the
      policy farmed it (shaping 302 vs ~145 possible) by driving with
      itself as the goal and by exit/enter flips between car and garage.
      True potential shaping fails too: getting out next to the car jumps
      phi from -dist(garage) to ~0. See README.
  + score_scale * score delta     (job pay arrives as score)
  - failed_penalty                 on "MISSION FAILED!" appearing
  - death_penalty                  on death (lives -1) or arrest; both end
                                   the episode
  end_on_pay > 0 also ends the episode, as a success with no penalty, on a
  single-step score jump of at least that much while a job is held (job
  pay; gta1env.ram.job_paid, issue #12). Run 4 delivered
  at step ~110 from the route starts and spent the remaining ~3,600 steps
  on foot farming carnage score, which taught enter_exit everywhere.
"""

import glob
import json
import math
import pathlib
import sys

import elements
import embodied
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
  sys.path.insert(0, str(REPO))

from gta1env.ram import job_paid  # noqa: E402

# The phone row. Far away, the RAM target holds the row's midpoint; within
# ~200 units it cycles through the four booths every ~10 steps (jumps up
# to 192 units the agent did not cause). While the target is anywhere near
# the row, the goal is the nearest booth instead, which only moves when
# the player does.
ROW_MID = (7935.0, 8736.0)
ROW_RADIUS = 250.0
# phones.json holds each booth's north-east corner. The accept zone is a
# 32x32 square south-west of it (booth 1: x 7827-7859, y 8718-8750, probed
# on an 8-unit grid by teleport); 15 units east or 20 north of the corner
# does nothing. Aim at the zone centre.
ZONE_OFFSET = (-12.0, 12.0)
REQUIRED = ('ctrl_x', 'ctrl_y', 'ctrl_mode', 'heading', 'target_x', 'target_y', 'score',
            'lives', 'wanted', 'no_job', 'mission_stage', 'mission_timer_hud')
GOAL_MATCH = 128.0        # goals closer than this are the same goal
ENTER_EXIT = 12           # action index, logged as a fraction per episode
STAGES = 8                # mission_stage one-hot size (values 2-4 seen)
MESSAGE_GROUPS = ('NON_INT', 'MISSION1')   # level 1; others -> "other"
STATE_DIM = 20


class GTA1(embodied.Env):

  def __init__(
      self, task, size=(64, 64), length=4500, repeat=4, starts=(),
      shape_scale=2e-2, score_scale=1e-2, failed_penalty=1.0,
      death_penalty=1.0, arrest_distance=1500.0, noop_max=30,
      sticky=0.0, logdir=None, trace=False, seed=None, end_on_pay=0):
    """starts: 'path:weight' strings, paths relative to the repo and
    globs allowed; a glob's weight is split evenly over its files. Empty
    uses gta1env's default boot state.

    Scales: Dreamer's reward head has its first non-zero bin at ~0.17 and
    its return normaliser does not scale up returns below 1, so per-step
    rewards must not be tiny. At 2e-2 walking to the phones from the boot
    state pays ~30, and job 1 pays 50 + 200 in score. The shaping
    telescopes, so its scale adds no exploit."""
    assert task in ('state', 'image', 'both'), task
    from gta1env.env import GTA1Config, GTA1Env
    self._image = task in ('image', 'both')
    self._vector = task in ('state', 'both')
    self._size = tuple(size)
    kw = dict(
        obs_width=self._size[1], obs_height=self._size[0],
        grayscale=False, frame_stack=1, frameskip=repeat,
        episode_steps=length, noop_max=noop_max, sticky_prob=sticky,
        cash_scale=0.0, score_scale=0.0, death_penalty=0.0,
        distance_scale=0.0, novelty_scale=0.0, reward_clip=1e9,
        # Off: teleports (arrests) are detected here, on ctrl_x/y, so
        # that deaths and arrests can be told apart in the logs.
        respawn_distance=0.0,
        mission_complete_reward=0.0, mission_failed_penalty=0.0)
    self._env = GTA1Env(GTA1Config(**kw), seed=seed)
    if starts:
      paths, weights = self._parse_starts(starts)
      self._env.set_boot_states(paths, weights)
    self._logdir = logdir and elements.Path(logdir)
    self._logdir and self._logdir.mkdir()
    self._ep = None
    self._trace = trace   # per-step trace.jsonl in logdir (diagnostics)
    self._shape_scale = shape_scale
    self._score_scale = score_scale
    self._failed_penalty = failed_penalty
    self._death_penalty = death_penalty
    self._arrest_distance = arrest_distance
    self._end_on_pay = end_on_pay

    phones = json.loads((REPO / 'config' / 'phones.json').read_text())
    self._booths = np.array(
        [(p['x'], p['y']) for p in phones['phones'] if p['kind'] == 'job'],
        np.float64) + np.array(ZONE_OFFSET)
    missing = [k for k in REQUIRED if k not in self._env.ram_map]
    assert not missing, f'config/ram_map.json lacks {missing}'
    self._msg_index = self._message_index()
    # Without the table the message space shrinks to 2 classes, and a
    # checkpoint trained either way cannot load the other.
    assert self._msg_index or not self._vector, (
        'scratch/text/english.json missing: run tools/gta_text.py')
    self._done = True
    self._prev = None

  @staticmethod
  def _parse_starts(starts):
    paths, weights = [], []
    for spec in starts:
      pattern, _, w = str(spec).rpartition(':')
      if not pattern:
        pattern, w = w, '1'
      files = sorted(glob.glob(str(REPO / pattern)))
      assert files, f'start state {pattern!r} matches no file'
      paths += files
      weights += [float(w) / len(files)] * len(files)
    return paths, weights

  def _message_index(self):
    """(group, id) -> 2.. ; 0 = no message, 1 = unrecognised/other."""
    path = REPO / 'scratch' / 'text' / 'english.json'
    index = {}
    if path.exists():
      groups = json.loads(path.read_text())
      for g in MESSAGE_GROUPS:
        for mid in sorted(groups.get(g, {}), key=int):
          index[(g, int(mid))] = len(index) + 2
    return index

  @property
  def obs_space(self):
    spaces = {
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
    }
    if self._image:
      spaces['image'] = elements.Space(np.uint8, (*self._size, 3))
    if self._vector:
      spaces['state'] = elements.Space(np.float32, (STATE_DIM,))
      spaces['stage'] = elements.Space(np.int32, (), 0, STAGES)
      spaces['message'] = elements.Space(
          np.int32, (), 0, len(self._msg_index) + 2)
    for k in ('game_score', 'job_accepted', 'in_vehicle', 'goal_dist',
              'shaping', 'enter_exit', 'died', 'arrested'):
      spaces[f'log/{k}'] = elements.Space(np.float32)
    return spaces

  @property
  def act_space(self):
    return {
        'action': elements.Space(
            np.int32, (), 0, self._env.action_space.n),
        'reset': elements.Space(bool),
    }

  def step(self, action):
    if action['reset'] or self._done:
      self._done = False
      obs, info = self._env.reset()
      self._start_score = info.get('score', 0)
      self._prev = self._parse(info)
      self._goals = []         # [goal position, best distance] this episode
      self._progress(self._prev)
      self._ep = dict(
          start=self._env.boot_state_names[self._env._boot_index],
          length=0, ret=0.0, shaping=0.0, enter_exit=0, in_vehicle=0,
          job_at_start=not info.get('no_job', 1), accepted_at=None,
          max_stage=0, min_goal_dist=float('inf'))
      return self._obs(obs, info, self._prev, 0.0, 0.0, is_first=True)

    act = int(action['action'])
    obs, _, dead, truncated, info = self._env.step(act)
    act = self._env._last_action   # what ran: sticky actions repeat the last
    prev, cur = self._prev, self._parse(info)

    shaping = self._shape_scale * self._progress(cur)
    dscore = cur['score'] - prev['score']
    reward = shaping
    if abs(dscore) < 1e6:
      reward += self._score_scale * dscore
    if cur['failed'] and not prev['failed']:
      reward -= self._failed_penalty
    moved = self._dist(prev['pos'], cur['pos'])
    arrested = (not dead and self._arrest_distance
                and moved >= self._arrest_distance)
    if dead or arrested:
      reward -= self._death_penalty
    paid = bool(self._end_on_pay
                and job_paid(dscore, prev['no_job'], self._end_on_pay))
    terminal = bool(dead or arrested or paid)
    self._prev = cur
    self._done = terminal or truncated
    ep = self._ep
    ep['length'] += 1; ep['ret'] += reward; ep['shaping'] += shaping
    ep['enter_exit'] += act == ENTER_EXIT
    ep['in_vehicle'] += info.get('ctrl_mode', 2) == 0
    if (not ep['job_at_start'] and not info.get('no_job', 1)
        and ep['accepted_at'] is None):   # a phone answered this episode
      ep['accepted_at'] = ep['length']
    ep['max_stage'] = max(ep['max_stage'], int(info.get('mission_stage', 0)))
    ep['min_goal_dist'] = min(ep['min_goal_dist'], self._dist(cur['pos'], cur['goal']))
    if self._trace and self._logdir:
      st = self._env._read_state()
      with open(self._logdir / 'trace.jsonl', 'a') as fh:
        fh.write(json.dumps(dict(
            t=ep['length'], a=act, pos=cur['pos'], goal=cur['goal'],
            target=(round(st.get('target_x', 0)), round(st.get('target_y', 0))),
            mode=st.get('ctrl_mode'), stage=st.get('mission_stage'),
            no_job=st.get('no_job'), lives=st.get('lives'),
            score=cur['score'], shaping=round(shaping, 4),
            r=round(reward, 4), dead=bool(dead), arrested=bool(arrested),
            msg=self._env._msg.get('message', '')[:40])) + '\n')
    if self._done and self._logdir:
      self._write_stats(cur, dead, arrested, truncated, paid)
    return self._obs(
        obs, info, cur, reward, shaping, act=act,
        vel=(cur['pos'][0] - prev['pos'][0], cur['pos'][1] - prev['pos'][1]),
        dscore=dscore if abs(dscore) < 1e6 else 0.0,
        died=bool(dead), arrested=bool(arrested),
        is_last=self._done, is_terminal=terminal)

  def _parse(self, info):
    pos = (float(info.get('ctrl_x', 0)), float(info.get('ctrl_y', 0)))
    target = (float(info.get('target_x', 0.0)),
              float(info.get('target_y', 0.0)))
    if self._dist(target, ROW_MID) < ROW_RADIUS:
      d = np.hypot(*(self._booths - np.array(pos)).T)
      goal = tuple(self._booths[int(np.argmin(d))])
    else:
      goal = target
    status = info.get('status_banner', '') or ''
    return dict(
        pos=pos, goal=goal, score=int(info.get('score', 0)),
        no_job=int(info.get('no_job', 1)),
        failed='FAILED' in status, wasted='WASTED' in status)

  def _progress(self, cur):
    """Units of new closest approach to the current goal (>= 0)."""
    d = self._dist(cur['pos'], cur['goal'])
    for entry in self._goals:
      if self._dist(entry[0], cur['goal']) <= GOAL_MATCH:
        entry[0] = cur['goal']
        gain = max(0.0, entry[1] - d)
        entry[1] = min(entry[1], d)
        return gain
    self._goals.append([cur['goal'], d])
    return 0.0

  @staticmethod
  def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

  def _obs(self, obs, info, cur, reward, shaping, act=None,
           vel=(0.0, 0.0), dscore=0.0, died=False, arrested=False,
           is_first=False, is_last=False, is_terminal=False):
    out = dict(
        reward=np.float32(reward), is_first=is_first, is_last=is_last,
        is_terminal=is_terminal)
    if self._image:
      out['image'] = np.ascontiguousarray(np.transpose(obs[-3:], (1, 2, 0)))
    in_vehicle = float(info.get('ctrl_mode', 2) == 0)
    gdx = cur['goal'][0] - cur['pos'][0]
    gdy = cur['goal'][1] - cur['pos'][1]
    gdist = math.hypot(gdx, gdy)
    if self._vector:
      vx, vy = vel
      # heading: 1024 per turn, 256 = east; as a world angle (same frame
      # as atan2(dy, dx)) it is 90 deg - 360 deg * v / 1024. Controls are
      # tank-style, so the goal relative to the facing is what matters.
      face = math.radians(90.0 - 360.0 * info.get('heading', 0) / 1024.0)
      rel = math.atan2(gdy, gdx) - face if gdist >= 1.0 else 0.0
      out['state'] = np.array([
          math.cos(face), math.sin(face),
          math.cos(rel), math.sin(rel),
          cur['pos'][0] / 16384, cur['pos'][1] / 16384,
          vx / 64, vy / 64,
          in_vehicle,
          gdx / max(gdist, 1.0), gdy / max(gdist, 1.0),
          math.log1p(gdist) / 10,
          float(dscore),               # the encoder symlogs vector inputs
          info.get('lives', 0) / 4, info.get('wanted', 0) / 4,
          float(info.get('no_job', 0)),
          info.get('mission_timer_hud', 0) / 60,
          float(info.get('message_on', False)),
          float(cur['failed']), float(cur['wasted']),
      ], np.float32)
      assert out['state'].shape == (STATE_DIM,)
      out['stage'] = np.int32(min(int(info.get('mission_stage', 0)),
                                  STAGES - 1))
      if not info.get('message_on'):
        msg = 0
      else:
        key = (info.get('message_group'), info.get('message_id'))
        msg = self._msg_index.get(key, 1)
      out['message'] = np.int32(msg)
    out.update({
        'log/game_score': np.float32(cur['score'] - self._start_score),
        # 0x8002C44D ('jobs_done' in the RAM map) is NOT used: it flips
        # 1/255 with the controller input, it is not a job counter.
        'log/job_accepted': np.float32(1 - info.get('no_job', 1)),
        'log/in_vehicle': np.float32(in_vehicle),
        'log/goal_dist': np.float32(gdist),
        'log/shaping': np.float32(shaping),
        'log/enter_exit': np.float32(act == ENTER_EXIT),
        'log/died': np.float32(died),
        'log/arrested': np.float32(arrested),
    })
    return out

  def _write_stats(self, cur, dead, arrested, truncated, paid=False):
    ep = self._ep
    n = max(ep['length'], 1)
    stats = dict(
        start=ep['start'], length=ep['length'], ret=round(ep['ret'], 3),
        shaping=round(ep['shaping'], 3),
        game_score=int(cur['score'] - self._start_score),
        job_at_start=ep['job_at_start'], accepted_at=ep['accepted_at'],
        max_stage=ep['max_stage'],
        min_goal_dist=round(ep['min_goal_dist'], 1),
        enter_exit_frac=round(ep['enter_exit'] / n, 4),
        in_vehicle_frac=round(ep['in_vehicle'] / n, 4),
        end='died' if dead else 'arrested' if arrested else
            'paid' if paid else 'timeout' if truncated else 'other')
    with open(self._logdir / 'stats.jsonl', 'a') as fh:
      fh.write(json.dumps(stats) + '\n')

  def close(self):
    self._env.close()
