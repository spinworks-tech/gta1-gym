"""Drivable-position pool from Dreamer replay buffers, and an A* planner
over it.

Every in-vehicle position any policy ever recorded is on a drivable
surface, so a histogram of them is a road map without parsing the disc.
`build` reads the `state` arrays of replay chunks (index 4, 5 = ctrl_x/y
/ 16384; index 8 = in_vehicle) into a CELL-unit occupancy grid.
`Roadmap.plan` runs A* on that grid and returns a thinned waypoint list.

  .venv/bin/python learning/options/roadmap.py build \
      runs/dreamer_cdp/gta1_state_run*/replay --out config/roadmap.npz
  .venv/bin/python learning/options/roadmap.py plan 10724 6239 7328 6688
"""

import argparse
import glob
import heapq
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(REPO, 'config', 'roadmap.npz')
CELL = 32.0
WORLD = 16384.0


def build(replay_dirs, min_count=2):
  n = int(WORLD / CELL)
  grid = np.zeros((n, n), np.int32)
  files = []
  for d in replay_dirs:
    files += sorted(glob.glob(os.path.join(d, '*.npz')))
  for i, f in enumerate(files):
    try:
      with np.load(f) as z:
        s = z['state']
    except Exception as e:   # a chunk being written, or truncated
      print('skip', f, e, file=sys.stderr)
      continue
    car = s[:, 8] > 0.5
    if not car.any():
      continue
    xy = s[car][:, 4:6] * WORLD
    ix = np.clip((xy[:, 0] / CELL).astype(int), 0, n - 1)
    iy = np.clip((xy[:, 1] / CELL).astype(int), 0, n - 1)
    np.add.at(grid, (ix, iy), 1)
    if i % 200 == 0:
      print(f'{i}/{len(files)} chunks, {int((grid >= min_count).sum())} cells',
            file=sys.stderr)
  return grid


class Roadmap:

  def __init__(self, counts, min_count=1, close=True):
    """Free cells: visited at least min_count times, then a 3x3
    morphological closing to fill one-cell gaps in thinly driven roads
    (without it the map from runs 3-5 is 33 components; closed it is 4,
    and everything on job 1's route is in the largest)."""
    self.counts = counts
    free = (counts >= min_count).astype(np.uint8)
    if close:
      import cv2
      free = cv2.morphologyEx(free, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    self.free = free > 0

  @classmethod
  def load(cls, path=DEFAULT_PATH, **kw):
    with np.load(path) as z:
      return cls(z['counts'], **kw)

  def save(self, path=DEFAULT_PATH):
    np.savez_compressed(path, counts=self.counts)

  def cell(self, x, y):
    n = self.free.shape[0]
    return (min(max(int(x / CELL), 0), n - 1), min(max(int(y / CELL), 0), n - 1))

  def nearest_free(self, x, y, radius=8):
    """Nearest free cell to a world point, searching a square of cells."""
    cx, cy = self.cell(x, y)
    if self.free[cx, cy]:
      return cx, cy
    best, bd = None, 1e9
    for dx in range(-radius, radius + 1):
      for dy in range(-radius, radius + 1):
        i, j = cx + dx, cy + dy
        if (0 <= i < self.free.shape[0] and 0 <= j < self.free.shape[1]
            and self.free[i, j]):
          d = dx * dx + dy * dy
          if d < bd:
            best, bd = (i, j), d
    return best

  def plan(self, start, goal, step=96.0):
    """A* over free cells, 8-connected, cost weighted so well-travelled
    cells are preferred slightly. Returns world waypoints about `step`
    apart (the goal itself is appended), or None when unreachable."""
    s = self.nearest_free(*start)
    g = self.nearest_free(*goal)
    if s is None or g is None:
      return None
    free = self.free
    n = free.shape[0]
    h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])
    came, cost = {s: None}, {s: 0.0}
    pq = [(h(s), s)]
    while pq:
      _, c = heapq.heappop(pq)
      if c == g:
        break
      for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
          if not dx and not dy:
            continue
          nb = (c[0] + dx, c[1] + dy)
          if not (0 <= nb[0] < n and 0 <= nb[1] < n) or not free[nb]:
            continue
          # Diagonal moves are allowed even between blocked cells: the
          # map is thin, and the driver has its own stuck recovery.
          # Cost follows how often cars were really there: cells the
          # closing added (count 0) can be walls between two roads (the
          # rows y 7424-7456 between the roads at y 7360 and 7520 are
          # such a wall, where run 3 and the first scripted drives stalled).
          cnt = self.counts[nb]
          w = 1.0 if cnt >= 8 else 2.0 if cnt >= 2 else 4.0 if cnt else 200.0
          nc = cost[c] + math.hypot(dx, dy) * w
          if nc < cost.get(nb, 1e18):
            cost[nb], came[nb] = nc, c
            heapq.heappush(pq, (nc + h(nb), nb))
    if g not in came:
      return None
    path = []
    c = g
    while c is not None:
      path.append(c)
      c = came[c]
    path.reverse()
    pts = [((i + 0.5) * CELL, (j + 0.5) * CELL) for i, j in path]
    out, acc = [], 0.0
    for a, b in zip(pts, pts[1:]):
      acc += math.hypot(b[0] - a[0], b[1] - a[1])
      if acc >= step:
        out.append(b)
        acc = 0.0
    out.append(tuple(map(float, goal)))
    return out


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  b = sub.add_parser('build')
  b.add_argument('replay', nargs='+')
  b.add_argument('--out', default=DEFAULT_PATH)
  p = sub.add_parser('plan')
  p.add_argument('xy', nargs=4, type=float)
  p.add_argument('--map', default=DEFAULT_PATH)
  args = ap.parse_args()
  if args.cmd == 'build':
    grid = build(args.replay)
    Roadmap(grid).save(args.out)
    print(f'{int((grid >= 1).sum())} visited cells -> {args.out}')
  else:
    rm = Roadmap.load(args.map)
    wps = rm.plan(tuple(args.xy[:2]), tuple(args.xy[2:]))
    if wps is None:
      print('unreachable')
    else:
      print(len(wps), 'waypoints')
      for w in wps:
        print(f'  ({w[0]:.0f}, {w[1]:.0f})')


if __name__ == '__main__':
  main()
