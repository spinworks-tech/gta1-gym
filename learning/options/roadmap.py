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
DEFAULT_GRID_PATH = os.path.join(REPO, 'config', 'nyc_grid.npz')
CELL = 32.0
BLOCK = 64.0   # one map block (tools/map_grid.py)
WORLD = 16384.0


DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
DIR_INDEX = {d: i for i, d in enumerate(DIRS)}


def build(replay_dirs, min_count=2):
  """Returns (counts, edges): visits per cell, and for each cell how often
  a car moved from it to each of its 8 neighbours in one step. Two cells
  that were both driven can still have a fence between them; a move that
  was never made is the only sign of it."""
  n = int(WORLD / CELL)
  grid = np.zeros((n, n), np.int32)
  edges = np.zeros((n, n, 8), np.int32)
  files = []
  for d in replay_dirs:
    files += sorted(glob.glob(os.path.join(d, '*.npz')))
  for i, f in enumerate(files):
    try:
      with np.load(f) as z:
        s = z['state']
        z_first = z['is_first'].astype(bool)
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
    # moves between consecutive in-vehicle steps of the same episode
    both = car[1:] & car[:-1] & ~z_first[1:]
    a = (s[:-1, 4:6] * WORLD / CELL).astype(int)[both]
    b = (s[1:, 4:6] * WORLD / CELL).astype(int)[both]
    d = b - a
    span = np.abs(d).max(axis=1)
    for a1, b1 in ((a[span == 1], b[span == 1]),            # neighbours
                   (a[span == 2], (a[span == 2] + b[span == 2]) // 2),
                   ((a[span == 2] + b[span == 2]) // 2, b[span == 2])):
      dd = b1 - a1
      ok = (np.abs(dd).max(axis=1) == 1) & (a1 >= 0).all(1) & (a1 < n).all(1)
      di = np.array([DIR_INDEX[tuple(v)] for v in dd[ok]], int)
      np.add.at(edges, (a1[ok, 0], a1[ok, 1], di), 1)
    if i % 200 == 0:
      print(f'{i}/{len(files)} chunks, {int((grid >= min_count).sum())} cells',
            file=sys.stderr)
  return grid, edges


class Roadmap:
  # A* cost per cell by visit count: >= 8, 2-7, 1, 0 (added by closing)
  WEIGHTS = tuple(float(v) for v in os.environ.get(
      'ROADMAP_WEIGHTS', '1,8,16,200').split(','))

  # A move between two free cells that no car was seen to make costs this
  # many times more (the park at (7100, 8700) and the block between the
  # roads at y 7360 and y 7520 are both driven cells with a wall between).
  EDGE_COST = float(os.environ.get('ROADMAP_EDGE', '1.5'))
  UNSEEN_MOVE = float(os.environ.get('ROADMAP_UNSEEN', '25'))

  def __init__(self, counts, edges=None, min_count=1, close=True,
               hard_edges=False):
    """Free cells: visited at least min_count times, then a 3x3
    morphological closing to fill one-cell gaps in thinly driven roads
    (without it the map from runs 3-5 is 33 components; closed it is 4,
    and everything on job 1's route is in the largest).

    hard_edges: a move with no edge is impossible, not just expensive
    (for maps whose edges are known walls, see from_grid)."""
    self.counts = counts
    self.edges = edges
    self.hard_edges = hard_edges
    self.no_corner_cut = False   # set for walking maps (from_grid walk=True)
    self.water = None            # cell mask of open water (from_grid)
    free = (counts >= min_count).astype(np.uint8)
    if close:
      import cv2
      free = cv2.morphologyEx(free, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    self.free = free > 0
    # Distance (in cells) from each cell to the nearest one driven less
    # than twice: 1 at the edge of the driven area, more in the middle of
    # a wide road. The planner pays extra for edge cells, which keeps
    # routes off pavements (pedestrians, police on foot) and out of gaps
    # a car only just fits through (the park path at (7068, 8692)).
    import cv2
    self.clear = cv2.distanceTransform(
        (counts >= 2).astype(np.uint8), cv2.DIST_L2, 3)

  # Pseudo visit counts per surface for from_grid, so the planner's
  # WEIGHTS prefer roads (cost 1), then pavement (8), then grass (16).
  GRID_COUNTS = {2: 20, 3: 2, 4: 1}   # road, pavement, field
  # On foot: pavement first, roads only to cross (walking along the lanes
  # got the player run over near (8323, 8758)). Field last: the railway
  # at x ~7136 is field cubes, and walks along it were electrocuted.
  GRID_COUNTS_WALK = {3: 20, 2: 2, 4: 1}   # pavement, road, field

  @classmethod
  def from_grid(cls, path=DEFAULT_GRID_PATH, walk=False, **kw):
    """Road map from the game's own city map (tools/map_grid.py), covering
    the whole city instead of where agents happened to drive.

    A block is drivable at every level where a road, pavement or field
    cube has open air above it, so a road under a bridge stays a road.
    Neighbouring blocks connect when they share a drivable level, or when
    either is a ramp there; anything else (a kerb onto a raised block, the
    edge of the sunken railway at y ~7450) is a wall, and walls are hard."""
    with np.load(path) as z:
      cube_type, cube_map = z['cube_type'], z['cube_map']
      rail = z['rail'] if 'rail' in z else np.zeros(cube_type.shape, bool)
    nb_ = cube_type.shape[0]
    # Railway field cubes are track, never a surface: the line at x ~7136
    # is live, and the elevated one at x ~12000 took job 3's truck up onto
    # it. An elevated track overhead leaves the street below open.
    track = rail & (cube_type == 4)
    open_above = np.ones_like(cube_type, bool)
    open_above[:, :, 1:] = (cube_type[:, :, :-1] <= 0) | track[:, :, :-1]
    node = np.isin(cube_type, (2, 3, 4)) & open_above & ~track   # [bx, by, level]
    if walk:
      # Nothing below ground (level 3) on foot: the sunken railway at
      # x ~7136, y 7936-8192 has sloped sides the planner took as ramps,
      # and its track is electrified (opening walks died there).
      node[:, :, 4:] = False
    ramp = node & (((cube_map >> 8) & 63) > 0)
    best = np.zeros(cube_type.shape[:2], np.int32)         # block pseudo count
    surface_counts = cls.GRID_COUNTS_WALK if walk else cls.GRID_COUNTS
    for t, c in sorted(surface_counts.items(), key=lambda kv: kv[1]):
      best = np.where((node & (cube_type == t)).any(-1), c, best)

    # A ramp (slope codes 1-40) is entered at its ends only: codes 1-4 and
    # 9-24 climb along y, 5-8 and 25-40 along x. Walking onto the bridge
    # ramp at x ~9870 from the pavement beside it put the player on the
    # ground under the deck's end (9797, 2966) for the rest of the episode.
    code = np.where(node, (cube_map >> 8) & 63, 0)
    axis = np.where(((code >= 1) & (code <= 4)) | ((code >= 9) & (code <= 24)), 2,
                    np.where(((code >= 5) & (code <= 8)) | ((code >= 25) & (code <= 40)), 1, 0))
    block_axis = axis.max(-1)                              # 0 none, 1 x, 2 y

    def joined(ax, ay, bx, by):
      if not (0 <= bx < nb_ and 0 <= by < nb_):
        return False
      na, nb = node[ax, ay], node[bx, by]
      if not (na.any() and nb.any()):
        return False
      along = 1 if by == ay else 2 if bx == ax else 0
      for s, o in ((block_axis[ax, ay], block_axis[bx, by]),
                   (block_axis[bx, by], block_axis[ax, ay])):
        if s and s != along and o != s:
          return False                     # off a ramp's side
      return bool((na & nb).any() or ramp[ax, ay].any() or ramp[bx, by].any())

    k = int(BLOCK / CELL)                                  # cells per block
    n = nb_ * k
    counts = np.repeat(np.repeat(best, k, 0), k, 1)
    if walk:
      # Cells beside water cost as much as grass: walks steering from one
      # cell to the next clipped a corner of the river at (9020, 7040).
      water = np.repeat(np.repeat((cube_type == 1).any(-1) & (best == 0),
                                  k, 0), k, 1)
      near = np.zeros_like(water)
      for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
          near |= np.roll(np.roll(water, dx, 0), dy, 1)
      counts = np.where(near & (counts > 1), 1, counts)
    edges = np.zeros((n, n, 8), np.int32)
    block_ok = {}
    for di, (dx, dy) in enumerate(DIRS):
      ok = np.zeros((nb_, nb_), bool)
      for ax in range(nb_):
        for ay in range(nb_):
          if best[ax, ay]:
            ok[ax, ay] = joined(ax, ay, ax + dx, ay + dy)
      block_ok[(dx, dy)] = ok
    ci, cj = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    for di, (dx, dy) in enumerate(DIRS):
      ti, tj = ci + dx, cj + dy
      inside = (ti >= 0) & (ti < n) & (tj >= 0) & (tj < n)
      bi, bj = ci // k, cj // k
      ddx = np.clip(ti, 0, n - 1) // k - bi
      ddy = np.clip(tj, 0, n - 1) // k - bj
      same = (ddx == 0) & (ddy == 0)
      cross = np.zeros_like(same)
      for (bdx, bdy), ok in block_ok.items():
        sel = (ddx == bdx) & (ddy == bdy)
        cross |= sel & ok[bi, bj]
      edges[:, :, di] = (inside & (counts > 0) & (same | cross)).astype(np.int32)
    kw.setdefault('close', False)
    kw.setdefault('hard_edges', True)
    rm = cls(counts, edges, **kw)
    rm.no_corner_cut = walk
    rm.water = np.repeat(np.repeat((cube_type == 1).any(-1) & (best == 0),
                                   k, 0), k, 1)
    return rm

  @classmethod
  def load(cls, path=DEFAULT_PATH, **kw):
    with np.load(path) as z:
      return cls(z['counts'], z['edges'] if 'edges' in z.files else None, **kw)

  def save(self, path=DEFAULT_PATH):
    np.savez_compressed(path, counts=self.counts, edges=self.edges)

  def seen(self, a, b):
    """Was a car seen to move between neighbouring cells a and b?"""
    if self.edges is None:
      return True
    d = (b[0] - a[0], b[1] - a[1])
    return bool(self.edges[a[0], a[1], DIR_INDEX[d]]
                or self.edges[b[0], b[1], DIR_INDEX[(-d[0], -d[1])]])

  def cell(self, x, y):
    n = self.free.shape[0]
    return (min(max(int(x / CELL), 0), n - 1), min(max(int(y / CELL), 0), n - 1))

  def clear_line(self, a, b, margin=20.0):
    """True when the straight line a -> b, and the two lines `margin`
    units either side of it (a car is about 30 wide), cross only cells
    that were driven. Used before skipping a waypoint: the line to the
    one after it may cut the corner of a block."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1.0:
      return True
    nx, ny = -dy / length * margin, dx / length * margin
    steps = int(length / 12.0) + 1
    prev = [None, None, None]
    for k in range(steps + 1):
      px, py = a[0] + dx * k / steps, a[1] + dy * k / steps
      for i, s in enumerate((-1.0, 0.0, 1.0)):
        c = self.cell(px + s * nx, py + s * ny)
        if not self.counts[c]:
          return False
        # On a map with walls, each step between cells must be an edge
        # too: job 2's taken car skipped a waypoint at (10832, 3312) and
        # dropped off the road onto the railway strip beside it at
        # y ~3130, a level down, where it stayed for 1,500 steps.
        p = prev[i]
        if self.hard_edges and p is not None and p != c:
          if max(abs(c[0] - p[0]), abs(c[1] - p[1])) > 1 or not self.seen(p, c):
            return False
        prev[i] = c
    return True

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

  def near_water(self, x, y, radius=96.0):
    """Open water within `radius` world units (False without a grid)."""
    if self.water is None:
      return False
    r = int(radius // CELL)
    i, j = int(x // CELL), int(y // CELL)
    n = self.water.shape[0]
    return bool(self.water[max(0, i - r):min(n, i + r + 1),
                           max(0, j - r):min(n, j + r + 1)].any())

  def components(self):
    """Label of each free cell's connected region under the edges (hard
    edges only; -1 = not free). Cached."""
    if getattr(self, '_labels', None) is not None:
      return self._labels
    n = self.free.shape[0]
    lab = np.full((n, n), -1, np.int32)
    cur = 0
    for i0, j0 in zip(*np.nonzero(self.free)):
      if lab[i0, j0] >= 0:
        continue
      stack = [(int(i0), int(j0))]
      lab[i0, j0] = cur
      while stack:
        i, j = stack.pop()
        for di, (dx, dy) in enumerate(DIRS):
          if not self.edges[i, j, di]:
            continue
          a, b = i + dx, j + dy
          if 0 <= a < n and 0 <= b < n and self.free[a, b] and lab[a, b] < 0:
            lab[a, b] = cur
            stack.append((a, b))
      cur += 1
    self._labels = lab
    return lab

  def nearest_reachable(self, frm, x, y, radius=32):
    """Nearest free cell to a world point in the same region as cell
    `frm`. A goal inside a closed garage or a walled yard snaps to the
    nearest point the car can actually get to; the manager drives the
    last leg to the goal itself."""
    lab = self.components()
    want = lab[frm]
    cx, cy = self.cell(x, y)
    n = lab.shape[0]
    i0, i1 = max(cx - radius, 0), min(cx + radius + 1, n)
    j0, j1 = max(cy - radius, 0), min(cy + radius + 1, n)
    ii, jj = np.nonzero(lab[i0:i1, j0:j1] == want)
    if not len(ii):
      return None
    d = (ii + i0 - cx) ** 2 + (jj + j0 - cy) ** 2
    k = int(np.argmin(d))
    return int(ii[k] + i0), int(jj[k] + j0)

  def plan(self, start, goal, step=96.0):
    """A* over free cells, 8-connected, cost weighted so well-travelled
    cells are preferred slightly. Returns world waypoints about `step`
    apart (the goal itself is appended), or None when unreachable."""
    s = self.nearest_free(*start)
    if self.hard_edges and s is not None:
      g = self.nearest_reachable(s, *goal)
    else:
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
          if dx and dy and self.no_corner_cut and not all(
              free[m] and self.seen(c, m) and self.seen(m, nb)
              for m in ((c[0] + dx, c[1]), (c[0], c[1] + dy))):
            continue   # on foot: a diagonal past water drowned job 2's walks
          # Diagonal moves are allowed even between blocked cells: the
          # map is thin, and the driver has its own stuck recovery.
          # Cost follows how often cars were really there: cells the
          # closing added (count 0) can be walls between two roads (the
          # rows y 7424-7456 between the roads at y 7360 and 7520 are
          # such a wall, where run 3 and the first scripted drives stalled).
          cnt = self.counts[nb]
          w = (self.WEIGHTS[0] if cnt >= 8 else self.WEIGHTS[1] if cnt >= 2
               else self.WEIGHTS[2] if cnt else self.WEIGHTS[3])
          w *= 1.0 + self.EDGE_COST * max(0.0, 3.0 - float(self.clear[nb]))
          if not self.seen(c, nb):
            if self.hard_edges:
              continue
            w *= self.UNSEEN_MOVE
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
  p.add_argument('--grid', nargs='?', const=DEFAULT_GRID_PATH, default=None,
                 help='plan on the city map grid (tools/map_grid.py) instead')
  args = ap.parse_args()
  if args.cmd == 'build':
    grid, edges = build(args.replay)
    Roadmap(grid, edges).save(args.out)
    print(f'{int((grid >= 1).sum())} visited cells -> {args.out}')
  else:
    rm = Roadmap.from_grid(args.grid) if args.grid else Roadmap.load(args.map)
    wps = rm.plan(tuple(args.xy[:2]), tuple(args.xy[2:]))
    if wps is None:
      print('unreachable')
    else:
      print(len(wps), 'waypoints')
      for w in wps:
        print(f'  ({w[0]:.0f}, {w[1]:.0f})')


if __name__ == '__main__':
  main()
