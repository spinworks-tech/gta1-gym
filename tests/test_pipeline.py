#!/usr/bin/env python3
"""End-to-end tests of the plumbing, against tests/mock_core.c.

These never touch the real BIOS or disc; they prove that the ctypes
frontend, the Gymnasium env, the shared-memory vector env, savestate
resets, determinism and the RAM scanner all work. Run:

    .venv/bin/python tests/test_pipeline.py
"""

import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from gta1env.env import GTA1Config, GTA1Env  # noqa: E402
from gta1env.libretro import LibretroCore  # noqa: E402
from gta1env.ram import RamMap  # noqa: E402
from gta1env.vec import SubprocVecEnv  # noqa: E402

MOCK = os.path.join(HERE, "mock_core_libretro.so")
DUMMY_ROM = os.path.join(ROOT, "scratch", "dummy.mock")
RAM_MAP = os.path.join(ROOT, "scratch", "test_ram_map.json")
MOCK_BOOT_STATE = os.path.join(ROOT, "scratch", "mock_boot.state")

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" +
          (f" -- {detail}" if detail else ""))


def mock_cfg(**kw):
    # boot_state must point somewhere of our own: the default is
    # config/boot.state, which holds a real PlayStation savestate once the
    # game has been set up, and the mock core would load it as garbage RAM.
    base = dict(core_path=MOCK, rom_path=DUMMY_ROM, require_assets=False,
                ram_map_path=RAM_MAP, boot_state=MOCK_BOOT_STATE,
                boot_frames=10, noop_max=0,
                frameskip=4, episode_steps=200)
    base.update(kw)
    return base


def write_ram_map():
    rm = RamMap(path=RAM_MAP)
    rm.set("cash", 0x800A1234, size=4, note="mock cash")
    rm.set("health", 0x800B5678, size=1, note="mock health")
    rm.set("player_x", 0x800C0000, size=4, signed=True)
    rm.set("player_y", 0x800C0004, size=4, signed=True)
    rm.set("game_over", 0x800C0010, size=1)
    rm.save(RAM_MAP)


def test_core():
    print("\n== libretro frontend ==")
    open(DUMMY_ROM, "wb").close()
    core = LibretroCore(MOCK, os.path.join(ROOT, "bios"))
    av = core.load_game(DUMMY_ROM)
    check("load_game", av["base_width"] == 320 and av["base_height"] == 240,
          str(av))
    frame = core.run()
    check("frame shape", frame is not None and frame.shape == (240, 320, 3),
          None if frame is None else str(frame.shape))
    check("XRGB8888 decode", frame is not None and
          tuple(frame[0, 0]) == (0x20, 0x20, 0x20), str(tuple(frame[0, 0])))

    ram = core.memory()
    check("system RAM view", ram is not None and ram.size == 2 * 1024 * 1024)

    # Input must actually reach the core.
    x0 = int(np.frombuffer(ram[0xC0000:0xC0004].tobytes(), np.int32)[0])
    core.set_buttons(["right"])
    for _ in range(10):
        core.run()
    x1 = int(np.frombuffer(ram[0xC0000:0xC0004].tobytes(), np.int32)[0])
    check("input reaches core", x1 > x0, f"x {x0} -> {x1}")

    # Savestates must round-trip exactly.
    blob = core.serialize()
    core.set_buttons(["left"])
    for _ in range(20):
        core.run()
    x2 = int(np.frombuffer(ram[0xC0000:0xC0004].tobytes(), np.int32)[0])
    core.unserialize(blob)
    x3 = int(np.frombuffer(ram[0xC0000:0xC0004].tobytes(), np.int32)[0])
    check("savestate restores state", x2 != x1 and x3 == x1,
          f"{x1} -> {x2} -> restored {x3}")
    core.close()


def test_env():
    print("\n== GTA1Env ==")
    write_ram_map()
    env = GTA1Env(GTA1Config(**mock_cfg()))
    obs, info = env.reset()
    check("obs shape/dtype", obs.shape == (4, 84, 84) and obs.dtype == np.uint8,
          f"{obs.shape} {obs.dtype}")
    check("ram fields in info", "cash" in info and "health" in info,
          str(sorted(info)))

    # Reaching the pad pays cash and running out of health kills you; the
    # shaper must produce a positive and a negative event respectively.
    rng = np.random.default_rng(0)
    events = []
    term = trunc = False
    for _ in range(env.cfg.episode_steps + 5):
        obs, r, term, trunc, info = env.step(int(rng.integers(
            env.action_space.n)))
        if r != 0.0:
            events.append(r)
        if term or trunc:
            break
    check("reward credits cash gains", any(e > 0 for e in events),
          f"events {events}, cash {info.get('cash')}")
    check("reward penalises death", any(e < 0 for e in events) or not term,
          f"events {events}, health {info.get('health')}")
    check("frame stack advances", obs[0].tobytes() != obs[-1].tobytes())

    check("truncates at limit", trunc or term, f"term={term} trunc={trunc}")
    env.close()


def test_determinism():
    print("\n== determinism ==")
    actions = [(i * 7) % 14 for i in range(60)]
    traces = []
    for _ in range(2):
        env = GTA1Env(GTA1Config(**mock_cfg()))
        env.reset(seed=3)
        trace = []
        for a in actions:
            obs, r, _, _, info = env.step(a)
            trace.append((float(r), int(info.get("player_x", 0)),
                          obs.sum()))
        traces.append(trace)
        env.close()
    check("same inputs -> same trajectory", traces[0] == traces[1],
          "first divergence: " + str(next((i for i, (a, b) in enumerate(
              zip(*traces)) if a != b), None)))


def test_gym_api():
    print("\n== Gymnasium API ==")
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env
    import gta1env  # registers GTA1-v0

    env = gym.make("GTA1-v0", **mock_cfg(noop_max=5))
    check("gym.make resolves GTA1-v0", env is not None)
    try:
        check_env(env.unwrapped, skip_render_check=True)
        check("passes gymnasium env_checker", True)
    except Exception as exc:
        check("passes gymnasium env_checker", False, str(exc)[:160])
    env.close()

    # Same seed must give the same first observation.
    seeds = []
    for _ in range(2):
        e = gym.make("GTA1-v0", **mock_cfg(noop_max=5))
        obs, _ = e.reset(seed=123)
        seeds.append(obs.tobytes())
        e.close()
    check("reset(seed) is reproducible", seeds[0] == seeds[1])

    e = gta1env.make(**mock_cfg())
    check("gta1env.make() returns a single env", hasattr(e, "action_space"))
    e.close()


def test_vec():
    print("\n== SubprocVecEnv ==")
    n = 4
    vec = SubprocVecEnv(n, cfg_kwargs=mock_cfg(), base_seed=7)
    obs, infos = vec.reset()
    check("vec obs block", obs.shape == (n, 4, 84, 84), str(obs.shape))
    check("workers report ram fields",
          all("cash" in s["ram_fields"] for s in vec.specs))

    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    steps = 60
    for _ in range(steps):
        obs, rewards, terms, truncs, infos = vec.step(
            rng.integers(vec.num_actions, size=n))
    dt = time.perf_counter() - t0
    check("shared memory differs per env",
          len({obs[i].tobytes() for i in range(n)}) > 1)
    check("rewards vector", rewards.shape == (n,) and rewards.dtype ==
          np.float32)
    print(f"       mock throughput: {steps*n/dt:.0f} steps/s over {n} procs")

    # Autoreset path
    long_vec_steps = 0
    saw_reset = False
    while long_vec_steps < 250 and not saw_reset:
        obs, rewards, terms, truncs, infos = vec.step(
            rng.integers(vec.num_actions, size=n))
        saw_reset = any(i.get("episode_ended") for i in infos)
        long_vec_steps += 1
    check("autoreset on episode end", saw_reset,
          f"after {long_vec_steps} steps")

    # Group-wise stepping: the two halves must advance independently, which
    # is what lets the trainer overlap emulation with GPU work.
    a, b = slice(0, 2), slice(2, 4)
    vec.step_async([0, 0], a)
    vec.step_async([1, 1], b)
    oa, ra, _, _, ia = vec.step_wait(a)
    ob, rb, _, _, ib = vec.step_wait(b)
    check("group step shapes", oa.shape == (2,) + vec.single_obs_shape
          and ra.shape == (2,), f"{oa.shape} {ra.shape}")
    check("groups return their own infos", len(ia) == 2 and len(ib) == 2)
    try:
        vec.step_async([0, 0], a)
        vec.step_async([0, 0], a)
        double = False
    except RuntimeError:
        double = True
    finally:
        vec.step_wait(a)
    check("double step_async on a group is refused", double)
    vec.close()


def test_scanner():
    print("\n== ram_scan ==")
    snap_dir = os.path.join(ROOT, "scratch", "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    core = LibretroCore(MOCK, os.path.join(ROOT, "bios"))
    core.load_game(DUMMY_ROM)
    ram = core.memory()

    # The memory view is zero-copy, so writing through it is the same as
    # the game writing: a good way to plant known values for the scanner.
    names = []
    for target in (100, 250, 900):
        ram[0xA1234:0xA1238] = np.frombuffer(
            target.to_bytes(4, "little"), dtype=np.uint8)
        for _ in range(3):
            core.run()                      # let unrelated RAM churn
        readback = int(np.frombuffer(ram[0xA1234:0xA1238].tobytes(),
                                     np.uint32)[0])
        if readback != target:
            check("RAM view is writable", False,
                  f"wrote {target}, read {readback}")
            core.close()
            return
        path = os.path.join(snap_dir, f"selftest_{target}.npy")
        np.save(path, ram.copy())
        names.append((f"selftest_{target}", target))
    check("RAM view is writable", True)
    core.close()

    cmd = [sys.executable, os.path.join(ROOT, "tools", "ram_scan.py"),
           "known"] + sum((["--at", f"{n}={v}"] for n, v in names), [])
    res = subprocess.run(cmd, capture_output=True, text=True)
    check("scanner finds the planted address", "0x800A1234" in res.stdout,
          (res.stdout or res.stderr).strip().splitlines()[0]
          if (res.stdout or res.stderr) else "no output")
    for n, _ in names:
        os.remove(os.path.join(snap_dir, f"{n}.npy"))


def test_boot_states():
    """A directory of start states must actually be sampled."""
    print("\n== boot state diversity ==")
    import shutil
    import tempfile
    from gta1env.env import GTA1Config, GTA1Env

    tmp = tempfile.mkdtemp(prefix="bootstates_")
    try:
        # Build three distinct states by walking the mock core apart.
        env = GTA1Env(GTA1Config(**mock_cfg()))
        try:
            env.reset(seed=0)
            # The mock only moves on left/right, so steer deliberately
            # rather than trusting an arbitrary action index.
            right = next(i for i, a in enumerate(env.actions)
                         if "turn_right" in a)
            left = next(i for i, a in enumerate(env.actions)
                        if "turn_left" in a)
            # px clamps at both edges, so pin to the left one first: the
            # snapshots are then spaced the same way wherever we began.
            for _ in range(120):
                env.step(left)
            marks = []
            for i in range(3):
                for _ in range(12):
                    env.step(right)
                blob = env.core.serialize()
                with open(os.path.join(tmp, f"{i:02d}.state"), "wb") as fh:
                    fh.write(blob)
                marks.append(env._read_state().get("player_x"))
        finally:
            env.close()
        check("distinct states written", len(set(marks)) == 3, str(marks))

        env = GTA1Env(GTA1Config(**mock_cfg(boot_state=tmp)))
        try:
            check("directory of states loaded", len(env._boot_blobs) == 3,
                  f"{len(env._boot_blobs)} blobs")
            seen = set()
            starts = set()
            for seed in range(25):
                _, info = env.reset(seed=seed)
                seen.add(info["boot_index"])
                starts.add(info.get("player_x"))
            check("resets sample several start states", len(seen) > 1,
                  f"indices seen: {sorted(seen)}")
            check("sampled states differ in RAM", len(starts) > 1,
                  f"{len(starts)} distinct player_x")
        finally:
            env.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_reward_reweighting():
    """set_reward_scales must reach the shaper, including over the pipe."""
    print("\n== reward reweighting ==")
    from gta1env.env import GTA1Config, GTA1Env
    from gta1env.vec import SubprocVecEnv

    env = GTA1Env(GTA1Config(**mock_cfg(distance_scale=0.01)))
    try:
        env.reset(seed=0)
        out = env.set_reward_scales(distance_scale=0.0, score_scale=0.5)
        check("scales applied to shaper",
              env.shaper.distance_scale == 0.0
              and env.shaper.score_scale == 0.5, str(out))
        bad = False
        try:
            env.set_reward_scales(nonsense=1.0)
        except TypeError:
            bad = True
        check("unknown scale is refused", bad)
    finally:
        env.close()

    vec = SubprocVecEnv(2, cfg_kwargs=mock_cfg(distance_scale=0.01),
                        base_seed=0, pin_cpus=False)
    try:
        vec.reset()
        res = vec.call("set_reward_scales", distance_scale=0.0)
        check("broadcast reaches every worker",
              len(res) == 2 and all(r["distance_scale"] == 0.0 for r in res),
              str(res))

        # A call() while a step is in flight used to read that step's
        # reply and leave its own for the next step_wait, which then
        # unpacked an info dict: "too many values to unpack". Silent
        # stream corruption -- it must refuse instead.
        vec.step_async([0, 0])
        refused = False
        try:
            vec.call("set_reward_scales", distance_scale=0.5)
        except RuntimeError:
            refused = True
        check("call() with a step in flight is refused", refused)
        vec.step_wait()
        # ...and the stream still works afterwards.
        res = vec.call("set_reward_scales", distance_scale=0.25)
        check("pipe still usable after the refusal",
              all(r["distance_scale"] == 0.25 for r in res), str(res))

        # The per-group form is the one the trainer uses while pipelined.
        g = slice(0, 1)
        vec.step_async([0], group=g)
        vec.step_wait(g)
        res = vec.call("set_reward_scales", distance_scale=0.1, group=g)
        check("per-group call on an idle group works",
              len(res) == 1 and res[0]["distance_scale"] == 0.1, str(res))
    finally:
        vec.close()


def test_teleport_check():
    """The death-by-teleport test must read ctrl_x/y, not player_x/y.

    player_x/y freeze in a vehicle, so leaving a car after a long drive
    snaps them by the whole drive. That is not a death."""
    from gta1env.ram import RewardShaper
    print("teleport check")
    sh = RewardShaper(respawn_distance=1500.0)
    base = dict(player_x=0.0, player_y=0.0, ctrl_x=1800.0, ctrl_y=0.0)
    sh.reset(base)
    _, dead = sh(dict(base, player_x=1800.0))
    check("leaving a car after a long drive is not a death", not dead)
    _, dead = sh(dict(base, player_x=7000.0, ctrl_x=7000.0))
    check("a real teleport (ctrl jumps too) is a death", dead)
    sh = RewardShaper(respawn_distance=1500.0)
    sh.reset(dict(player_x=0.0, player_y=0.0))
    _, dead = sh(dict(player_x=2000.0, player_y=0.0))
    check("maps without ctrl_x/y fall back to player_x/y", dead)


def test_mission_db():
    """tools/mission_db.py parses mission.ini syntax and converts units.

    Synthetic lines in the file's format; no game data needed."""
    import tempfile
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from mission_db import build
    print("mission db")
    ini = """[1]

Test City, 22, nyc.cmp, 0,
100 1 1 1 1 0
5 1 (105,119,4) PLAYER 4 256
6 (864,14114,192) CRANE 1 512
7 1(10,20,4) POWERUP 2 0 {no space before the bracket}
8 (0,0,0) FUTURE 41 0
-1
10 ARROW 5 0 0 0 0
11 MOBILE_BRIEF 0 0 0 0 1001
-1[2]

Other, 22, sanb.cmp, 0,
100 1 1 1 1 0
-1
-1
\x1a"""
    with tempfile.TemporaryDirectory() as d:
        con, counts = build(ini.splitlines(True), os.path.join(d, "m.db"))
        check("both sections, incl. one glued to '-1'",
              counts.get("mission") == 2)
        check("nothing unparsed", counts.get("unparsed", 0) == 0)
        row = con.execute("SELECT units, world_x, world_y FROM objects "
                          "WHERE id=5").fetchone()
        check("block position -> block centre in world units",
              row == ("block", 6752.0, 7648.0))
        row = con.execute("SELECT units, world_x, world_z FROM objects "
                          "WHERE id=6").fetchone()
        check("large coordinates are world units",
              row == ("world", 864.0, 192.0))
        check("placeholder (0,0,0) is unset", con.execute(
            "SELECT units FROM objects WHERE id=8").fetchone() == ("unset",))
        check("comment split off", con.execute(
            "SELECT a1, comment FROM objects WHERE id=7").fetchone()
            == (2, "no space before the bracket"))
        check("arrow view joins its object", con.execute(
            "SELECT type FROM arrow_targets").fetchone() == ("PLAYER",))
        con.close()


def _synthetic_cmp(columns, cubes):
    """Bytes of a version-331 .cmp: columns[(x, y)] = cube ids highest
    first (6 - h of them; others default to one ground cube 0); cubes =
    list of type_map values, or (type_map, type_map_ext) pairs."""
    import struct
    col_data, offsets, cache = b"", {}, {}
    def col(ids):
        nonlocal col_data
        key = tuple(ids)
        if key not in cache:
            cache[key] = len(col_data)
            col_data += struct.pack(f"<H{len(ids)}H", 6 - len(ids), *ids)
        return cache[key]
    base = bytearray()
    for y in range(256):
        for x in range(256):
            base += struct.pack("<I", col(columns.get((x, y), [0, 0, 0])))
    blk = b"".join(struct.pack("<H6B", *(t if isinstance(t, tuple) else (t, 0)),
                               0, 0, 0, 0, 0) for t in cubes)
    head = struct.pack("<IBBHIIIII", 331, 1, 0, 0, 0, 0, len(col_data),
                       len(blk), 0)
    return head + bytes(base) + col_data + blk


def test_map_grid():
    """tools/map_grid.py decodes .cmp columns, and Roadmap.from_grid turns
    them into a planner with walls between levels. Synthetic map."""
    import tempfile
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    sys.path.insert(0, os.path.join(ROOT, "learning", "options"))
    from map_grid import read_cmp, ROAD, PAVEMENT, BUILDING, AIR, FIELD
    from roadmap import Roadmap
    print("map grid")
    t = lambda ty, d=0, slope=0: (ty << 4) | d | (slope << 8)
    # cubes: 0 air, 1 road east, 2 building, 3 road that is a ramp,
    # 4 railway track (a field cube with type_map_ext bit 7)
    cubes = [t(AIR), t(ROAD, 8), t(BUILDING), t(ROAD, 8, 1), (t(FIELD), 0x80)]
    ROAD3, ROAD2, RAMP2 = [1, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0]  # h=3 / h=2
    RAIL3 = [4, 0, 0]                    # track at street level
    UNDER_RAIL = [4, 1, 0, 0]            # elevated track over a road (h=2)
    HOUSE = [2, 2, 2, 2]                                         # h=2

    def world(bx, by):
        return (bx * 64 + 32, by * 64 + 32)

    def grid_for(detour, upper=()):
        """Road y=5 from x=10 to 19 at level 3, a house across it at x=15,
        a detour row y=6 over x=14-16 built from `detour` columns, and
        optionally a row y=7 from `upper`."""
        cols = {(x, 5): ROAD3 for x in range(10, 20)}
        cols[(15, 5)] = HOUSE
        for x, c in zip(range(14, 17), detour):
            cols[(x, 6)] = c
        for x, c in zip(range(14, 17), upper):
            cols[(x, 7)] = c
        return read_cmp(_synthetic_cmp(cols, cubes))

    with tempfile.TemporaryDirectory() as d:
        def planner(grid):
            path = os.path.join(d, "g.npz")
            np.savez_compressed(path, **grid)
            return Roadmap.from_grid(path)

        g = grid_for([ROAD3] * 3)
        check("road surface and lane bits",
              g["surface"][11, 5] == ROAD and g["dirs"][11, 5] == 8)
        check("house is the surface, at level 2",
              g["surface"][15, 5] == BUILDING and g["level"][15, 5] == 2)
        check("empty column has no surface", g["level"][0, 0] == -1)
        a, b = world(12, 5), world(18, 5)
        w = planner(g).plan(a, b)
        check("detour at the same level is taken",
              w is not None and any(p[1] > 6 * 64 for p in w))
        rm = planner(grid_for([ROAD2] * 3))
        w = rm.plan(a, b)
        check("detour one level up is a wall",
              w is None or all(p[0] < 15 * 64 for p in w[:-1]))
        # Ramps climb along y (slope code 1): up one at x=14, along the
        # upper road at y=7, down the other at x=16.
        w = planner(grid_for([RAMP2, HOUSE, RAMP2], [ROAD2] * 3)).plan(a, b)
        check("ramps join the levels",
              w is not None and any(p[0] > 16 * 64 for p in w[:-1]))
        # ... but are not entered from the side: with only row y=6
        # (ramp, upper road, ramp), leaving a ramp along x is a wall.
        w = planner(grid_for([RAMP2, ROAD2, RAMP2])).plan(a, b)
        check("no stepping off a ramp's side",
              w is None or all(p[0] < 15 * 64 for p in w[:-1]))
        check("railway bit decoded", grid_for([RAIL3] * 3)["rail"][14, 6, 3])
        check("line of sight stops at a level change",
              planner(grid_for([ROAD3] * 3)).clear_line(world(14, 5), world(14, 6))
              and not rm.clear_line(world(14, 5), world(14, 6)))
        w = planner(grid_for([RAIL3] * 3)).plan(a, b)
        check("railway track is a wall",
              w is None or all(p[0] < 15 * 64 for p in w[:-1]))
        w = planner(grid_for([UNDER_RAIL] * 3)).plan(a, b)
        check("road under an elevated track is open",
              w is not None and any(p[0] > 16 * 64 for p in w[:-1]))


def test_options():
    """learning/options: option mechanics that need no emulator."""
    print("\n== options (scripted manager) ==")
    sys.path.insert(0, os.path.join(ROOT, "learning", "options"))
    import numpy as np
    from options import (BACK, BACK_L, COAST, DriveTo, FWD, FWD_L, FWD_R, IN_CAR, WalkTo,
                         gear, rel_angle)
    from roadmap import CELL, Roadmap

    st = dict(x=1000.0, y=1000.0, mode=IN_CAR, heading=256.0)
    # heading 256 = east; a goal straight east has bearing 0 relative.
    check("rel_angle east", abs(rel_angle(st, (1100.0, 1000.0))) < 1e-6)
    # Goal north (-y): with turn_left raising the heading toward 512 =
    # north, the relative angle must be negative (= turn left).
    check("rel_angle north is left", rel_angle(st, (1000.0, 900.0)) < 0)

    # A forward press right after a reverse press is ignored by the game;
    # Option.step must put a COAST between them.
    opt = DriveTo((2000.0, 1000.0), radius=50.0, budget=100)
    opt.start(st)
    opt.last = BACK_L
    opt._act = lambda s: FWD
    a, status = opt.step(st)
    check("gear change releases first", a == COAST and status == "running")
    a, _ = opt.step(st)
    check("then forward goes through", a == FWD)
    check("gear()", gear(FWD) == 1 and gear(BACK) == -1 and gear(COAST) == 0)

    # enter_exit is not in drive_to's action set.
    check("enter_exit masked in drive_to", 12 not in DriveTo.allowed)
    check("enter_exit masked in walk_to", 12 not in WalkTo.allowed)
    from options import LEFT, RIGHT, ON_FOOT
    on_foot = dict(st, mode=ON_FOOT)
    w = WalkTo((1000.0, 2000.0), radius=16.0)
    w.start(on_foot)
    sides = []
    for _ in range(4):
        w.hist, w.t, w.settle, w.maneuver = [(1000.0, 1000.0)] * 12, 20, 0, []
        w._act(on_foot)
        sides.append((w.maneuver[7], len(w.maneuver)))
    check("walk_to blocked: each side twice, further each time",
          [k for k, _ in sides] == [LEFT, LEFT, RIGHT, RIGHT]
          and [n for _, n in sides] == [31, 41, 51, 61], str(sides))
    w.hist, w.t, w.settle, w.maneuver = [(1000.0, 1000.0)] * 12, 20, 0, []
    w._act(dict(on_foot, no_job=1))
    check("walk_to blocked before a job: the short sidestep", len(w.maneuver) == 29)

    # On the last leg to a park phone a walk-round stops once it faces
    # away (it answered the neighbouring booth); elsewhere it runs on.
    foot = dict(x=1000.0, y=1000.0, mode=2, heading=256.0)   # facing east
    for nw in (True, False):
        w = WalkTo((1000.0, 900.0), radius=16.0, no_wander=nw)
        w.start(foot)
        w.maneuver = [FWD] * 20
        w._act(foot)
        check(f"walk-round, no_wander={nw}: {'stops' if nw else 'continues'}",
              (len(w.maneuver) == 0) == nw)

    # A waypoint beside the car (within 2 radii, > 1.4 rad off the nose)
    # counts as passed; a final (patient) goal does not.
    wp = DriveTo((1000.0, 940.0), radius=50.0, budget=100)
    wp.start(st); wp.t = 5
    check("passed waypoint succeeds", wp._status(st) == "success")
    fin = DriveTo((1000.0, 940.0), radius=50.0, budget=100, patient=100.0)
    fin.start(st); fin.t = 5
    check("final goal beside is not success", fin._status(st) == "running")

    # Roadmap A*: an L-shaped road with a closing-filled shortcut cell that
    # must be avoided (cost 200), plus an unreachable island.
    n = 40
    counts = np.zeros((n, n), np.int32)
    counts[5:30, 5] = 50          # road along x at y = 5 (cells)
    counts[29, 5:30] = 50         # road along y at x = 29
    counts[35, 35] = 50           # island
    rm = Roadmap(counts, close=False)
    wps = rm.plan((5.5 * CELL, 5.5 * CELL), (29.5 * CELL, 29.5 * CELL))
    check("plan follows the road", wps is not None and len(wps) > 10
          and all(abs(w[1] - 5.5 * CELL) < CELL or abs(w[0] - 29.5 * CELL) < CELL
                  for w in wps[:-1]))
    check("plan ends at the goal", wps[-1] == (29.5 * CELL, 29.5 * CELL))
    check("island unreachable",
          rm.plan((5.5 * CELL, 5.5 * CELL), (35.5 * CELL, 35.5 * CELL)) is None)

    # A straight line may only replace a waypoint when it stays on driven
    # cells: along the road yes, across the corner of the block no.
    check("clear_line along the road",
          rm.clear_line((6.5 * CELL, 5.5 * CELL), (20.5 * CELL, 5.5 * CELL), margin=0))
    check("clear_line refuses a corner cut",
          not rm.clear_line((20.5 * CELL, 5.5 * CELL), (29.5 * CELL, 14.5 * CELL)))

    # Two parallel driven roads with a wall between: cells touch, but no
    # car ever moved across, so the plan must go round by the link.
    from roadmap import DIR_INDEX
    counts = np.zeros((n, n), np.int32)
    counts[5:30, 10] = 50
    counts[5:30, 11] = 50
    edges = np.zeros((n, n, 8), np.int32)
    for i in range(5, 29):
        edges[i, 10, DIR_INDEX[(1, 0)]] = 9
        edges[i, 11, DIR_INDEX[(1, 0)]] = 9
    edges[14, 10, DIR_INDEX[(0, 1)]] = 9      # the only crossing, at x = 14
    rm2 = Roadmap(counts, edges, close=False)
    wps = rm2.plan((6.5 * CELL, 10.5 * CELL), (8.5 * CELL, 11.5 * CELL), step=CELL)
    check("plan uses the seen crossing, not the wall",
          wps is not None and max(w[0] for w in wps) > 14 * CELL)

    # Car records: slot k at CAR_BASE + k * CAR_STRIDE, 16.16 x/y, heading.
    from options import (CAR_BASE, CAR_STRIDE, ENTER_EXIT, ExitCar, Wait,
                         read_cars)
    ram = np.zeros(2 * 1024 * 1024, np.uint8)
    o = CAR_BASE + 3 * CAR_STRIDE
    ram[o:o + 4] = np.frombuffer(int(10720 * 65536).to_bytes(4, "little"), np.uint8)
    ram[o + 4:o + 8] = np.frombuffer(int(6240 * 65536).to_bytes(4, "little"), np.uint8)
    ram[o + 0x84:o + 0x86] = (0, 3)           # heading 768
    check("read_cars", read_cars(ram) == [(3, 10720.0, 6240.0, 768)])

    # A car in the lane ahead: the driver steers off it and, close up at
    # speed, lifts off. No car, or a wanted level, and it drives on.
    drv = DriveTo((2000.0, 1000.0), radius=50.0, budget=100, avoid=True)
    drv.start(st)
    drv.hist = [(1000.0 - 12 * k, 1000.0) for k in range(9, -1, -1)]
    drv.t = 20
    busy = dict(st, cars=[(5, 1050.0, 1004.0, 256)], wanted=0)
    check("lifts off behind a car", gear(drv._act(busy)) == 0)
    check("drives on when clear", gear(drv._act(dict(st, cars=[], wanted=0))) == 1)
    check("drives on when wanted", gear(drv._act(dict(busy, wanted=1))) == 1)

    # Police: sprite 0x49 at car +0xCC; officers are peds with id >= 0xE0.
    from options import (PED_BASE, PED_STRIDE, POLICE_SPRITE, is_police,
                         read_peds)
    ram[o + 0xCC:o + 0xCE] = (POLICE_SPRITE, 0)
    check("is_police", is_police(ram, 3) and not is_police(ram, 4))
    for k, pid, z in ((0, 0xE6, 0x00FE0000), (4, 0xCF, 0x00FE0000),
                      (7, 0x0E, 0x00FE0000), (2, 0xD4, 0x00FEFFFF)):
        p = PED_BASE + k * PED_STRIDE
        ram[p + 4:p + 8] = np.frombuffer(int((9000 + k) * 65536).to_bytes(4, "little"), np.uint8)
        ram[p + 8:p + 12] = np.frombuffer(int(7700 * 65536).to_bytes(4, "little"), np.uint8)
        ram[p + 0xC:p + 0x10] = np.frombuffer(z.to_bytes(4, "little"), np.uint8)
        ram[p + 0x18:p + 0x1A] = (pid & 0xFF, pid >> 8)
    check("read_peds: officer, occupant, walker; player left out",
          read_peds(ram) == [(0, 9000.0, 7700.0, True, False),
                             (2, 9002.0, 7700.0, False, True),
                             (7, 9007.0, 7700.0, False, False)])

    # police=True: a police car ahead in the lane at speed means hold back
    # (throttle against the motion close up); not when wanted, not for an
    # oncoming one, and the plain driver ignores it.
    def driving(**kw):
        d = DriveTo((2000.0, 1000.0), radius=50.0, budget=100, **kw)
        d.start(st)
        d.hist = [(1000.0 - 12 * k, 1000.0) for k in range(9, -1, -1)]
        d.t = 20
        return d
    patrol = dict(st, cars=[], police=[(30, 1070.0, 1010.0, 256)], wanted=0)
    check("holds back behind police", driving(police=True)._act(patrol) == BACK)
    check("police ignored without the flag", gear(driving()._act(patrol)) == 1)
    check("no hold when wanted",
          gear(driving(police=True)._act(dict(patrol, wanted=1))) == 1)
    check("no hold for oncoming police", gear(driving(police=True)._act(
        dict(patrol, police=[(30, 1070.0, 1010.0, 768)]))) == 1)

    # Stopping is throttle against the motion (the brake button reverses
    # a stopped car), and neither wait nor exit_car may use anything else.
    w = Wait(budget=50)
    w.start(st)
    w.hist = [(1000.0, 1000.0), (1010.0, 1000.0)]      # rolling east = forward
    check("stop() opposes forward motion", w.stop(st) == BACK)
    w.hist = [(1010.0, 1000.0), (1000.0, 1000.0)]
    check("stop() opposes rolling back", w.stop(st) == FWD)
    check("exit_car has enter_exit, no brake",
          ENTER_EXIT in ExitCar.allowed and 9 not in ExitCar.allowed)

    # Job pay (issue #12): a big jump counts only while a job is held. The
    # carnage chain that ended a random walk as "paid" was +16,000 on foot
    # with no phone answered; the Dreamer adapter uses the same rule.
    from types import SimpleNamespace
    from gta1env.ram import job_paid
    from manager import ScriptedManager
    check("job pay with a job", job_paid(20000, no_job=0))
    check("carnage chain without a job is not pay", not job_paid(16000, no_job=1))
    check("small jump with a job is not pay", not job_paid(1000, no_job=0))
    check("reset garbage is not pay", not job_paid(2 ** 31, no_job=0))
    check("adapter threshold", not job_paid(16000, 0, threshold=20000))

    def outcome(prev_no_job, dscore):
        prev = dict(x=0.0, y=0.0, score=300, no_job=prev_no_job, failed=False)
        mgr = SimpleNamespace(prev=prev)
        return ScriptedManager.outcome(mgr, dict(prev, score=300 + dscore), False)
    check("manager: delivery is paid", outcome(0, 20000) == "paid")
    check("manager: chain without a job runs on", outcome(1, 16000) is None)

    # Learned drive_to (issue #8). step() is observe() + choose(_act()):
    # the training env calls the halves itself.
    from drive_policy import OBS_DIM, LearnedDriveTo, features
    a1 = DriveTo((2000.0, 1000.0), radius=50.0, budget=100)
    a2 = DriveTo((2000.0, 1000.0), radius=50.0, budget=100)
    for o in (a1, a2):
        o.start(st)
        o.last = BACK_L
    a1._act = lambda s: FWD
    stepped = a1.step(st)
    split = (a2.choose(FWD) if a2.observe(st) == "running" else None, "running")
    check("observe + choose == step", stepped == split == (COAST, "running")
          and a1.t == a2.t and a1.hist == a2.hist)

    class Fixed:
        def __init__(self, a):
            self.a, self.seen = a, None

        def __call__(self, obs):
            self.seen = obs
            return self.a
    rm3 = Roadmap(np.ones((n, n), np.int32), close=False)
    pol = Fixed(FWD)
    car_st = dict(st, cars=[(9, 1100.0, 1000.0, 256)], police=[(9, 1100.0, 1000.0, 256)],
                  wanted=0)
    ld = LearnedDriveTo((1300.0, 1000.0), pol, rm3, radius=80.0, budget=300,
                        slow_radius=0.0)
    ld.start(car_st)
    a, status = ld.step(car_st)
    obs = pol.seen
    check("learned drive_to acts through the policy", (a, status) == (FWD, "running"))
    check("features: shape and finite", obs.shape == (OBS_DIM,) and np.isfinite(obs).all())
    # goal dead ahead (east, heading 256): sin 0, cos 1; the police car
    # 100 units ahead: forward 0.4, lateral 0, flagged.
    car0 = 16 + 10
    check("features: car frame",
          abs(obs[0]) < 1e-6 and abs(obs[1] - 1) < 1e-6
          and abs(obs[car0] - 0.4) < 1e-6 and abs(obs[car0 + 1]) < 1e-6
          and obs[car0 + 4] == 1.0)
    check("features: road patch from the map", obs[-1] == 1.0)
    # Car velocities (forward / lateral in our frame) from the tracker.
    from drive_policy import OBS_DIM_V1
    from options import CarTracker
    fast = features(dict(car_st, car_vel={9: (10.0, -4.0)}), ld, rm3)
    check("features: car velocity in our frame",
          abs(fast[car0 + 6] - 0.5) < 1e-6 and abs(fast[car0 + 7] + 0.2) < 1e-6,
          str(fast[car0 + 6:car0 + 8]))
    check("features without velocity: run 1 shape",
          features(car_st, ld, rm3, car_vel=False).shape == (OBS_DIM_V1,))
    tr = CarTracker()
    for x in (1000.0, 1015.0, 1046.0, 1062.0, 1077.0):
        v = tr.update(dict(cars=[(9, x, 500.0, 256), (4, 300.0, 300.0, 0)]))
    check("tracker: uneven updates averaged", abs(v[9][0] - 19.25) < 1e-6 and v[4] == (0.0, 0.0),
          str(v))
    v = tr.update(dict(cars=[(9, 3000.0, 500.0, 256)]))
    check("tracker: a reused slot reads still", v[9] == (0.0, 0.0), str(v))

    # Follow penalty: closing speed on a police car ahead in our lane.
    from drive_env import closing_on_police
    tail = dict(x=1000.0, y=1000.0, mode=IN_CAR, heading=256.0, wanted=0,
                cars=[(3, 1000.0, 1000.0, 256), (30, 1060.0, 1005.0, 256)],
                police=[(30, 1060.0, 1005.0, 256)], car_vel={3: (18.0, 0.0), 30: (6.0, 0.0)})
    check("follow: gaining on the patrol car", abs(closing_on_police(tail) - 12.0) < 1e-6,
          str(closing_on_police(tail)))
    check("follow: not gaining is free",
          closing_on_police(dict(tail, car_vel={3: (5.0, 0.0), 30: (6.0, 0.0)})) == 0.0)
    check("follow: once wanted, no cost", closing_on_police(dict(tail, wanted=1)) == 0.0)
    behind = [(30, 940.0, 1005.0, 256)]
    check("follow: police behind is free",
          closing_on_police(dict(tail, police=behind)) == 0.0)
    check("follow: oncoming police is free",
          closing_on_police(dict(tail, police=[(30, 1060.0, 1005.0, 768)])) == 0.0)
    check("follow: other lane is free",
          closing_on_police(dict(tail, police=[(30, 1060.0, 1100.0, 256)])) == 0.0)

    # Shield: v3's police rule overrides the policy behind a police car.
    def shielded(**kw):
        d = LearnedDriveTo((2000.0, 1000.0), Fixed(FWD), rm3, radius=80.0, budget=300,
                           slow_radius=0.0, **kw)
        d.start(st)
        d.hist = [(1000.0 - 12 * k, 1000.0) for k in range(9, -1, -1)]
        d.t = 20
        return d
    check("shield holds back behind police", shielded(shield=True)._act(patrol) == BACK)
    check("no shield: the policy drives on", shielded()._act(patrol) == FWD)
    check("shield idle without police",
          shielded(shield=True)._act(dict(patrol, police=[])) == FWD)

    mgr = ScriptedManager(roadmap=rm3, worker=pol)
    check("worker drives waypoint legs",
          isinstance(mgr._drive((0.0, 0.0), radius=80.0, budget=300, slow_radius=0.0,
                                patient=0.0), LearnedDriveTo))
    check("final, approach and taken-car legs stay scripted",
          not any(isinstance(mgr._drive((0.0, 0.0), **kw), LearnedDriveTo) for kw in (
              dict(radius=48.0, slow_radius=200.0, patient=160.0),
              dict(radius=36.0, slow_radius=220.0, cruise=6.0, passable=False),
              dict(radius=90.0, slow_radius=260.0))))

    # A taken car that is slower than walking is left and banned; so is
    # one that turns out to carry a bomb.
    from manager import SLOW_STEPS
    from options import IN_CAR as _IN_CAR, EnterCar
    car_info = dict(ctrl_x=600.0, ctrl_y=600.0, ctrl_mode=_IN_CAR, heading=256,
                    target_x=1200.0, target_y=600.0, no_job=0, lives=4)
    mgr = ScriptedManager(roadmap=rm3)
    mgr.reset(car_info)
    mgr.taken = True
    for _ in range(SLOW_STEPS + 1):
        mgr.act(car_info)
    check("stuck taken car: get out", mgr.option.name == "exit_car"
          and mgr.no_take_until > mgr.t)
    mgr = ScriptedManager(roadmap=rm3)
    mgr.reset(car_info)
    mgr.taken = True
    mgr.act(dict(car_info, message="Take it easy with vehicles packed with explosives."))
    check("taken bomb truck: get out, not careful",
          mgr.option.name == "exit_car" and not mgr.careful)
    mgr = ScriptedManager(roadmap=rm3)
    mgr.reset(car_info)
    mgr.act(dict(car_info, message="Take it easy with vehicles packed with explosives."))
    check("job's bomb truck: careful", mgr.careful and mgr.option.name == "drive_to")
    mgr = ScriptedManager(roadmap=rm3)
    mgr.taken = True
    check("taken car drives with avoid", mgr._drive((0.0, 0.0), radius=80.0).avoid)
    # A taken car near its goal drives straight at it (the slow last leg),
    # skipping waypoints; a job car still follows them.
    near_info = dict(car_info, target_x=850.0)
    goals = {}
    for taken in (False, True):
        mgr = ScriptedManager(roadmap=rm3)
        mgr.reset(near_info)
        mgr.taken = taken
        mgr.act(near_info)
        goals[taken] = mgr.option.goal
    check("taken car near goal: last leg straight", goals[True] == (850.0, 600.0)
          and goals[False] != goals[True], str(goals))

    # Never take a job's own vehicle as transport (job 3's bomb truck).
    mgr = ScriptedManager(roadmap=rm3)
    mgr.reset(car_info)
    mgr.still = {1: (0, 0, 99), 2: (0, 0, 99)}
    walker = dict(x=10000.0, y=8500.0)
    pick = mgr._pick_car(dict(walker, cars=[(1, 10210.0, 8545.0, 512),
                                            (2, 10100.0, 8400.0, 0)]), (3488.0, 2144.0))
    check("job vehicle is not taken", pick is not None and pick[1] == 2)

    # Boarded another car than the arrow's: get out, walk round to the
    # far side of the arrow's vehicle.
    from options import ON_FOOT as _ON_FOOT
    bike = (2, 1000.0, 600.0, 0)
    mgr = ScriptedManager(roadmap=rm3, ram=None)
    foot = dict(car_info, ctrl_mode=_ON_FOOT, ctrl_x=940.0, ctrl_y=600.0,
                target_x=1000.0, target_y=600.0)
    mgr.reset(foot)
    mgr.option = EnterCar((1000.0, 600.0))
    mgr.option.start(dict(mgr.prev, cars=[bike]))
    inside = dict(foot, ctrl_mode=_IN_CAR)
    import manager as _m
    real_read = _m.read
    _m.read = lambda info, ram=None: dict(real_read(info), cars=[bike, (14, 940.0, 600.0, 0)])
    try:
        mgr.act(inside)
        got_out = mgr.option.name == "exit_car"
        mgr.act(foot)
        go_round = mgr.option.name == "walk_to" and mgr.option.goal == (1048.0, 600.0)
    finally:
        _m.read = real_read
    check("wrong car boarded: get out", got_out)
    check("wrong car boarded: walk to the far side", go_round)

    # The menu (issue #9): the scripted choices through it are the scripted
    # manager; a policy is held to the mask and may change its mind.
    from manager import DRIVE, ENTER, EXIT, SLOW, TAKE1, TAKE2, WAIT, WALK
    from menu import HOLD, MenuManager
    plain, menu = ScriptedManager(roadmap=rm3), MenuManager(roadmap=rm3)
    plain.reset(car_info), menu.reset(car_info)
    same = all(plain.act(car_info) == menu.act(car_info) for _ in range(400))
    check("menu: scripted choices play the same actions",
          same and plain.log == menu.log and len(menu.choices) > 0)
    mgr = MenuManager(roadmap=rm3)
    mgr.reset(car_info)
    mgr.final = (1200.0, 600.0)
    in_car = mgr.menu(dict(mgr.prev, mode=_IN_CAR))
    check("menu: in a car", in_car[DRIVE] and in_car[EXIT] and in_car[WAIT]
          and not (in_car[WALK] or in_car[ENTER] or in_car[TAKE1]))
    mgr.still = {1: (0, 0, 99), 2: (0, 0, 99)}
    cars = [(1, 800.0, 600.0, 0), (2, 650.0, 600.0, 0)]
    on_foot = dict(mgr.prev, mode=_ON_FOOT, cars=cars)
    mgr.final = (4000.0, 600.0)
    m = mgr.menu(on_foot)
    check("menu: on foot, two cars to take", m[WALK] and m[TAKE1] and m[TAKE2]
          and not (m[TAKE2 + 1] or m[ENTER] or m[DRIVE]))
    mgr.take_cars = 'job'
    check("menu: no car to take before a job is held",
          not mgr.menu(dict(on_foot, no_job=1))[TAKE1]
          and mgr.menu(dict(on_foot, no_job=0))[TAKE1])
    from run_scripted import job_at, paid_elsewhere
    check("a taxi job's pay is not job 2's", paid_elsewhere(2, 4560, 13112)
          and not paid_elsewhere(2, 7072, 502)
          and not paid_elsewhere(1, 7393, 6710))
    from summarize import delivered
    paid = dict(end='paid', job_at_start=False, accepted_at=9)
    check("pay for another job is not a delivery", job_at((3488, 2144)) == 2
          and delivered(dict(paid, wrong_job=False))
          and not delivered(dict(paid, wrong_job=True)))
    riding = dict(mgr.prev, mode=_IN_CAR, target=(7072.0, 544.0))
    bike = ScriptedManager(roadmap=rm3)
    bike.reset(car_info)
    bike.final = riding['target']
    slow = bike.pick(riding) == SLOW
    elsewhere = bike.pick(dict(riding, target=(7328.0, 6688.0))) == DRIVE
    bike.taken = True            # got back on with a take: still the bike
    back_on = bike.pick(dict(riding, cars=[(1, riding['x'], riding['y'], 0)])) == SLOW
    check("job 2's bike is ridden slowly, and only to Diego's",
          slow and elsewhere and back_on)
    bike.taken, bike.slow_bike = False, False
    check("--no-slow-bike rides at full speed", bike.pick(riding) == DRIVE)
    opt = mgr._run(TAKE2, on_foot)
    check("menu: take2 is the second nearest", opt.goal == (800.0, 600.0)
          and mgr.taking == 1, str(opt.goal))
    mgr = MenuManager(roadmap=rm3, policy=lambda m, st, mask, mid: SLOW if mid else DRIVE)
    mgr.reset(car_info)
    for _ in range(HOLD + 2):
        mgr.act(car_info)
    check("menu: a new choice after HOLD steps", mgr.item == SLOW
          and mgr.option.max_speed is not None, str(mgr.choices))

    # The arrow moves on the step a leg ends well: the policy is asked again.
    mgr = MenuManager(roadmap=rm3)
    mgr.reset(car_info)
    asked = []
    for goal in ((1200.0, 600.0), (1200.0, 600.0), (7072.0, 544.0)):
        mgr.final, mgr.log = goal, [("drive_to", goal, "success", 2)]
        mgr.pick(dict(mgr.prev, mode=_IN_CAR, target=goal))
        asked.append(len(mgr.choices))
    check("menu: asked again when the arrow moves as a leg ends",
          asked == [1, 1, 2] and mgr.item == SLOW, str(asked))

    # Blocked behind a stopped car with avoid on: back off, release, pull out.
    d = DriveTo((2000.0, 1000.0), radius=50.0, budget=300, avoid=True)
    blocked = dict(st, cars=[(5, 1040.0, 1000.0, 256)], police=[], wanted=0)
    d.start(blocked)
    d.hist = [(1000.0, 1000.0)] * 12
    d.t = 20
    first = d._act(blocked)
    check("blocked by a car: pass maneuver", first == BACK and d.passing
          and d.maneuver[9] == COAST and d.maneuver[10] in (FWD_L, FWD_R))
    d = DriveTo((2000.0, 1000.0), radius=50.0, budget=300)
    d.start(blocked)
    d.hist = [(1000.0, 1000.0)] * 12
    d.t = 20
    d._act(blocked)
    check("blocked, avoid off: old back-out", not d.passing)

    # Shoving a car along at a crawl (never "blocked": it moves 3-5 units
    # a step) with avoid on: after SHOVE_STEPS, pull out round it.
    from options import SHOVE_STEPS
    d = DriveTo((2000.0, 1000.0), radius=50.0, budget=300, avoid=True)
    x = 1000.0
    d.start(dict(blocked, x=x))
    acts = []
    for _ in range(SHOVE_STEPS + 3):
        x += 4.0
        s_ = dict(blocked, x=x, cars=[(5, x + 35.0, 1000.0, 256)])
        a, _ = d.step(s_)
        acts.append(a)
    check("shoving a car ahead: pull out", BACK in acts and d.passing, str(acts))
    d = DriveTo((1250.0, 1000.0), radius=50.0, budget=300, avoid=True)
    x = 1000.0
    d.start(dict(blocked, x=x, cars=[]))
    acts = []
    for _ in range(SHOVE_STEPS + 3):
        x += 4.0
        a, _ = d.step(dict(blocked, x=x, cars=[]))
        acts.append(a)
    check("crawling in the slow zone, lane clear: no pull-out", not d.passing)
    # ... but holding the throttle at a crawl far from the goal is
    # shoving something unseen (a tanker's record is ~95 units ahead).
    d = DriveTo((2000.0, 1000.0), radius=50.0, budget=300, avoid=True)
    x = 1000.0
    d.start(dict(blocked, x=x, cars=[]))
    d._act = lambda s, f=d._act: (setattr(d, 'last', FWD), f(s))[1]
    acts = []
    for _ in range(SHOVE_STEPS + 3):
        x += 4.0
        a, _ = d.step(dict(blocked, x=x, cars=[]))
        acts.append(a)
    check("throttle held at a crawl: pull out", d.passing, str(acts))


if __name__ == "__main__":
    if not os.path.exists(MOCK):
        raise SystemExit("build the mock core first: "
                         "gcc -O2 -fPIC -shared -o tests/mock_core_libretro.so "
                         "tests/mock_core.c")
    test_core()
    test_env()
    test_determinism()
    test_gym_api()
    test_vec()
    test_boot_states()
    test_reward_reweighting()
    test_teleport_check()
    test_mission_db()
    test_map_grid()
    test_scanner()
    test_options()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("failed: " + ", ".join(FAIL))
    sys.exit(1 if FAIL else 0)
