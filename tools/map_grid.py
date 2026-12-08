#!/usr/bin/env python3
r"""Turn a GTA 1 city map (``.cmp``, e.g. the PC game's ``NYC.CMP``) into
a block grid of roads, pavements, buildings and water.

The map is 256 x 256 columns of up to 6 cubes. One column is one map
block, 64 world units square, the same grid as ``mission.ini``
(``tools/mission_db.py``): block ``b`` covers world ``64*b`` to
``64*b + 64``. Every cube has a type (air, water, road, pavement, field,
building), and road cubes carry the traffic direction(s) of their lane.

    python tools/map_grid.py config/nyc.cmp -o config/nyc_grid.npz
    python tools/map_grid.py config/nyc.cmp --show 100 98 136 124

No game data ships with the repo: run this on your own copy. Liberty
City is ``NYC.CMP`` from the PC game's ``GTADATA``.

Arrays in the .npz, all indexed ``[x, y]`` (block units) like
``learning/options/roadmap.py``; levels count down from the top (0 =
highest), so a column's ground is usually level 3:

    cube_type[x, y, level]  0 air ... 5 building (TYPES), -1 = no cube
    cube_map[x, y, level]   the cube's raw 16-bit type_map
    rail[x, y, level]       type_map_ext bit 7: railway track (field cubes,
                            plus a few road cubes at level crossings)
    surface[x, y]           type of the highest non-air cube
    level[x, y]             its level (lower = higher up); -1 = none
    dirs[x, y]              traffic bits of a surface road cube:
                            1 up (-y), 2 down (+y), 4 left (-x), 8 right (+x)
    slope[x, y]             slope bits of the surface cube; non-zero = ramp

File layout (version 331): a 28-byte header (version, style, sample,
reserved, then the byte sizes of the route, object-position, column,
block and navigation sections), a 256 x 256 table of u32 byte offsets
into the column data, the columns (u16 ``h`` = empty levels above the
column, then ``6 - h`` u16 cube indices, highest first), and the cubes
(8 bytes each: u16 type_map, u8 type_map_ext, u8 face textures left,
right, top, bottom, lid). type_map bits 0-3 are the traffic directions,
4-6 the type, 8-13 the slope.

Checked: the decoded lanes form two-lane roads with opposite directions,
kerbed by pavement, and the known points (spawn and phones on pavement,
garage door a building, Jimmy's car on road) decode as expected; see
``CHECKS``.
"""
import argparse, struct, sys

import numpy as np

TYPES = ('air', 'water', 'road', 'pavement', 'field', 'building')
AIR, WATER, ROAD, PAVEMENT, FIELD, BUILDING = range(6)
LEVELS = 6
HEADER = struct.Struct('<IBBHIIIII')

# (block x, block y, expected surface type, what) -- Liberty City (NYC.CMP)
CHECKS = [
    (105, 119, PAVEMENT, 'player spawn'),
    (124, 136, PAVEMENT, 'South Park phone row'),
    (109, 121, PAVEMENT, 'South West Park subway phone'),
    (114, 104, BUILDING, "Dulli's garage door"),
    (167, 97, ROAD, "Jimmy's car"),
]


def read_cmp(data):
    """Dict of grid arrays (see module docstring) from .cmp file bytes."""
    (version, _style, _sample, _res, _route, _objpos, col_size, blk_size,
     _nav) = HEADER.unpack_from(data, 0)
    if version != 331:
        raise ValueError(f'unexpected .cmp version {version} (want 331)')
    base = np.frombuffer(data, '<u4', 256 * 256, HEADER.size).reshape(256, 256)
    col0 = HEADER.size + 256 * 256 * 4
    blk0 = col0 + col_size
    cubes = np.frombuffer(data, '<u1', blk_size, blk0).reshape(-1, 8)
    type_map = cubes[:, 0].astype(np.int32) | (cubes[:, 1].astype(np.int32) << 8)
    rail_bit = (cubes[:, 2] & 0x80) > 0       # type_map_ext bit 7: railway

    cube_map = np.zeros((256, 256, LEVELS), np.int32)
    present = np.zeros((256, 256, LEVELS), bool)
    rail = np.zeros((256, 256, LEVELS), bool)
    for y in range(256):
        for x in range(256):
            o = col0 + int(base[y, x])          # the offset table is [y][x]
            h = struct.unpack_from('<H', data, o)[0]
            ids = struct.unpack_from(f'<{LEVELS - h}H', data, o + 2)
            cube_map[x, y, h:] = type_map[list(ids)]
            rail[x, y, h:] = rail_bit[list(ids)]
            present[x, y, h:] = True
    cube_type = np.where(present, (cube_map >> 4) & 7, -1).astype(np.int8)

    solid = cube_type > AIR
    any_solid = solid.any(-1)
    level = np.where(any_solid, solid.argmax(-1), -1).astype(np.int8)
    lv = np.maximum(level, 0)[..., None]
    top_map = np.take_along_axis(cube_map, lv, -1)[..., 0]
    surface = np.where(any_solid, (top_map >> 4) & 7, AIR).astype(np.int8)
    dirs = np.where(surface == ROAD, top_map & 15, 0).astype(np.uint8)
    slope = np.where(any_solid, (top_map >> 8) & 63, 0).astype(np.uint8)
    return dict(cube_type=cube_type, cube_map=cube_map, rail=rail,
                surface=surface,
                level=level, dirs=dirs, slope=slope)


def render(grid, x0, y0, x1, y1):
    """ASCII map: lanes as arrows (^ v < >), '+' a junction, R road
    without a direction, P pavement, F field, B building, ~ water."""
    arrow = {1: '^', 2: 'v', 4: '<', 8: '>'}
    lines = ['     ' + ''.join(str(x % 10) for x in range(x0, x1))]
    for y in range(y0, y1):
        row = []
        for x in range(x0, x1):
            t = int(grid['surface'][x, y])
            if t == ROAD:
                d = int(grid['dirs'][x, y])
                row.append(arrow.get(d, '+' if d else 'R'))
            else:
                row.append('.~RPFB67'[t])
        lines.append(f'{y:4} ' + ''.join(row))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmp', help='city map, e.g. GTADATA/NYC.CMP')
    ap.add_argument('-o', '--out', help='write the grid .npz here')
    ap.add_argument('--show', nargs=4, type=int, metavar=('X0', 'Y0', 'X1', 'Y1'),
                    help='print an ASCII map of these blocks')
    args = ap.parse_args()
    with open(args.cmp, 'rb') as f:
        grid = read_cmp(f.read())
    s = grid['surface']
    print('surface blocks: ' + ', '.join(
        f'{TYPES[k]} {int((s == k).sum())}' for k in range(len(TYPES))))
    if 'nyc' in args.cmp.lower():
        for bx, by, want, what in CHECKS:
            got = int(s[bx, by])
            print(f"  {'ok  ' if got == want else 'FAIL'} {what:30s} "
                  f'({bx},{by}) {TYPES[got]}')
    if args.show:
        print(render(grid, *args.show))
    if args.out:
        np.savez_compressed(args.out, **grid)
        print('->', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
