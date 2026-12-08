#!/usr/bin/env python3
r"""Turn the PC game's ``mission.ini`` into a SQLite database.

GTA 1's mission scripts list every phone, garage, car to steal, target and
trigger of every job, with positions. The PC release ships them as plain
text (``GTADATA/MISSION.INI``). This parses that file into three tables
and converts every position into the world units that PS1 RAM uses
(``player_x``, ``ctrl_x``, ``target_x`` ...), so a script position can be
checked against the game directly.

No game data ships with the repo: run this on your own copy.

    python tools/mission_db.py config/mission.ini --fxt config/english.fxt
    sqlite3 config/mission.db "SELECT * FROM arrow_targets WHERE section=1"
    sqlite3 config/mission.db "SELECT num, op, a1, world_x, world_y, text
                               FROM script WHERE section=1"

Section 1 is Liberty City. Its booth jobs start at command 100, 505,
1000 and 1500 (west to east); each runs to the next, success path
first, then the failure and recovery branches.

File format
-----------
::

    [1]                                       section (mission) number
    Easy Liberty City NEW, 22, nyc.cmp, 0,    name, style, map, ...
    100 1 1 1 1 0                             mission settings
    191 (114,104,3) DOOR 1 11 7               objects: id [reset] (x,y,z) TYPE args
    192 1 (124,136,4) MPHONES 27 3
    -1                                        end of objects
    10 ARROW 137 0 0 0 0                      commands: num OP args

Units
-----
Most objects give (x, y, z) in map blocks: x and y 0-255 from the top
left, z 0-7 levels. One block is 64 world units. Some objects (``PED``,
``FUTUREPED``, ``CRANE``, most ``TARGET``) give world units directly,
z included (192 = level 3). A line is read as world units when x or y
exceeds 255 or z exceeds 7; ``(0,0,0)`` is a placeholder (``unset``).
Block positions convert to the block centre, ``64 * b + 32``.

Checked against RAM (``RAM_CHECKS`` below, also stored in the database):
every checked position agrees to within 5 world units, most exactly.

Brief texts are the PC version's. The PS1 wording differs in places
(text 1003 swaps a crude word for "donuts"), so match a PS1 brief by its
text id or position, never by its exact string.
"""
import argparse, os, re, sqlite3, sys

BLOCK = 64
OBJ_RE = re.compile(
    r'^(?P<id>-?\d+)\s*(?P<reset>-?\d+)?\s*'
    r'\((?P<x>-?\d+),\s*(?P<y>-?\d+),\s*(?P<z>-?\d+)\)\s*'
    r'(?P<type>[A-Z_0-9]+)\s*(?P<args>[^{]*?)\s*(?:\{(?P<comment>.*)\})?\s*$')
CMD_RE = re.compile(
    r'^(?P<num>-?\d+)\s+(?P<op>[A-Z_][A-Z_0-9]*)\s*(?P<args>[^{]*?)\s*'
    r'(?:\{(?P<comment>.*)\})?\s*$')
SECTION_RE = re.compile(r'^\[(\d+)\]\s*$')

# Commands whose first argument is the object the yellow arrow points at.
ARROW_OPS = ('ARROW', 'ARROWCAR', 'ARROWPED')
# Commands whose first argument is a command number (or, for SURVIVE, a
# time), not an object id: in every use, a1 names an existing command.
# GOTO is not here: its a1 is a door, trigger or ped.
NON_OBJECT_OPS = ('KICKSTART', 'KILL_SIDE_PROC', 'KILL_SPEC_PROC',
                  'NEXT_KICK', 'SURVIVE')

# Script positions checked against PS1 RAM in this project
# (CLAUDE.md "Map blocks are 64 world units"). Section 1 is Liberty City.
RAM_CHECKS = [
    # section, object id, what, ram_x, ram_y, ram source
    (1, 191, "Dulli's garage door (job 1 drop-off)", 7328, 6688,
     'target_x/y while in Jimmy\'s car'),
    (1, 189, "Jimmy's car (job 1)", 10720, 6240,
     'target_x/y after accepting job 1'),
    (1, 137, 'South Park phone row (arrow with no job)', 7935, 8736,
     'target_x/y with no job held'),
    (1, 72, 'South West Park subway phone (job 1 follow-up)', 7008, 7776,
     'target_x/y when the follow-up is offered'),
    (1, 294, 'player spawn', 6752, 7648,
     'player_x/y in config/boot.state'),
    (1, 293, 'car parked at the spawn', 6816, 7643,
     'car record slot 7 in config/boot.state'),
    (1, 157, 'docks crane (job 4 target)', 864, 14112,
     'target_x/y after accepting booth 4'),
    (1, 221, 'bike (job 2 first target)', 3488, 2144,
     'target_x/y after accepting booth 2'),
    (1, 230, 'truck (job 3 first target)', 10208, 8544,
     'target_x/y after accepting booth 3'),
    (1, 231, 'bomb drop (job 3 second target)', 11744, 2272,
     'target_x/y in the truck'),
    (1, 224, "Diego's garage door (job 2 drop-off)", 7072, 544,
     "target_x/y on job 2's bike"),
]


def to_world(x, y, z):
    """(units, world_x, world_y, world_z) for a raw script position."""
    if x == y == z == 0:
        return 'unset', None, None, None
    if x > 255 or y > 255 or z > 7:
        return 'world', float(x), float(y), float(z)
    c = BLOCK / 2
    return 'block', x * BLOCK + c, y * BLOCK + c, float(z * BLOCK)


def ints(s):
    out = []
    for tok in s.split():
        try:
            out.append(int(tok))
        except ValueError:
            out.append(None)
    return out


def parse(lines):
    """Yield ('mission'|'object'|'command'|'unparsed', dict) records."""
    section, header_seen, in_objects, settings_seen = None, False, False, False
    for n, raw in enumerate(lines, 1):
        line = raw.rstrip('\r\n')
        s = line.strip().rstrip('\x1a')   # DOS end-of-file marker
        if not s:
            continue
        # One section header shares a line with the previous '-1': '-1[1003]'
        if s.startswith('-1[') and not in_objects:
            s = s[2:]
        m = SECTION_RE.match(s)
        if m:
            section, header_seen, in_objects, settings_seen = \
                int(m.group(1)), False, False, False
            continue
        if section is None:
            continue
        if not header_seen:
            parts = [p.strip() for p in s.split(',')]
            yield 'mission', dict(
                section=section, name=parts[0],
                style=int(parts[1]) if len(parts) > 1 and parts[1].isdigit()
                else None,
                map=parts[2] if len(parts) > 2 else None, header=s,
                line_no=n)
            header_seen = True
            continue
        if not settings_seen:
            settings_seen, in_objects = True, True
            yield 'settings', dict(section=section, settings=s)
            continue
        if in_objects and s.startswith('-1') and s.split()[0] == '-1':
            in_objects = False
            continue
        if in_objects:
            m = OBJ_RE.match(s)
            if m:
                x, y, z = (int(m.group(k)) for k in 'xyz')
                units, wx, wy, wz = to_world(x, y, z)
                a = ints(m.group('args')) + [None] * 5
                yield 'object', dict(
                    section=section, id=int(m.group('id')), line_no=n,
                    reset=int(m.group('reset')) if m.group('reset') else None,
                    x=x, y=y, z=z, units=units,
                    world_x=wx, world_y=wy, world_z=wz,
                    block_x=int(wx // BLOCK) if wx is not None else None,
                    block_y=int(wy // BLOCK) if wy is not None else None,
                    type=m.group('type'), args=m.group('args'),
                    a1=a[0], a2=a[1], a3=a[2], a4=a[3], a5=a[4],
                    comment=m.group('comment'), raw=line)
                continue
        else:
            if s.split()[0] == '-1':        # end of commands
                continue
            m = CMD_RE.match(s)
            if m:
                a = ints(m.group('args')) + [None] * 5
                yield 'command', dict(
                    section=section, num=int(m.group('num')), line_no=n,
                    op=m.group('op'), args=m.group('args'),
                    a1=a[0], a2=a[1], a3=a[2], a4=a[3], a5=a[4],
                    comment=m.group('comment'), raw=line)
                continue
        yield 'unparsed', dict(section=section, line_no=n, raw=line)


SCHEMA = """
CREATE TABLE missions (section INTEGER PRIMARY KEY, name TEXT, style INTEGER,
  map TEXT, header TEXT, settings TEXT, line_no INTEGER);
CREATE TABLE objects (section INTEGER, id INTEGER, line_no INTEGER,
  reset INTEGER, x INTEGER, y INTEGER, z INTEGER, units TEXT,
  world_x REAL, world_y REAL, world_z REAL, block_x INTEGER, block_y INTEGER,
  type TEXT, args TEXT, a1 INTEGER, a2 INTEGER, a3 INTEGER, a4 INTEGER,
  a5 INTEGER, comment TEXT, raw TEXT);
CREATE TABLE commands (section INTEGER, num INTEGER, line_no INTEGER,
  op TEXT, args TEXT, a1 INTEGER, a2 INTEGER, a3 INTEGER, a4 INTEGER,
  a5 INTEGER, comment TEXT, raw TEXT);
CREATE TABLE unparsed (section INTEGER, line_no INTEGER, raw TEXT);
CREATE TABLE ram_checks (section INTEGER, object_id INTEGER, what TEXT,
  ram_x REAL, ram_y REAL, source TEXT);
CREATE TABLE texts (key TEXT PRIMARY KEY, text TEXT);
CREATE INDEX objects_key ON objects (section, id);
CREATE INDEX objects_type ON objects (type);
CREATE INDEX commands_key ON commands (section, num);
CREATE INDEX commands_op ON commands (op);
CREATE VIEW arrow_targets AS
  SELECT c.section, c.num, c.op, c.a1 AS object_id, o.type,
         o.world_x, o.world_y, o.units
  FROM commands c LEFT JOIN objects o ON o.section = c.section AND o.id = c.a1
  WHERE c.op IN ({arrow_ops});
CREATE VIEW script AS
  SELECT c.section, c.line_no, c.num, c.op, c.a1, c.a2, c.a3, c.a4, c.a5,
         o.type AS obj_type, o.world_x, o.world_y,
         CASE WHEN c.op LIKE '%BRIEF%' THEN t.text END AS text
  FROM commands c
  -- a1 = 0 is usually "no object" (briefs, ARROW_OFF), not object 0, and
  -- some ops take a command number (or a time) in a1, not an object id
  LEFT JOIN objects o ON o.section = c.section AND o.id = c.a1 AND c.a1 <> 0
    AND c.op NOT IN ({non_object_ops})
  LEFT JOIN texts t ON c.op LIKE '%BRIEF%' AND t.key = CAST(c.a5 AS TEXT)
  ORDER BY c.section, c.line_no;
CREATE VIEW ram_check_errors AS
  SELECT r.section, r.object_id, r.what, o.type, o.x, o.y, o.z,
         o.world_x, o.world_y, r.ram_x, r.ram_y,
         o.world_x - r.ram_x AS dx, o.world_y - r.ram_y AS dy, r.source
  FROM ram_checks r LEFT JOIN objects o
    ON o.section = r.section AND o.id = r.object_id;
""".format(arrow_ops=', '.join(f"'{op}'" for op in ARROW_OPS),
           non_object_ops=', '.join(f"'{op}'" for op in NON_OBJECT_OPS))


def read_fxt(data):
    """{key: text} from a GTA 1 .fxt file (e.g. ENGLISH.FXT).

    Every byte is stored plus one; the first eight also have
    ``(0x63 << i) & 0xFF`` added. Entries are ``[key]text`` separated by
    NULs."""
    plain = bytes((c - 1 - ((0x63 << i) & 0xFF if i < 8 else 0)) & 0xFF
                  for i, c in enumerate(data)).decode('latin-1')
    return {k: v.strip('\x00')
            for k, v in re.findall(r'\[([^\]]+)\]([^\[]*)', plain)}


def build(lines, db_path, texts=None):
    if os.path.exists(db_path):
        os.remove(db_path)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    counts = {}
    for kind, rec in parse(lines):
        counts[kind] = counts.get(kind, 0) + 1
        if kind == 'settings':
            con.execute('UPDATE missions SET settings=? WHERE section=?',
                        (rec['settings'], rec['section']))
            continue
        table = {'mission': 'missions', 'object': 'objects',
                 'command': 'commands', 'unparsed': 'unparsed'}[kind]
        cols = ', '.join(rec)
        marks = ', '.join('?' * len(rec))
        con.execute(f'INSERT INTO {table} ({cols}) VALUES ({marks})',
                    tuple(rec.values()))
    con.executemany('INSERT INTO ram_checks VALUES (?, ?, ?, ?, ?, ?)',
                    RAM_CHECKS)
    if texts:
        con.executemany('INSERT INTO texts VALUES (?, ?)', texts.items())
        counts['text'] = len(texts)
    con.commit()
    return con, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('ini', help='path to the PC game MISSION.INI')
    ap.add_argument('-o', '--out', default='config/mission.db')
    ap.add_argument('--fxt', help='message file, e.g. GTADATA/ENGLISH.FXT; '
                    'fills the texts table and the script view\'s briefs')
    args = ap.parse_args()
    with open(args.ini, encoding='latin-1') as f:
        lines = f.readlines()
    texts = None
    if args.fxt:
        with open(args.fxt, 'rb') as f:
            texts = read_fxt(f.read())
    con, counts = build(lines, args.out, texts)
    print(f'{args.out}: ' + ', '.join(f'{v} {k}' for k, v in counts.items()))
    print('\nRAM checks (script position vs measured, world units):')
    for row in con.execute(
            'SELECT what, type, x, y, z, world_x, world_y, ram_x, ram_y, '
            'dx, dy FROM ram_check_errors'):
        what, typ, x, y, z, wx, wy, rx, ry, dx, dy = row
        if wx is None:
            print(f'  MISSING  {what}')
            continue
        ok = abs(dx) <= BLOCK and abs(dy) <= BLOCK
        print(f"  {'ok  ' if ok else 'FAIL'} {what:40s} {typ} ({x},{y},{z})"
              f' -> ({wx:.0f}, {wy:.0f}) vs RAM ({rx}, {ry})'
              f'  d=({dx:+.0f}, {dy:+.0f})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
