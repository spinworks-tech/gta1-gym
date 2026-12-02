# RAM map, illustrated

This page lists every game-state value the environment can read. For each one it gives the address and the evidence that the address is correct. Each screenshot is a real frame shown at 2×. The caption bar underneath shows the RAM values read **in that same frame**, so you can check the address against what is on screen.

All addresses are PS1 virtual addresses. To get the offset into `env.ram`, subtract `0x80000000` or mask with `& 0x1FFFFF`. Positions marked 16.16 are fixed point: `world = raw * 1.52587890625e-05`. The machine-readable copy is [`config/ram_map.json`](../config/ram_map.json). Text buffers are in [`gta1env/text.py`](../gta1env/text.py).

How each address was found: compare RAM across conditions, then **write** each candidate and see whether the game obeys. [`ram-writes.md`](ram-writes.md) explains why a value you can read back is not necessarily one the game uses.

## Summary

| what | address | type | values | status |
|---|---|---|---|---|
| `score` | `0x8002C2F0` | u32 | HUD dollars | authoritative |
| `lives` | `0x8002C446` | u16 | 4 at start, −1 per death; arrests don't change it | authoritative |
| `wanted` | `0x8002C358` | u8 | 0–4 | authoritative |
| `ctrl_mode` | `0x8002C3F0` | u8 | **0 in a vehicle, 2 on foot** | read-only use |
| `player_x/y` | `0x8002C96C/70` | i32 16.16 | on-foot position; **frozen while in a vehicle** | writable (teleports) |
| `ctrl_x/y` | `0x8002C304/08` | i32 | position of whatever is controlled, car included | derived |
| `heading` | `0x8002C97E` | u16 | 1024 per turn: 0 south, 256 east, 512 north, 768 west; follows the car when driving | authoritative on foot (writes turn the player) |
| `target_x/y` | `0x800442E0/E4` | i32 16.16 | where the yellow arrow points | rewritten every frame |
| `mission_stage` | `0x8001A000` | u8 | phase byte, not monotonic | read |
| `no_job` | `0x8001A068` | u8 | 1 before the first job; stays 0 after a job is delivered or fails | read |
| `mission_timer_hud` | `0x80044A80` | u16 | seconds on the job countdown, 0 = none | **display copy** |
| `ammo_pistol` | `0x8002C451` | u8 | rounds; cleared on death *and* arrest | authoritative |
| status banner | `0x8004431C` | C string(s) | `"WASTED!"`, `"MISSION"`+`"FAILED!"` | text |
| brief | `0x800444DC` | C string | message box; arrests write `"Criminal Record …"` | text |
| people | `0x8002C6C8` + 0xA8·k, k < 50 | records | x/y 16.16 at +4/+8; slot 4 is the player; officers have id ≥ `0xE0` at +0x18 | read |
| cars | `0x8001BBA4` + 0x23C·k, k < 33 | records | x/y 16.16 at +0/+4; sprite `0x49` at +0xCC = police (slots 22–32) | x/y writable |

`info["status_banner"]` reports the status banner, joined as `"MISSION FAILED!"`.

## Start of game

![start](images/ram/start_no_job.png)

The player starts on foot with no job. The yellow arrow points at the row of South Park phones. `target_x/y` holds the middle of that row, (7935, 8736), not any one phone. `mission_stage` is 4 and `no_job` is 1.

## The phones

| the phone row | answering a phone |
|---|---|
| ![phone row](images/ram/phone_row.png) | ![answer](images/ram/phone_answer.png) |

The four job phones are booths at y ≈ 8722, x ≈ 7855 / 7919 / 7983 / 8047. Each has a red marker above it while it is live. Standing on one accepts its job: the brief shows the job text, `mission_stage` changes 4 → 3, `no_job` changes 1 → 0, and the markers disappear.

**Near the row, the target cycles through the phones.** From far away, `target_x/y` holds the row midpoint (7935, 8736). Within about 200 units of the row (cycling at 200, none at 225, measured straight south of the row) it steps through the four booths, moving every ~10 steps, at x = 7840, 7904, 7968, 8032 (each phone's x − 15). A reward on the change in distance to the target will see these jumps of up to 192 units, which the agent didn't cause, so the reward must not pay them.

![pager](images/ram/pager.png)

The message at (6100, 9575) is a **pager advert**, not a phone. *"YOU WANT YOUR JOB AT PIZZA SHED BACK?"* appears in the centre channel (`0x800448C8`), and no job starts: `mission_stage` stays 4.

## Teleporting the player

| before | after writing `player_x += 400` |
|---|---|
| ![before](images/ram/teleport_before.png) | ![after](images/ram/teleport_after.png) |

Writing `player_x/y` really moves the player: the scene changes and `ctrl_x/y` follows. It is for diagnostics and making start states only. See [`ram-writes.md`](ram-writes.md).

## District banner

![district](images/ram/district_banner.png)

`0x800443CC` holds the district name for a few seconds after you enter a district ("Southwest Park", "Bulldog", …). It shows the vehicle name when you get into a car, and the coordinates when cheat bit `0x8` is set.

## Cheat flags

`cheat_flags` at `0x80026D84` is read **at level load**. Each frame below comes from a boot where one bit was forced on every frame of the boot script. Writing the flags mid-level freezes the game on the opening brief.

| `0x1`: 99 lives | `0x2`: weapons, ammo, armor | `0x4`: score 9,999,990 |
|---|---|---|
| ![0x1](images/ram/cheat_0001.png) | ![0x2](images/ram/cheat_0002.png) | ![0x4](images/ram/cheat_0004.png) |

| `0x8`: coords in the banner | `0x20`: 5× bonus |
|---|---|
| ![0x8](images/ram/cheat_0008.png) | ![0x20](images/ram/cheat_0020.png) |

The coordinates are world ÷ 64, the map's block grid: (106, 119) is world (6792, 7648). The other bits, not shown: `0x10` maximum wanted, `0x40`–`0x400` unlock levels one at a time, `0x800` unlocks all levels, `0x2000` no police. Public cheat guides label these bits wrongly. The list here was checked bit by bit.

## Wanted level

![wanted 4](images/ram/wanted_4.png)

Writing `wanted = 4` lights all four police heads on the HUD. `0x80019FE4` is a display copy that follows it. Writing the value on its own brings no police. When it is held at 4 while the player carjacks, police arrest the player (see *Busted*). A death or an arrest resets it to 0.

## In a vehicle or on foot

| in a vehicle | on foot |
|---|---|
| ![in car](images/ram/in_vehicle.png) | ![on foot](images/ram/on_foot.png) |

`ctrl_mode` at `0x8002C3F0` reads **0 in a vehicle and 2 on foot**. No other value was ever seen. Evidence:

- Toggling in and out of Jimmy's car four times, the byte tracked every change. Other bytes that changed belonged to that car's own record (`0x8001C1xx`), so they don't generalise to other vehicles.
- It was checked against an independent test over ~40k steps of random play from two seeds, which included carjacking other cars. On foot, `ctrl` equals `player` (within 4 units). In a car, `player` freezes while `ctrl` moves away from it (more than 40 units apart). The byte agreed with this on 99.6% of steps where the test gave an answer. The ~120 disagreements are the frames while the player is climbing in or out.
- `0x8002C8F8` looked like a candidate in the toggle test but also takes the value 3 during play, so it is an action state, not this flag.

This matters for rewards. **`player_x/y` stop updating in a vehicle**, so any movement term must read `ctrl_x/y`. `ctrl_mode` also lets the reward ignore the position jump when the player gets in or out, which is the jump run 2 exploited.

## Heading

`heading` at `0x8002C97E`, 14 bytes after `player_y`, is the way the player faces: 1024 units per turn, 0 = south (+y), 256 = east (+x), 512 = north, 768 = west. As a world angle, `atan2(dy, dx) = 90° − 360°·v/1024`.

- **Found** by turning a random amount, walking forward, and matching the direction moved (from `ctrl_x/y`) against every 2-byte value in RAM under several periods. Over 80 headings it fit with 0.9998 (1.0 is exact); nothing else came close (0.36).
- **Verified by writing it**: writing 0, 128, 256, 512 or 768 and walking forward moves the player at exactly 90°, 45°, 0°, −90° and 180°.
- **In a vehicle** it follows the car. It equals job 1's car record (`0x8001C2DC`) on 186 of 200 steps and lags a few frames in hard turns. After getting out it carries on correctly.
- `0x8002C992` and `0x80041A7A` hold the same value but are display copies: writes to them are overwritten at once.

## Wasted (death)

| banner | respawn |
|---|---|
| ![wasted](images/ram/wasted.png) | ![respawn](images/ram/wasted_respawn.png) |

- `lives` drops by 1 while the banner is up. The env already uses this to detect death.
- The status banner at `0x8004431C` reads `"WASTED!"`.
- Wanted resets to 0 and all ammo is cleared.
- The player respawns at a hospital. Two were seen: **(8608, 12640)** in South Ardler and **(11488, 10016)**.

In random play, most deaths are trains on the elevated railway, plus drowning and getting hit by traffic.

## Busted (arrest)

| banner | police station |
|---|---|
| ![busted](images/ram/busted.png) | ![station](images/ram/busted_station.png) |

An arrest is **not a death**: `lives` does not change. These were observed:

- The "BUSTED!" banner is drawn without going through the status-banner string, which stays empty. No RAM byte was found that is set only during an arrest.
- Wanted resets to 0 and all ammo is cleared.
- The player is moved to a police station. Three were seen: **(5984, 14880)**, **(1628, 2464)**, **(8996, 672)**.
- The brief shows `"Criminal Record <crime>-<count>."`. Seen so far: `Carjacking`, `Hit 'n' Run`.

**To detect an arrest:** the controlled position jumps more than ~1000 units while `lives` stays the same, and the brief starts with `"Criminal Record"`. The env's `respawn_distance` fallback (a jump ≥ 1500) already treats arrests as deaths. The police stations were at least 4,600 units from where the arrests happened.

Arrests were found with wanted held at 4 and a random on-foot policy that mostly walks and shoots. 4 of 6 seeds were arrested, every time while carjacking.

## Job 1, start to finish

| accepted | in Jimmy's car |
|---|---|
| ![accepted](images/ram/job1_accepted.png) | ![in car](images/ram/job1_in_car.png) |

| delivered | follow-up countdown |
|---|---|
| ![delivered](images/ram/job1_delivered.png) | ![timer](images/ram/job1_timer.png) |

| approaching the garage | driven into Dulli's garage |
|---|---|
| ![door](images/ram/garage_door.png) | ![garage](images/ram/garage_delivered.png) |

When the car reaches about (7560–7600, 6738), just east of the garage, the brief shows an info hint (the "i" icon, not the phone): *"Wait for the garage door to open before attempting to drive into the building."* The car (its record is at `0x8001C258/5C`, 16.16) has to drive in front-first, heading west. Then the score jumps by 20000. That jump is the only completion signal known: `0x8002C44D`, once listed here as `jobs_done`, flips between 1 and 255 with the controller input from the first step of any state, so its 0 → 1 at delivery was input, not completion.

| mission failed | back to the phones |
|---|---|
| ![failed](images/ram/job1_failed.png) | ![after](images/ram/job1_after_fail.png) |

| event | `mission_stage` | `target_x/y` | score |
|---|---|---|---|
| no job | 4 | (7935, 8736) phones | 0 |
| accept at phone (7855, 8722) | 3 | (10720, 6240) Jimmy's car | 0 |
| enter Jimmy's car | 2 | (7328, 6688) Dulli's garage | +5000 |
| drive into the garage | 3 | → (7008, 7776) subway phone | **+20000** |
| follow-up countdown reaches 0 | 2 | (7935, 8736) phones | — |

- In the delivered frame, the HUD is still counting up (15000) while RAM already holds 25000. The arrow target updates a few frames later.
- **A completed job shows no banner.** The score jump is the only success signal.
- A failure shows `"MISSION"` / `"FAILED!"` in the status banner.

### The countdown

The follow-up ("talk to Jimmy at the South West Park subway") starts an on-screen timer about 240 steps after delivery. It starts at 18 and goes down by 1 roughly every 19 steps. The job fails at step 600.

- `mission_timer_hud` at `0x80044A80` is the **HUD copy**. Setting it to 60 makes the HUD count on until step 1515, but the job still failed at step 600. It is good as an observation ("seconds left") and does nothing as a control.
- The value the game actually checks lives in mission-script state at `0x800354E4` (int32). The low half moves forward like a script program counter (`0x5A…0xB6`). The high half, `0x800354E6`, is a working register the script waits on. Setting it to 60 moved the failure from step 600 to step 2321. That register holds other things at other points in the script, so use it only for diagnostics. Don't treat it as a general timer.

## People, cars and police

![officer and police car](images/ram/police_arrest.png)

Step 25 after the scripted driver rear-ended the patrol car (wanted 1). The officer has got out of the police car behind and is walking to the driver's door. Its record's target id is the player's id. About 20 steps later it pulls the driver out, and the arrest follows ~15 steps after that.

**People** are 0xA8-byte records in an array from `0x8002C6C8`, 50 slots. The player is slot 4, so `player_x` (`0x8002C96C`) is slot 4's x field. Slots 0–3 hold car occupants and officers, and slots 5 and up hold walkers. Offsets within a record:

| offset | type | what |
|---|---|---|
| `+0x00` | ptr | record of the ped this one follows (walking groups), else 0 |
| `+0x04 / +0x08` | i32 16.16 | x / y |
| `+0x0C` | u32 | z: `0x00FE0000` on the ground, `0x00FEFFFF` sitting in a car, `0x00FF0000` getting in or out, larger while thrown by a hit |
| `+0x14` | u16 | sprite frame: `0x28x–0x2Bx` walking civilians, `0x2D9` in a car, `0x340–0x36F` officers (some running civilians use these too) |
| `+0x16` | u16 | heading, 1024 per turn (the player's is `heading` at `0x8002C97E`) |
| `+0x18` | u16 | id: player `0xCF`; **officers `0xE0` and up** (`0xE6`, `0xE8` seen); car occupants `0xC0–0xDF`; walkers below `0xC0` |
| `+0x1A` | u8 | palette: 0 for officers and most car occupants, nonzero for walkers |
| `+0x1E` | u16 | id of the object this ped is after: a chasing officer holds the player's `0xCF`, a group follower its leader's; `0xFFFF` none |

How it was found: the officer above was not in the array starting at `player_x`. A correlation search over all of RAM against its on-screen track found it at `0x8002C6CC`, four records *before* `player_x`. Over 24 logged drives (28,800 steps), ids `0xE0` and up only ever belonged to on-foot officers with palette 0, and at most 21 slots were in use at once. Slot 50 onwards is other data.

**Cars**: the 33 records from `0x8001BBA4` (stride 0x23C, see `CLAUDE.md`) carry their model. `+0xD4` points to a model record at `0x8015xxxx`: u16 width at +0, length at +2, sprite number at +6. `+0xCC` is a copy of that sprite number. **`0x49` is the police car.** Every officer seen got out of one. Slots 22–32 held the 11 police cars in every state looked at (100% of 950,400 slot-samples). Most are parked at the map edge or by police stations. One, usually slot 30, patrols the job 1 route. Bikes (width 15–16) and trucks (length ~120) are in the same table.

**Neither array has a known liveness byte.** A slot keeps its last values after its object despawns, and slots are reused often (17,500 position jumps over the 24 drives). Two candidate lists were tested and rejected. Heap objects at `0x801Bxxxx` point at live ped records and at car `+0xB8`, but they look like a render list (unreferenced peds still move). A table at `0x8002EA6C + 4·slot` points at walker records' `+0x34`, but 489 of 2,553 moving walker-steps were missing from it. Readers filter by distance instead: `learning/options/options.py` `read_peds`, `read_cars`, `is_police`.

**How wanted levels start on the scripted route.** In all 9 of 9 logged cases, the +10 that starts a wanted level came from rear-ending the patrol car. It was 50–80 units ahead centre to centre, within ±50 laterally, and going the same way at 0–16 units per step against the player's 12–25. No pedestrian was involved.

The camera's centre is a 16.16 pair at `0x800351A8/AC` (z at `+8`). It trails the car by ~70 units at speed and is not the centre of the screen. No screen projection was fitted.

## Still unknown

- A job-completion counter. `0x8002C44D` was ruled out (it follows the controller input).
- A byte that is set only during an arrest.
- Whether a natural (unforced) wanted level gets you arrested in situations other than carjacking. (Rear-ending the patrol car does: the officer pulls the driver out of a stalled car.)
- A liveness byte for car and ped slots.

## Reproducing the screenshots

The frames come from the savestates in `config/mission_states/` (gitignored, made from your own disc). The arrest and death frames come from a boot with cheat bit `0x10` (max wanted) set during the boot script, played with fixed seeds. All captions are read from RAM when the frame is taken, not typed by hand.
