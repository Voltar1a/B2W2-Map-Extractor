import math
import os
import struct
import threading
from pathlib import Path
from PIL import Image

# B2W2 zone IDs -> a/0/7/8 rail file IDs (from arm9 rail table)
ZONE_RAIL_FILE: dict[int, int] = {
    0: 0,    # Black City
    28: 1,   # Castelia City
    30: 2,   # Castelia City 2
    36: 3,   # Castelia City 8
    66: 4,   # Gear Station
    114: 5,  # Icirrus City 2
    121: 6,  # Opelucid City Gym
    137: 7,  # Pokemon League 2
    140: 8, 141: 9, 142: 10, 143: 11, 144: 12,  # Pokemon League 5..9
    209: 13, # Dragonspiral Tower 5
    211: 14, # Dragonspiral Tower 7
    214: 15, # Victory Road 2
    241: 16, 242: 16, 243: 16, 244: 16,  # Abyssal Ruins 1..4
    249: 17, # Skyarrow Bridge
    255: 18, # Village Bridge
    338: 20, # Celestial Tower 2
    339: 21, # Celestial Tower 3
    340: 22, # Celestial Tower 4
    341: 23, # Celestial Tower 5
    424: 24, # White Forest
    464: 19, # Marine Tube
}


def load_rail_data(rail_narc, zone_id: int | None):
    # Load RailPoint, RailLine, and RailCurve records from a/0/7/8[rail_file_id]
    if rail_narc is None or zone_id not in ZONE_RAIL_FILE:
        return None
    fid = ZONE_RAIL_FILE[zone_id]
    if fid >= len(rail_narc.files):
        return None
    raw = rail_narc.files[fid]
    if not raw:
        return None
    if raw[0] == 0x10:
        import ndspy.lz10
        raw = ndspy.lz10.decompress(raw)
    if len(raw) < 24:
        return None
    _magic, _unk, pts_off, lines_off, cams_off, curves_off = struct.unpack_from("<6I", raw, 0)
    n_pts = (lines_off - pts_off) // 112
    n_lines = (cams_off - lines_off) // 72
    n_curves = max(0, (len(raw) - curves_off) // 36)
    points = []
    for i in range(n_pts):
        x, y, z = struct.unpack_from("<3i", raw, pts_off + i * 112 + 48)
        points.append((x / 4096.0, y / 4096.0, z / 4096.0))
    lines = []
    for i in range(n_lines):
        pa, pb, _dir, cid, _cam, length = struct.unpack_from("<6I", raw, lines_off + i * 72)
        lines.append((pa, pb, cid, length))
    curves = []
    for i in range(n_curves):
        hid, _pad, cx, cy, cz = struct.unpack_from("<HH3i", raw, curves_off + i * 36)
        curves.append((hid, cx / 4096.0, cy / 4096.0, cz / 4096.0))
    return points, lines, curves


def resolve_rail_world_pos(
    rail_data,
    line_id: int,
    pos_front: int,
    pos_side: int,
) -> tuple[float, float, float] | None:
    # Convert rail (line_idx, front_pos, side_pos) to DS world (wx, wy, wz)
    points, lines, curves = rail_data
    if not (0 <= line_id < len(lines)):
        return None
    pa, pb, cid, length = lines[line_id]
    if not (0 <= pa < len(points) and 0 <= pb < len(points)):
        return None
    x0, y0, z0 = points[pa]
    x1, y1, z1 = points[pb]
    t = (pos_front / float(length)) if length > 0 else 0.0
    by = y0 + t * (y1 - y0)

    if 0 <= cid < len(curves) and curves[cid][0] in (1, 2):
        # Circular arc slerp around (cx, cz)
        _, cx, _cy, cz = curves[cid]
        ax, az = x0 - cx, z0 - cz
        bx_v, bz_v = x1 - cx, z1 - cz
        ra = math.hypot(ax, az)
        rb = math.hypot(bx_v, bz_v)
        ang0 = math.atan2(az, ax)
        ang1 = math.atan2(bz_v, bx_v)
        dang = ang1 - ang0
        while dang > math.pi:
            dang -= 2.0 * math.pi
        while dang < -math.pi:
            dang += 2.0 * math.pi
        ang = ang0 + t * dang
        r = ra + t * (rb - ra)
        ix, iz = r * math.cos(ang), r * math.sin(ang)
        bx, bz = cx + ix, cz + iz
        sx, sz = math.cos(ang), math.sin(ang)
        dx, dz = bx_v - ax, bz_v - az
        cross_y = sz * dx - sx * dz
        sign = -1.0 if cross_y < 0 else 1.0
        wx = bx + sign * pos_side * 16.0 * sx
        wz = bz + sign * pos_side * 16.0 * sz
        return wx, by, wz

    dx, dz = x1 - x0, z1 - z0
    bx, bz = x0 + t * dx, z0 + t * dz
    sx, sz = -dz, dx
    slen = math.hypot(sx, sz)
    if slen > 1e-6:
        sx /= slen
        sz /= slen
    wx = bx + pos_side * 16.0 * sx
    wz = bz + pos_side * 16.0 * sz
    return wx, by, wz

# Season indices: 0 = Spring, 1 = Summer, 2 = Autumn, 3 = Winter
SEASON_INDICES = {"spring": 0, "summer": 1, "autumn": 2, "winter": 3}

# Known engine flags tied to seasons (visible when active in that season)
SEASON_FLAGS: dict[int, set[int]] = {
    678: {1},  # Undella Town (Summer only)
    682: {3},  # Icirrus City (Winter only)
    690: {3},  # Twist Mountain / Dragonspiral (Winter only)
    910: {2},  # Route 20 Rangers (Autumn only)
}

# B2W2 common script IDs called via RTCallGlobal (0x001C) to give items/TMs/key items
GIFT_COMMON_SCRIPTS = {2800, 2801, 2802, 2805, 2806, 2807, 2814, 2007, 2008, 2009, 2010, 7000, 7001, 7002, 7003}

# B2W2 global script IDs (>= 10000) attached to NPCs/BG entities
GLOBAL_TRAINER_SCRIPTS = set(range(10885, 10892))
GLOBAL_GIFT_SCRIPTS = {10638}
GLOBAL_GROTTO_SCRIPTS = set(range(10795, 10815))

# Role priority for deduplicating stacked actors on the same tile
ROLE_PRIORITY = {
    "item": 6,
    "badge": 5,
    "gift_npc": 4,
    "trainer": 3,
    "seasonal_npc": 2,
    "ambient_npc": 1,
}


def unpack_sprite_frames(blob: bytes):
    # Unpack 2bpp/4bpp/8bpp DS sprite sheet from an a/0/4/8 BTX0 resource
    if len(blob) < 0x58:
        return None
    tex0 = 0x14
    texel_start = tex0 + struct.unpack_from("<I", blob, tex0 + 20)[0]
    palette_start = tex0 + struct.unpack_from("<I", blob, tex0 + 56)[0]
    dictionary = tex0 + 0x3C
    if dictionary + 2 > len(blob):
        return None
    count = blob[dictionary + 1]
    if count == 0:
        return None
    records = dictionary + 8 + 4 * (count + 1) + 4
    if records + 8 * count > len(blob):
        return None

    frames = []
    frame_w = 32
    frame_h = 32
    tex_fmt = 3

    for index in range(count):
        params, extra = struct.unpack_from("<II", blob, records + 8 * index)
        frame_w = 8 << ((params >> 20) & 7)
        frame_h = 8 << ((params >> 23) & 7)
        tex_fmt = (params >> 26) & 7
        start = texel_start + ((params & 0xFFFF) << 3)
        npix = frame_w * frame_h

        if tex_fmt == 3:
            data = blob[start : start + npix // 2]
            if len(data) < npix // 2:
                return None
            frames.append(bytes(val for byte in data for val in (byte & 15, byte >> 4)))
        elif tex_fmt == 4:
            data = blob[start : start + npix]
            if len(data) < npix:
                return None
            frames.append(data)
        elif tex_fmt == 2:
            data = blob[start : start + npix // 4]
            if len(data) < npix // 4:
                return None
            frames.append(bytes((byte >> shift) & 3 for byte in data for shift in (0, 2, 4, 6)))
        else:
            return None

    pal_count = 256 if tex_fmt == 4 else (4 if tex_fmt == 2 else 16)
    pal_bytes = blob[palette_start : palette_start + 2 * pal_count]
    colors = [
        tuple(((val >> shift) & 31) * 255 // 31 for shift in (0, 5, 10))
        for (val,) in struct.iter_unpack("<H", pal_bytes)
    ]
    if not colors:
        return None

    pixels = bytes(
        frames[idx][y * frame_w + x]
        for y in range(frame_h)
        for idx in range(count)
        for x in range(frame_w)
    )
    return frame_w * count, frame_h, frame_w, frame_h, count, pixels, colors


def get_obj_index(model_id: int) -> int | None:
    # GetIndexOfObjID()
    if 0 < model_id < 0x179:
        return model_id
    if 0x1000 <= model_id < 0x126C:
        return model_id - 0x1000 + 0x179
    if 0x2000 <= model_id < 0x200B:
        return model_id - 0x2000 + 0x3E5
    return None


def get_actor_res_id(model_id: int, table_narc) -> int | None:
    idx = get_obj_index(model_id)
    if idx is None:
        return None
    tdata = table_narc.files[0]
    offset = 4 + idx * 28
    if offset + 28 > len(tdata):
        return None
    fields = struct.unpack_from("<HBBBBBBBBBBBbbbHHHHHH", tdata, offset)
    return fields[15]


_SPRITE_LOCK = threading.Lock()


def extract_standing_sprite(
    model_id: int,
    direction: int,
    table_narc,
    graphics_narc,
    output_dir: Path,
) -> Path | None:
    # Extract standing/idle sprite for a 2D actor model (None for 3D BMD0 or var IDs)
    res_id = get_actor_res_id(model_id, table_narc)
    if res_id is None or res_id >= len(graphics_narc.files):
        return None
    if graphics_narc.files[res_id][:4] == b"BMD0":
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"model_{model_id}_dir_{direction}.png"
    if out_file.exists():
        return out_file

    with _SPRITE_LOCK:
        if out_file.exists():
            return out_file

        unpacked = unpack_sprite_frames(graphics_narc.files[res_id])
        if unpacked is None:
            return None
        sheet_w, sheet_h, frame_w, frame_h, frame_count, pxs, cols = unpacked

        n_cols = len(cols)
        rgba = [
            (0, 0, 0, 0) if (p == 0 or p >= n_cols) else (cols[p][0], cols[p][1], cols[p][2], 255)
            for p in pxs
        ]
        sheet = Image.new("RGBA", (sheet_w, sheet_h))
        sheet.putdata(rgba)

        if frame_count <= 1:
            tmp_file = out_file.with_name(f".{out_file.stem}.{threading.get_ident()}.tmp.png")
            sheet.save(tmp_file)
            os.replace(tmp_file, out_file)
            return out_file

        # Standing frames by sheet layout (0=N, 1=S, 2=W, 3=E); >=12 frames use (0,3,6,9)
        if frame_count >= 12:
            frames_map = {0: 0, 1: 3, 2: 6, 3: 9}
            flip_east = False
        elif frame_count == 8:
            frames_map = {0: 0, 1: 2, 2: 4, 3: 6}
            flip_east = False
        elif frame_count == 7:
            frames_map = {0: 0, 1: 2, 2: 4, 3: 4}
            flip_east = True
        elif frame_count == 6:
            frames_map = {0: 2, 1: 0, 2: 4, 3: 4}
            flip_east = True
        elif frame_count == 4:
            frames_map = {0: 0, 1: 1, 2: 2, 3: 3}
            flip_east = False
        else:
            frames_map = {0: 0, 1: min(1, frame_count - 1), 2: min(2, frame_count - 1), 3: min(2, frame_count - 1)}
            flip_east = direction == 3 and frame_count < 4

        frame_idx = min(frames_map.get(direction, 0), frame_count - 1)
        frame = sheet.crop((frame_idx * frame_w, 0, (frame_idx + 1) * frame_w, frame_h))
        if direction == 3 and flip_east:
            frame = frame.transpose(Image.FLIP_LEFT_RIGHT)

        tmp_file = out_file.with_name(f".{out_file.stem}.{threading.get_ident()}.tmp.png")
        frame.save(tmp_file)
        os.replace(tmp_file, out_file)
        return out_file


def analyze_zone_scripts(scr_bytes: bytes) -> dict[int, dict]:
    # Classifies every 1-indexed entry script in a/0/5/6[script_id] (gifts, badges, trainers, flags)
    if not scr_bytes or len(scr_bytes) < 8:
        return {}

    starts: list[tuple[int, int]] = []
    pos = 0
    while pos + 4 <= len(scr_bytes):
        if pos + 2 <= len(scr_bytes) and struct.unpack_from("<H", scr_bytes, pos)[0] == 0xFD13:
            break
        rel = struct.unpack_from("<i", scr_bytes, pos)[0]
        target = pos + 4 + rel
        if 0 < target < len(scr_bytes):
            starts.append((len(starts) + 1, target))
        else:
            break
        pos += 4

    if not starts:
        return {}

    sorted_targets = sorted(set(t for _, t in starts))
    target_to_end = {
        t: (sorted_targets[idx + 1] if idx + 1 < len(sorted_targets) else len(scr_bytes))
        for idx, t in enumerate(sorted_targets)
    }

    def next_header_after(offset: int) -> int:
        for t in sorted_targets:
            if t > offset:
                return t
        return len(scr_bytes)

    result: dict[int, dict] = {}
    for scr_id, start in starts:
        visited: set[int] = set()
        stack: list[tuple[int, int]] = [(start, target_to_end[start])]
        is_gift = False
        is_badge = False
        is_static_pokemon = False
        is_key_item_blocker = False
        has_battle_op = False
        has_trainer_flag_check = False
        trainer_ids: set[int] = set()
        pending_var_tids: dict[int, int] = {}
        script_flags: set[int] = set()

        while stack:
            s0, s1 = stack.pop()
            if s0 in visited or s0 < 0 or s0 >= len(scr_bytes):
                continue
            visited.add(s0)
            chunk = scr_bytes[s0:s1]
            clen = len(chunk)
            for off in range(0, clen - 3):
                op = struct.unpack_from("<H", chunk, off)[0]
                if op == 0x001C:
                    arg = struct.unpack_from("<H", chunk, off + 2)[0]
                    if arg in GIFT_COMMON_SCRIPTS:
                        is_gift = True
                elif op == 0x00B5:
                    is_gift = True
                elif op == 0x00B8 and off + 7 < clen:
                    # ItemCheckAmount(item_id, qty, dst_var): Key Items are 428..638 in B2W2
                    chk_item = struct.unpack_from("<H", chunk, off + 2)[0]
                    if 428 <= chk_item <= 638:
                        is_key_item_blocker = True
                elif op == 0x00D5 and off + 5 < clen:
                    # CheckBadge(dst_var, badge_id): Badge-gated roadblock (e.g. Chargestone Cave Bianca/Worker)
                    b_var, b_id = struct.unpack_from("<HH", chunk, off + 2)
                    if 0x4000 <= b_var <= 0x80FF and b_id < 8:
                        is_key_item_blocker = True
                elif op in (0x0174, 0x0297) and off + 5 < clen:
                    # CallWildBattle / CallWildBattleEx (static overworld Pokemon)
                    sp_arg = struct.unpack_from("<H", chunk, off + 2)[0]
                    if 1 <= sp_arg <= 649:
                        is_static_pokemon = True
                elif op == 0x00D6:
                    is_badge = True
                elif op == 0x0085 and off + 7 < clen:
                    tid = struct.unpack_from("<H", chunk, off + 2)[0]
                    if 1 <= tid <= 900:
                        trainer_ids.add(tid)
                        has_battle_op = True
                    elif 0x8000 <= tid <= 0x803F:
                        has_battle_op = True
                elif op in (0x0086, 0x0094) and off + 7 < clen:
                    t1, t2 = struct.unpack_from("<HH", chunk, off + 2)
                    # Reject unaligned false positives like 0x0094 (1, 100) in Opelucid sc=31
                    if op == 0x0094 and (t1 <= 1 or t2 == 100):
                        continue
                    if 1 <= t1 <= 900:
                        trainer_ids.add(t1)
                        has_battle_op = True
                    elif 0x8000 <= t1 <= 0x803F:
                        has_battle_op = True
                    if 1 <= t2 <= 900:
                        trainer_ids.add(t2)
                        has_battle_op = True
                    elif 0x8000 <= t2 <= 0x803F:
                        has_battle_op = True
                elif op == 0x0097 and off + 5 < clen:
                    # StoreActiveTrainerId(tid_or_var, dst_var) e.g. Opelucid Gym Veterans
                    t_arg = struct.unpack_from("<H", chunk, off + 2)[0]
                    if t_arg in pending_var_tids:
                        has_trainer_flag_check = True
                        trainer_ids.add(pending_var_tids[t_arg])
                elif op == 0x0412:
                    has_battle_op = True
                elif op in (0x0023, 0x0025, 0x0010):
                    arg = struct.unpack_from("<H", chunk, off + 2)[0]
                    if 100 <= arg <= 4095:
                        script_flags.add(arg)
                elif op in (0x0028, 0x002A) and off + 5 < clen:
                    var, val = struct.unpack_from("<HH", chunk, off + 2)
                    if 0x8000 <= var <= 0x803F and 1 <= val <= 900:
                        pending_var_tids[var] = val
                    if 0x8000 <= var <= 0x8020 and 100 <= val <= 4095:
                        script_flags.add(val)
                elif op in (0x0004, 0x001E) and off + 5 < clen:
                    rel = struct.unpack_from("<i", chunk, off + 2)[0]
                    tgt = s0 + off + 6 + rel
                    if tgt != s0 and 0 < tgt < len(scr_bytes) and tgt not in visited:
                        stack.append((tgt, min(next_header_after(tgt), tgt + 512)))
                elif op in (0x001F, 0x0020) and off + 6 < clen:
                    rel = struct.unpack_from("<i", chunk, off + 3)[0]
                    tgt = s0 + off + 7 + rel
                    if tgt != s0 and 0 < tgt < len(scr_bytes) and tgt not in visited:
                        stack.append((tgt, min(next_header_after(tgt), tgt + 512)))

        result[scr_id] = {
            "is_gift": is_gift,
            "is_badge": is_badge,
            "is_trainer": has_battle_op or bool(trainer_ids),
            "is_static_pokemon": is_static_pokemon,
            "is_key_item_blocker": is_key_item_blocker,
            "trainer_ids": sorted(trainer_ids),
            "script_flags": sorted(script_flags),
        }
    return result


def find_gift_script_ids(scr_bytes: bytes) -> set[int]:
    info = analyze_zone_scripts(scr_bytes)
    return {sid for sid, d in info.items() if d["is_gift"]}


def parse_zone_events(
    event_file_bytes: bytes,
    table_narc,
    graphics_narc,
    sprites_dir: Path,
    zone_id: int | None = None,
    season: str = "spring",
    script_bytes: bytes = b"",
    rail_narc=None,
    include_flags: set[int] | None = None,
    exclude_flags: set[int] | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    # Parse event entities from a/1/2/6 into (entities, hidden_items, warps)

    # Filter: keep items, trainers, gifts, seasonals, and permanent NPCs; strip cutscene puppets/clones
    if not event_file_bytes or len(event_file_bytes) < 8:
        return [], [], []

    s_idx = SEASON_INDICES.get(season.lower(), 0)
    num_furniture, num_npcs, num_warps, num_triggers = struct.unpack_from("<4B", event_file_bytes, 4)

    script_info = analyze_zone_scripts(script_bytes)
    gift_scripts = {sid for sid, d in script_info.items() if d["is_gift"]} | GLOBAL_GIFT_SCRIPTS
    badge_scripts = {sid for sid, d in script_info.items() if d["is_badge"]}
    trainer_scripts = {sid for sid, d in script_info.items() if d["is_trainer"]} | GLOBAL_TRAINER_SCRIPTS
    static_poke_scripts = {sid for sid, d in script_info.items() if d.get("is_static_pokemon")}
    key_item_blocker_scripts = {sid for sid, d in script_info.items() if d.get("is_key_item_blocker")}
    # Detect flags unlocked by CheckMemoryLink (0x02B2 -> JumpIf 0x001F 0xFF -> FlagReset 0x0024)
    memory_link_flags: set[int] = set()
    if script_bytes and len(script_bytes) >= 24:
        sb_len = len(script_bytes)
        for p in range(0, sb_len - 24):
            if struct.unpack_from("<H", script_bytes, p)[0] == 0x02B2:
                for j in range(p + 6, min(sb_len - 7, p + 24)):
                    if struct.unpack_from("<H", script_bytes, j)[0] == 0x001F:
                        cond = script_bytes[j + 2]
                        rel = struct.unpack_from("<i", script_bytes, j + 3)[0]
                        tgt = j + 7 + rel
                        if cond == 0xFF and 0 < rel <= 120 and tgt <= sb_len:
                            for q in range(j + 7, tgt - 3):
                                if struct.unpack_from("<H", script_bytes, q)[0] == 0x0024:
                                    fl = struct.unpack_from("<H", script_bytes, q + 2)[0]
                                    if 500 <= fl <= 3000:
                                        memory_link_flags.add(fl)
                        break
    rail_data = load_rail_data(rail_narc, zone_id)

    # Parse furniture records (20 bytes each) for hidden items, BG gifts, and Hidden Grottos
    hidden_items: list[dict] = []
    f_off = 8
    for i in range(num_furniture):
        if f_off + 20 > len(event_file_bytes):
            break
        scr_id, cond, direction, is_rail = struct.unpack_from("<4H", event_file_bytes, f_off)
        if is_rail == 0:
            gx, gz, gy = struct.unpack_from("<iii", event_file_bytes, f_off + 8)
            fx, fz = float(gx), float(gz)
            elev = (gy / 65536.0) * 16.0 if abs(gy) >= 65536 else float(gy)
        elif rail_data is not None:
            line_id, pos_front, pos_side = struct.unpack_from("<HHh", event_file_bytes, f_off + 8)
            rpos = resolve_rail_world_pos(rail_data, line_id, pos_front, pos_side)
            if rpos is None:
                f_off += 20
                continue
            fx = rpos[0] / 16.0 - 0.5
            fz = rpos[2] / 16.0 - 0.5
            elev = rpos[1]
        else:
            f_off += 20
            continue

        sdata = script_info.get(scr_id, {})
        if cond == 2 and 8000 <= scr_id < 9000:  # BG_ENTITY_CONDITION_HIDDEN_ITEM
            hidden_items.append({
                "index": i,
                "role": "hidden_item",
                "script_id": scr_id,
                "flag": 2820 + (scr_id - 8000),
                "tx": fx,
                "tz": fz,
                "elevation": elev,
                "trainer_ids": [],
                "script_flags": [2820 + (scr_id - 8000)],
            })
        elif scr_id in gift_scripts or scr_id in badge_scripts or scr_id in trainer_scripts:
            bg_role = "badge" if scr_id in badge_scripts else ("bg_gift" if scr_id in gift_scripts else "bg_trainer")
            hidden_items.append({
                "index": i,
                "role": bg_role,
                "script_id": scr_id,
                "flag": (sdata.get("script_flags") or [0])[0],
                "tx": fx,
                "tz": fz,
                "elevation": elev,
                "trainer_ids": sdata.get("trainer_ids", []),
                "script_flags": sdata.get("script_flags", []),
            })
        f_off += 20

    # Parse floor triggers (22 bytes each, after warps) for cutscene gift/trainer/badge triggers
    gift_trigger_centers: list[tuple[float, float]] = []
    blocker_trigger_flags: set[int] = {
        fl for sid in key_item_blocker_scripts for fl in script_info.get(sid, {}).get("script_flags", [])
    }
    attached_scripts: set[int] = set()
    tr_off = 8 + num_furniture * 20 + num_npcs * 36 + num_warps * 20
    for i in range(num_triggers):
        if tr_off + 22 > len(event_file_bytes):
            break
        tr_scr, _wv, _wid, _ttype, tr_rail, trx, trz, trw, trh, try_, _unk14 = struct.unpack_from(
            "<HHHHHHHHHhH", event_file_bytes, tr_off
        )
        tr_off += 22
        attached_scripts.add(tr_scr)
        if tr_scr in key_item_blocker_scripts:
            blocker_trigger_flags.update(script_info.get(tr_scr, {}).get("script_flags", []))
        if not (tr_scr in gift_scripts or tr_scr in trainer_scripts or tr_scr in badge_scripts):
            continue
        if tr_rail == 0:
            cx = trx + max(0, trw - 1) * 0.5
            cz = trz + max(0, trh - 1) * 0.5
            elev = float(try_)
        elif rail_data is not None:
            # Rail trigger: trx=line_id, trz=pos_front, trw=pos_side (signed)
            rpos = resolve_rail_world_pos(rail_data, trx, trz, struct.unpack("<h", struct.pack("<H", trw))[0])
            if rpos is None:
                continue
            cx = rpos[0] / 16.0 - 0.5
            cz = rpos[2] / 16.0 - 0.5
            elev = rpos[1]
        else:
            continue
        gift_trigger_centers.append((cx, cz))
        sdata = script_info.get(tr_scr, {})
        if tr_scr in badge_scripts:
            tr_role = "trigger_badge"
        elif tr_scr in gift_scripts:
            tr_role = "trigger_gift"
        else:
            tr_role = "trigger_trainer"
        tids = sdata.get("trainer_ids", [])
        sflags = sdata.get("script_flags", [])
        hidden_items.append({
            "index": 1000 + i,
            "role": tr_role,
            "script_id": tr_scr,
            "flag": (1520 + tids[0]) if (tr_role == "trigger_trainer" and tids) else (sflags[0] if sflags else 0),
            "tx": cx,
            "tz": cz,
            "elevation": elev,
            "trainer_ids": tids,
            "script_flags": sflags,
        })

    # Parse NPC records (36 bytes each)
    npc_offset = 8 + num_furniture * 20
    candidates: list[dict] = []
    cutscene_puppets: dict[int, dict] = {}

    for i in range(num_npcs):
        if npc_offset + 36 > len(event_file_bytes):
            break
        entry = event_file_bytes[npc_offset : npc_offset + 36]
        npc_offset += 36
        uid, model, move, ev_type, flag, scr_id, direction, p0, p1, p2, area_w, area_h, is_rail, tx, tz, ty = (
            struct.unpack("<HHHHHHHHHHHHihhi", entry)
        )

        # Resolve rail-positioned NPCs via rail table
        if is_rail != 0:
            if rail_data is None:
                continue
            line_id, pos_front, pos_side = struct.unpack_from("<HHh", entry, 28)
            rpos = resolve_rail_world_pos(rail_data, line_id, pos_front, pos_side)
            if rpos is None:
                continue
            rwx, rwy, rwz = rpos
            # Convert DS world units (16 units/tile) to fractional grid tile coords + elevation
            tx = rwx / 16.0 - 0.5
            tz = rwz / 16.0 - 0.5
            has_explicit_y = True
            zw = rwy
        else:
            # Skip hidden / off-map / placeholder actors
            if model == 0 or (tx == 0 and tz == 0):
                continue
            has_explicit_y = (ty != 0)
            zw = (ty / 65536.0) * 16.0

        if model == 0:
            continue

        attached_scripts.add(scr_id)
        is_item = (model == 110) or (7000 <= scr_id < 8000)
        is_badge = (scr_id in badge_scripts) and not is_item
        is_gift = (scr_id in gift_scripts) and not is_item
        is_std_trainer = (3000 <= scr_id < 6000) and not is_item
        is_trainer = (is_std_trainer or (scr_id in trainer_scripts)) and not is_item

        # Collect ROM-derived trainer IDs and script flags for this entity
        sdata = script_info.get(scr_id, {})
        trainer_ids: list[int] = list(sdata.get("trainer_ids", []))
        if 3000 <= scr_id < 4000:
            tid = scr_id - 3000
            if tid not in trainer_ids:
                trainer_ids.insert(0, tid)
        elif 5000 <= scr_id < 6000:
            tid = scr_id - 5000
            if tid not in trainer_ids:
                trainer_ids.insert(0, tid)
        script_flags: list[int] = list(sdata.get("script_flags", []))

        # State-variant flag filtering (e.g. Opelucid Unfrozen vs Frozen, Plasma Frigate PWT vs Postgame)
        if exclude_flags and flag in exclude_flags:
            continue

        # Skip Memory-Link-only NPCs (controlled by CheckMemoryLink 0x02B2 -> FlagReset in zone scripts)
        if flag in memory_link_flags:
            continue

        # Skip non-interactive cutscene puppets but remember them for cutscene script simulation
        if scr_id in (0, 2000) and not is_item:
            cutscene_puppets[uid] = {"oid": uid, "model": model, "x": float(tx), "z": float(tz), "direction": direction, "flag": flag}
            continue

        # Check seasonal flags before trainer/gift so off-season trainers stay hidden
        if flag in SEASON_FLAGS:
            if s_idx not in SEASON_FLAGS[flag]:
                continue

        # Classify role and filter out cutscene puppets
        if is_item:
            role = "item"
        elif is_badge:
            role = "badge"
        elif is_gift:
            role = "gift_npc"
        elif is_trainer:
            role = "trainer"
        elif flag in SEASON_FLAGS:
            role = "seasonal_npc"
        elif flag == 0 or (include_flags and flag in include_flags) or (flag in blocker_trigger_flags):
            role = "ambient_npc"
        elif scr_id in static_poke_scripts or scr_id in key_item_blocker_scripts:
            # Static overworld Pokemon (CallWildBattle 0x0174/0x0297) or Key-Item roadblock (ItemCheckAmount 0x00B8)
            role = "ambient_npc"
        else:
            # Flagged non-item/gift/trainer/seasonal/static-poke/key-item NPC -> story/cutscene puppet
            cutscene_puppets[uid] = {"oid": uid, "model": model, "x": float(tx), "z": float(tz), "direction": direction, "flag": flag}
            continue

        # Detect 3D BMD0 actors (never drop item/badge/gift/trainer checks)
        res_id = get_actor_res_id(model, table_narc)
        is_3d_bmd = (
            not (is_item or is_badge or is_gift or is_trainer)
            and res_id is not None
            and res_id < len(graphics_narc.files)
            and graphics_narc.files[res_id][:4] == b"BMD0"
        )
        if is_3d_bmd:
            # Always keep Strength boulders (scr==10000) and flag==0 3D objects
            if flag == 0 or scr_id == 10000:
                candidates.append({
                    "index": i,
                    "uid": uid,
                    "model": model,
                    "move": move,
                    "direction": direction,
                    "script_id": scr_id,
                    "flag": flag,
                    "role": "ambient_npc",
                    "tx": tx,
                    "tz": tz,
                    "elevation": zw,
                    "has_explicit_y": has_explicit_y,
                    "sprite_path": "",
                    "is_3d_bmd": True,
                    "bmd_res_id": res_id,
                    "is_item": False,
                    "is_badge": False,
                    "is_trainer": False,
                    "is_gift": False,
                    "trainer_ids": [],
                    "script_flags": [],
                    "needs_review": False,
                })
            continue

        if sprites_dir is not None:
            sprite_path = extract_standing_sprite(model, direction, table_narc, graphics_narc, sprites_dir)
            if sprite_path is None and not (is_item or is_badge or is_gift or is_trainer):
                continue
            sprite_path_str = str(sprite_path.resolve()) if sprite_path is not None else ""
        else:
            sprite_path_str = ""

        # Flag wandering gift NPCs (move codes 0, 2, 14..17 are stationary)
        STATIONARY_MOVES = {0, 2, 14, 15, 16, 17}
        needs_review = is_gift and ((move not in STATIONARY_MOVES) or area_w > 0 or area_h > 0)

        candidates.append({
            "index": i,
            "uid": uid,
            "model": model,
            "move": move,
            "direction": direction,
            "script_id": scr_id,
            "flag": flag,
            "role": role,
            "tx": tx,
            "tz": tz,
            "elevation": zw,
            "has_explicit_y": has_explicit_y,
            "sprite_path": sprite_path_str,
            "is_item": is_item,
            "is_badge": is_badge,
            "is_trainer": is_trainer,
            "is_gift": is_gift,
            "trainer_ids": trainer_ids,
            "script_flags": script_flags,
            "needs_review": needs_review,
        })

    # Deduplicate cutscene clones of the same gift script (keep standing/unflagged)
    seen_gift_scr: dict[int, dict] = {}
    dedup_by_scr: list[dict] = []
    for ent in candidates:
        if ent["is_gift"]:
            sid = ent["script_id"]
            if sid in seen_gift_scr:
                prev = seen_gift_scr[sid]
                # Prefer flag==0 or move==0 over flagged/moving cutscene clone
                prev_score = (prev["flag"] == 0, prev["move"] == 0)
                cur_score = (ent["flag"] == 0, ent["move"] == 0)
                if cur_score > prev_score:
                    dedup_by_scr.remove(prev)
                    seen_gift_scr[sid] = ent
                    dedup_by_scr.append(ent)
                continue
            seen_gift_scr[sid] = ent
        dedup_by_scr.append(ent)

    # Deduplicate stacked actors on the same tile while preserving distinct check scripts
    by_tile_key: dict[tuple, dict] = {}
    for ent in dedup_by_scr:
        is_check = ent["role"] in ("item", "badge", "gift_npc", "trainer")
        key = (ent["tx"], ent["tz"], ent["script_id"]) if is_check else (ent["tx"], ent["tz"])
        if key not in by_tile_key or ROLE_PRIORITY[ent["role"]] > ROLE_PRIORITY[by_tile_key[key]["role"]]:
            by_tile_key[key] = ent
    entities = list(by_tile_key.values())

    # Parse warp records (20 bytes each) for playable-area bounds
    warps: list[dict] = []
    w_off = 8 + num_furniture * 20 + num_npcs * 36
    for i in range(num_warps):
        if w_off + 20 > len(event_file_bytes):
            break
        dst_z, dst_w, cdir, trans, is_rail_w, wx, wy, wz = struct.unpack_from("<HHBBHHHH", event_file_bytes, w_off)
        if is_rail_w == 0:
            warps.append({
                "warp_id": i,
                "dst_zone": dst_z,
                "dst_warp": dst_w,
                "tx": wx // 16,
                "tz": wz // 16,
            })
        w_off += 20

    # Emit unattached on-enter zone scripts (not bound to any NPC, BG, or trigger)
    if warps:
        anchor_tx, anchor_tz = float(warps[0]["tx"]), float(warps[0]["tz"])
    elif entities:
        anchor_tx = sum(float(e["tx"]) for e in entities) / len(entities)
        anchor_tz = sum(float(e["tz"]) for e in entities) / len(entities)
    else:
        anchor_tx, anchor_tz = 0.0, 0.0

    for sid, sdata in script_info.items():
        if sid in attached_scripts:
            continue
        if not (sdata["is_gift"] or sdata["is_badge"] or sdata["is_trainer"]):
            continue
        tids = sdata.get("trainer_ids", [])
        sflags = sdata.get("script_flags", [])
        if sdata["is_badge"]:
            zrole = "zone_badge"
            zflag = sflags[0] if sflags else 0
        elif sdata["is_gift"]:
            zrole = "zone_gift"
            zflag = sflags[0] if sflags else 0
        else:
            zrole = "zone_trainer"
            zflag = (1520 + tids[0]) if tids else (sflags[0] if sflags else 0)
        hidden_items.append({
            "index": 2000 + sid,
            "role": zrole,
            "script_id": sid,
            "flag": zflag,
            "tx": anchor_tx,
            "tz": anchor_tz,
            "elevation": 0.0,
            "trainer_ids": tids,
            "script_flags": sflags,
        })

    # Simulate dynamically spawned cutscene NPCs (ActorNew + movement) for gift/trainer triggers
    if script_bytes and len(script_bytes) >= 8:
        # Include static entities in puppet table so relocated staging NPCs move
        all_sim_actors = dict(cutscene_puppets)
        ent_by_uid = {e["uid"]: e for e in entities}
        for e in entities:
            all_sim_actors[e["uid"]] = {
                "oid": e["uid"],
                "model": e["model"],
                "x": float(e["tx"]),
                "z": float(e["tz"]),
                "direction": e["direction"],
                "flag": e.get("flag", 0),
            }
        cutscene_added: set[tuple[int, int, int]] = set()
        for hi in hidden_items:
            if hi.get("role") not in ("trigger_gift", "trigger_trainer"):
                continue
            if exclude_flags and (set(hi.get("script_flags", [])) & exclude_flags):
                continue
            spawned = extract_cutscene_actors(
                script_bytes, hi["script_id"], float(hi["tx"]), float(hi["tz"]), static_puppets=all_sim_actors
            )
            snapped = False
            for ca in spawned:
                gx, gz, mdl, cdir, coid = ca["x"], ca["z"], ca["model"], ca["direction"], ca["oid"]
                # Sanity filter: reject out-of-range bogus bytecode hits
                if gx < 0 or gz < 0 or gx > 1200 or gz > 1200:
                    continue
                if hi["role"].startswith("trigger_") and (abs(gx - hi["tx"]) > 64 or abs(gz - hi["tz"]) > 64):
                    continue
                # Relocate static staging NPC directly when moved >10 tiles instead of duplicating
                if coid in ent_by_uid:
                    existing = ent_by_uid[coid]
                    if abs(existing["tx"] - gx) > 10 or abs(existing["tz"] - gz) > 10:
                        existing["tx"] = gx
                        existing["tz"] = gz
                        existing["direction"] = cdir
                        if sprites_dir is not None:
                            sp = extract_standing_sprite(mdl, cdir, table_narc, graphics_narc, sprites_dir)
                            if sp is not None:
                                existing["sprite_path"] = str(sp.resolve())
                    if not snapped:
                        hi["tx"] = gx
                        hi["tz"] = gz
                        snapped = True
                    continue
                # Skip trigger_trainer cutscene spawn if a static trainer NPC already covers the exact same trainer_ids
                if hi.get("role") in ("trigger_trainer", "zone_trainer") and hi.get("trainer_ids"):
                    htids = set(hi["trainer_ids"])
                    if any(e.get("is_trainer") and htids.issubset(set(e.get("trainer_ids", []))) for e in entities):
                        continue
                # Skip if a static NPC with the same model is already within 2 tiles
                if any(
                    e.get("model") == mdl and abs(e["tx"] - gx) <= 2.0 and abs(e["tz"] - gz) <= 2.0
                    for e in entities
                ):
                    continue
                ckey = (mdl, int(round(gx)), int(round(gz)))
                if ckey in cutscene_added:
                    continue
                cutscene_added.add(ckey)
                if sprites_dir is not None:
                    sp = extract_standing_sprite(mdl, cdir, table_narc, graphics_narc, sprites_dir)
                    if sp is None:
                        continue
                    sp_str = str(sp.resolve())
                else:
                    sp_str = ""
                entities.append({
                    "index": 3000 + len(cutscene_added),
                    "uid": ca["oid"],
                    "model": mdl,
                    "move": 0,
                    "direction": cdir,
                    "script_id": hi["script_id"],
                    "flag": hi.get("flag", 0),
                    "role": "ambient_npc",
                    "tx": gx,
                    "tz": gz,
                    "elevation": hi.get("elevation", 0.0),
                    "has_explicit_y": False,
                    "sprite_path": sp_str,
                    "is_item": False,
                    "is_badge": False,
                    "is_trainer": False,
                    "is_gift": False,
                    "trainer_ids": [],
                    "script_flags": [],
                    "needs_review": False,
                })
                if not snapped:
                    hi["tx"] = gx
                    hi["tz"] = gz
                    snapped = True

    # Drop flagged staging NPCs whose battle triggers >12 tiles away via a floor trigger
    trig_trainers = [h for h in hidden_items if h.get("role") == "trigger_trainer" and h.get("trainer_ids")]
    if trig_trainers:
        filtered_entities = []
        for e in entities:
            if e.get("is_trainer") and e.get("flag", 0) != 0 and e.get("trainer_ids") and not (3000 <= e.get("script_id", 0) < 6000):
                etids = set(e["trainer_ids"])
                matching_trigs = [h for h in trig_trainers if set(h["trainer_ids"]) == etids]
                if matching_trigs and all(abs(e["tx"] - h["tx"]) > 12 or abs(e["tz"] - h["tz"]) > 12 for h in matching_trigs):
                    continue
            filtered_entities.append(e)
        entities = filtered_entities

    # Restore scripted double-battle partners standing adjacent to a kept trainer
    kept_trainers = [e for e in entities if e.get("is_trainer")]
    if kept_trainers and cutscene_puppets:
        kept_uids = {e["uid"] for e in entities}
        for puid, pup in cutscene_puppets.items():
            if puid in kept_uids:
                continue
            pmdl = pup["model"]
            ptx, ptz = pup["x"], pup["z"]
            pflag = pup.get("flag", 0)
            is_partner = any(
                abs(ptx - t["tx"]) + abs(ptz - t["tz"]) == 1
                and (pmdl == t["model"] or (pflag > 0 and pflag == t.get("flag", 0)))
                for t in kept_trainers
            )
            if not is_partner:
                continue
            if sprites_dir is not None:
                sp = extract_standing_sprite(pmdl, pup["direction"], table_narc, graphics_narc, sprites_dir)
                if sp is None:
                    continue
                sp_str = str(sp.resolve())
            else:
                sp_str = ""
            entities.append({
                "index": 4000 + puid,
                "uid": puid,
                "model": pmdl,
                "move": 0,
                "direction": pup["direction"],
                "script_id": 0,
                "flag": pflag,
                "role": "ambient_npc",
                "tx": ptx,
                "tz": ptz,
                "elevation": 0.0,
                "has_explicit_y": False,
                "sprite_path": sp_str,
                "is_item": False,
                "is_badge": False,
                "is_trainer": False,
                "is_gift": False,
                "trainer_ids": [],
                "script_flags": [],
                "needs_review": False,
            })

    return entities, hidden_items, warps


def _acmd_delta(cmd: int, cnt: int) -> tuple[int, int]:
    # Tile delta (dx, dz) for a B2W2 ActorCmdExec movement opcode
    if (
        (0x04 <= cmd <= 0x17)
        or (0x34 <= cmd <= 0x37)
        or (0x4C <= cmd <= 0x53)
        or (0x58 <= cmd <= 0x5B)
        or (0x60 <= cmd <= 0x63)
        or (0xA3 <= cmd <= 0xAA)
    ):
        dx, dz = ((0, -1), (0, 1), (-1, 0), (1, 0))[cmd & 3]
        return dx * cnt, dz * cnt
    if 0x38 <= cmd <= 0x3B:
        dx, dz = ((0, -1), (0, 1), (-1, 0), (1, 0))[cmd & 3]
        return dx * 2 * cnt, dz * 2 * cnt
    return 0, 0


def extract_cutscene_actors(
    scr_bytes: bytes,
    scr_id: int,
    px: float,
    pz: float,
    static_puppets: dict[int, dict] | None = None,
) -> list[dict]:
    # Simulates cutscene actor spawn/movement opcodes up to the first battle or gift
    if not scr_bytes or len(scr_bytes) < 8 or scr_id < 1:
        return []
    offs: list[int] = []
    p = 0
    while p + 4 <= len(scr_bytes):
        if p + 2 <= len(scr_bytes) and struct.unpack_from("<H", scr_bytes, p)[0] == 0xFD13:
            break
        rel = struct.unpack_from("<i", scr_bytes, p)[0]
        tgt = p + 4 + rel
        if 0 < tgt < len(scr_bytes):
            offs.append(tgt)
        else:
            break
        p += 4
    if scr_id - 1 >= len(offs):
        return []
    s0 = offs[scr_id - 1]
    higher = [o for o in offs if o > s0]
    s1 = min(higher) if higher else len(scr_bytes)

    var_exprs: dict[int, tuple[str, float]] = {}
    actors: dict[int, dict] = {k: dict(v) for k, v in (static_puppets or {}).items()}
    has_abs_pos: set[int] = set()
    partner_oids: set[int] = set()
    active_order: list[int] = []
    cur_px, cur_pz = px, pz

    def mark_active(oid: int) -> None:
        if oid in active_order:
            active_order.remove(oid)
        active_order.append(oid)

    def resolve_coord(val: int) -> float | None:
        if val < 0x4000:
            return float(val)
        if val in var_exprs:
            base, offset = var_exprs[val]
            if base == "px":
                return cur_px + offset
            if base == "pz":
                return cur_pz + offset
        return None

    for pos in range(s0, s1 - 4):
        op = struct.unpack_from("<H", scr_bytes, pos)[0]
        if op == 0x0068 and pos + 6 <= s1:
            vx, vz = struct.unpack_from("<HH", scr_bytes, pos + 2)
            if 0x8000 <= vx <= 0x803F and 0x8000 <= vz <= 0x803F:
                var_exprs[vx] = ("px", 0.0)
                var_exprs[vz] = ("pz", 0.0)
        elif op == 0x0026 and pos + 6 <= s1:
            v, k = struct.unpack_from("<HH", scr_bytes, pos + 2)
            if v in var_exprs and k < 64:
                var_exprs[v] = (var_exprs[v][0], var_exprs[v][1] + k)
        elif op == 0x0027 and pos + 6 <= s1:
            v, k = struct.unpack_from("<HH", scr_bytes, pos + 2)
            if v in var_exprs and k < 64:
                var_exprs[v] = (var_exprs[v][0], var_exprs[v][1] - k)
        elif op == 0x0069 and pos + 14 <= s1:
            ax, az, ad, oid, mdl, _mv = struct.unpack_from("<HHHHHH", scr_bytes, pos + 2)
            if 1 <= mdl <= 600 and ad <= 3 and (oid == 0xFB or oid < 0x100):
                rx = resolve_coord(ax)
                rz = resolve_coord(az)
                if rx is not None and rz is not None:
                    actors[oid] = {"oid": oid, "model": mdl, "x": rx, "z": rz, "direction": ad}
                    has_abs_pos.add(oid)
                    mark_active(oid)
        elif op == 0x006D and pos + 12 <= s1:
            oid, ax, _ay, az, ad = struct.unpack_from("<HHHHH", scr_bytes, pos + 2)
            rx = resolve_coord(ax)
            rz = resolve_coord(az)
            if rx is not None and rz is not None:
                if oid == 0xFF:
                    cur_px, cur_pz = rx, rz
                elif oid in actors:
                    actors[oid]["x"] = rx
                    actors[oid]["z"] = rz
                    if ad <= 3:
                        actors[oid]["direction"] = ad
                    has_abs_pos.add(oid)
                    mark_active(oid)
        elif op == 0x024F and pos + 10 <= s1:
            oid, tx, tz = struct.unpack_from("<HHH", scr_bytes, pos + 2)
            rx = resolve_coord(tx)
            rz = resolve_coord(tz)
            if rx is not None and rz is not None:
                if oid == 0xFF:
                    cur_px, cur_pz = rx, rz
                elif oid in actors:
                    dx = rx - actors[oid]["x"]
                    dz = rz - actors[oid]["z"]
                    if abs(dx) > abs(dz):
                        actors[oid]["direction"] = 2 if dx < 0 else 3
                    elif dz != 0:
                        actors[oid]["direction"] = 0 if dz < 0 else 1
                    actors[oid]["x"] = rx
                    actors[oid]["z"] = rz
                    has_abs_pos.add(oid)
                    mark_active(oid)
        elif op == 0x0064 and pos + 8 <= s1:
            oid, rel = struct.unpack_from("<Hi", scr_bytes, pos + 2)
            tgt = pos + 8 + rel
            if (oid == 0xFF or oid in actors) and 0 < rel < 2000 and tgt + 4 <= len(scr_bytes):
                dx_tot = dz_tot = 0
                last_face = None
                mp = tgt
                ok = True
                while mp + 4 <= len(scr_bytes):
                    c, cnt = struct.unpack_from("<HH", scr_bytes, mp)
                    if c > 0x100 or cnt > 50:
                        ok = False
                        break
                    mp += 4
                    if c == 0x00FE:
                        break
                    if (0x00 <= c <= 0x03) or (0x18 <= c <= 0x2B):
                        last_face = c & 3
                    dx, dz = _acmd_delta(c, cnt)
                    dx_tot += dx
                    dz_tot += dz
                    if mp - tgt > 120:
                        ok = False
                        break
                if ok:
                    if oid == 0xFF:
                        cur_px += dx_tot
                        cur_pz += dz_tot
                    else:
                        if oid not in has_abs_pos and (cur_px > 0 or cur_pz > 0):
                            if abs(actors[oid]["x"] - cur_px) > 12 or abs(actors[oid]["z"] - cur_pz) > 12:
                                partner_oids.add(oid)
                        actors[oid]["x"] += dx_tot
                        actors[oid]["z"] += dz_tot
                        if last_face is not None:
                            actors[oid]["direction"] = last_face
                        elif abs(dx_tot) > abs(dz_tot):
                            actors[oid]["direction"] = 2 if dx_tot < 0 else 3
                        elif dz_tot != 0:
                            actors[oid]["direction"] = 0 if dz_tot < 0 else 1
                        mark_active(oid)
        elif op in (0x0085, 0x0086, 0x0094, 0x001C, 0x00B5):
            if op == 0x001C:
                arg = struct.unpack_from("<H", scr_bytes, pos + 2)[0]
                if arg not in GIFT_COMMON_SCRIPTS:
                    continue
            if active_order:
                break

    # Return only the primary actor (the one most recently acting right before the gift/battle)
    if not active_order:
        return []
    prim_oid = active_order[-1]
    primary = actors[prim_oid]
    # Partner-follower puppets stand 1 tile adjacent to player's final position
    if prim_oid in partner_oids and prim_oid not in has_abs_pos:
        odx, odz = ((0, 1), (0, -1), (1, 0), (-1, 0))[primary["direction"] & 3]
        primary["x"] = cur_px + odx
        primary["z"] = cur_pz + odz
    if primary["direction"] == 0:
        primary["direction"] = 1
    return [primary]


def nudge_blocked_ground_npcs(
    entities: list[dict],
    walkable_rel_tiles: set[tuple[int, int]],
    water_rel_tiles: set[tuple[int, int]],
    origin_tx: int = 0,
    origin_tz: int = 0,
) -> None:
    # Nudge ground-level wandering NPCs spawned on unwalkable non-water tiles onto the nearest walkable neighbour
    if not walkable_rel_tiles:
        return
    # Prefer orthogonal neighbours before diagonals
    offsets = ((-1, 0), (1, 0), (0, 1), (0, -1), (-1, 1), (1, 1), (-1, -1), (1, -1))
    for ent in entities:
        if ent.get("is_item") or ent.get("is_3d_bmd") or ent.get("is_rail"):
            continue
        if abs(ent.get("elevation", 0.0)) >= 1e-3 or ent.get("has_explicit_y", False):
            continue
        if ent.get("move", 0) == 0:
            continue
        rtx = int(round(ent["tx"])) - origin_tx
        rtz = int(round(ent["tz"])) - origin_tz
        if (rtx, rtz) in walkable_rel_tiles or (rtx, rtz) in water_rel_tiles:
            continue
        for dx, dz in offsets:
            if (rtx + dx, rtz + dz) in walkable_rel_tiles:
                ent["tx"] = origin_tx + rtx + dx
                ent["tz"] = origin_tz + rtz + dz
                break
