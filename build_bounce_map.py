from __future__ import annotations

import argparse
import json
import re
import struct
from collections import defaultdict
from pathlib import Path

import ndspy.narc
import ndspy.rom

SEASONS = ("spring", "summer", "autumn", "winter")
PNG_RE = re.compile(
    r"^zone_(?P<zone>\d+)"
    r"(?:_(?P<state>frozen|pwt|postgame))?"
    r"(?:_(?P<season>spring|summer|autumn|winter))?"
    r"(?:_room_(?P<room>\d+))?\.png$"
)


def load_zone_warps(rom_path: Path) -> dict[int, list[dict]]:
    # Extracts {zone_id: [{warp_id, dst_zone, dst_warp, tx, tz}, ...]} from the ROM
    rom = ndspy.rom.NintendoDSRom.fromFile(str(rom_path))
    zone_hdr_narc = ndspy.narc.NARC(rom.getFileByName("a/0/1/2"))
    event_narc = ndspy.narc.NARC(rom.getFileByName("a/1/2/6"))

    raw_hdrs = zone_hdr_narc.files[0]
    num_zones = len(raw_hdrs) // 48
    out: dict[int, list[dict]] = {}

    for zid in range(num_zones):
        ent_id = struct.unpack_from("<H", raw_hdrs, zid * 48 + 22)[0]
        if ent_id >= len(event_narc.files):
            continue
        ev = event_narc.files[ent_id]
        if len(ev) < 8:
            continue
        num_furn, num_npcs, num_warps, _num_trig = struct.unpack_from("<4B", ev, 4)
        w_off = 8 + num_furn * 20 + num_npcs * 36
        warps: list[dict] = []
        for i in range(num_warps):
            if w_off + 20 > len(ev):
                break
            dst_z, dst_w, _cdir, _trans, is_rail, wx, _wy, wz = struct.unpack_from("<HHBBHHHH", ev, w_off)
            if is_rail == 0:
                warps.append({
                    "warp_id": i,
                    "dst_zone": dst_z,
                    "dst_warp": dst_w,
                    "tx": wx // 16,
                    "tz": wz // 16,
                })
            w_off += 20
        out[zid] = warps
    return out


def assign_warps_to_rooms(
    warps: list[dict],
    room_checks: dict[int, list[dict]],
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    # Assigns each warp to its nearest room using check tile anchors and computes tile bounds
    room_anchors: dict[int, list[tuple[int, int]]] = {}
    for r_idx, checks in room_checks.items():
        pts = [(int(c["tile_x"]), int(c["tile_z"])) for c in checks if "tile_x" in c and "tile_z" in c]
        if pts:
            room_anchors[r_idx] = pts

    room_warps: dict[int, list[int]] = {r: [] for r in room_checks}
    room_pts: dict[int, list[tuple[int, int]]] = {r: list(room_anchors.get(r, [])) for r in room_checks}

    if room_anchors:
        for w in warps:
            wx, wz = w["tx"], w["tz"]
            best_r = min(
                room_anchors.keys(),
                key=lambda r: min((wx - ax) ** 2 + (wz - az) ** 2 for ax, az in room_anchors[r]),
            )
            room_warps[best_r].append(w["warp_id"])
            room_pts[best_r].append((wx, wz))

    room_bounds: dict[int, list[int]] = {}
    for r, pts in room_pts.items():
        if pts:
            xs = [p[0] for p in pts]
            zs = [p[1] for p in pts]
            room_bounds[r] = [min(xs) - 4, min(zs) - 4, max(xs) + 4, max(zs) + 4]
        else:
            room_bounds[r] = []

    return {r: sorted(wids) for r, wids in room_warps.items()}, room_bounds


def build_bounce_map(out_dir: Path, rom_path: Path | None = None) -> dict:
    maps_dir = out_dir / "images" / "maps"
    checks_dir = out_dir / "poptracker_checks"
    warps_by_zone = load_zone_warps(rom_path) if rom_path else {}

    # Group exported map PNGs by (zone_id, state)
    by_zone_state: dict[tuple[int, str], dict] = defaultdict(
        lambda: {"base": None, "seasons": {}, "rooms": defaultdict(dict)}
    )

    for png in sorted(maps_dir.glob("zone_*.png")):
        m = PNG_RE.match(png.name)
        if not m:
            continue
        zid = int(m.group("zone"))
        state = m.group("state") or ""
        season = m.group("season") or ""
        room_str = m.group("room")
        entry = by_zone_state[(zid, state)]
        stem = png.stem
        if room_str is not None:
            entry["rooms"][season or "all"][int(room_str)] = stem
        elif season:
            entry["seasons"][season] = stem
        else:
            entry["base"] = stem

    zones_out: dict[str, dict] = {}
    for (zid, state), info in sorted(by_zone_state.items()):
        z_key = str(zid)
        z_entry = zones_out.setdefault(z_key, {"default": None, "states": {}})

        # Fallback: summer/autumn -> spring -> base
        season_map: dict[str, str] = {}
        for s in SEASONS:
            if s in info["seasons"]:
                season_map[s] = info["seasons"][s]
            elif s in ("summer", "autumn") and "spring" in info["seasons"]:
                season_map[s] = info["seasons"]["spring"]
            elif info["base"]:
                season_map[s] = info["base"]

        default_key = info["base"] or info["seasons"].get("spring") or next(iter(info["seasons"].values()), None)
        state_entry: dict = {"default": default_key}
        if len(set(season_map.values())) > 1:
            state_entry["seasons"] = season_map

        # Multi-room routing (by warp_id and tile_bounds)
        if info["rooms"]:
            rooms_out: dict[str, dict] = {}
            z_warps = warps_by_zone.get(zid, [])
            for r_season, r_dict in sorted(info["rooms"].items()):
                room_checks: dict[int, list[dict]] = {}
                for r_idx, r_stem in sorted(r_dict.items()):
                    chk_path = checks_dir / f"{r_stem}.json"
                    if chk_path.exists():
                        room_checks[r_idx] = json.loads(chk_path.read_text(encoding="utf-8"))
                    else:
                        room_checks[r_idx] = []
                r_warps, r_bounds = assign_warps_to_rooms(z_warps, room_checks)
                warp_to_map: dict[str, str] = {}
                room_list: list[dict] = []
                for r_idx, r_stem in sorted(r_dict.items()):
                    for wid in r_warps.get(r_idx, []):
                        warp_to_map[str(wid)] = r_stem
                    room_list.append({
                        "room_index": r_idx,
                        "map_key": r_stem,
                        "map_image": f"images/maps/{r_stem}.png",
                        "warp_ids": r_warps.get(r_idx, []),
                        "tile_bounds": r_bounds.get(r_idx, []),
                    })
                rooms_out[r_season] = {
                    "warp_to_map": warp_to_map,
                    "rooms": room_list,
                }
            # Alias summer/autumn -> spring when only spring+winter exist (e.g. Twist Mountain 201/202)
            if "spring" in rooms_out:
                for s in ("summer", "autumn"):
                    if s not in rooms_out:
                        rooms_out[s] = rooms_out["spring"]
            state_entry["rooms"] = rooms_out

        if state:
            z_entry["states"][state] = state_entry
            if z_entry["default"] is None and state == "pwt":
                z_entry["default"] = default_key
        else:
            z_entry["default"] = default_key
            if "seasons" in state_entry:
                z_entry["seasons"] = state_entry["seasons"]
            if "rooms" in state_entry:
                z_entry["rooms"] = state_entry["rooms"]

    # Drop empty states dicts
    for z_entry in zones_out.values():
        if not z_entry["states"]:
            del z_entry["states"]

    return {
        "schema_version": 1,
        "bounce_fields": ["map_id", "season", "warp", "x", "z", "state"],
        "zones": zones_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PopTracker bounce_map.json for exported B2W2 maps.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Extractor output directory (e.g. output_b2)")
    parser.add_argument("--rom", type=Path, default=None, help="Optional B2/W2 .nds ROM for exact warp_id routing")
    args = parser.parse_args()

    result = build_bounce_map(args.out_dir, args.rom)
    dest = args.out_dir / "poptracker_checks" / "bounce_map.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    multi_room = [z for z, d in result["zones"].items() if "rooms" in d]
    seasonal = [z for z, d in result["zones"].items() if "seasons" in d]
    print(f"Wrote {dest}: {len(result['zones'])} zones ({len(seasonal)} seasonal, {len(multi_room)} multi-room: {multi_room})")


if __name__ == "__main__":
    main()
