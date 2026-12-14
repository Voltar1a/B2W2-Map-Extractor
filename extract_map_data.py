import struct
import subprocess
from pathlib import Path

MAP_REPLACE_KIND_CHUNK = 0
MAP_REPLACE_KIND_MATRIX = 1

MAP_REPLACE_COND_SEASON = 0
MAP_REPLACE_COND_VERSION = 1
MAP_REPLACE_COND_VERSION_SEASON = 2


def extract_bmd0_from_chunk(chunk_bytes: bytes) -> bytes:
    # Extracts the BMD0 .nsbmd model payload from an a/0/0/8 chunk container
    if len(chunk_bytes) < 12:
        return b""
    offset = struct.unpack_from("<I", chunk_bytes, 4)[0]
    if offset + 12 > len(chunk_bytes):
        return b""
    bmd0_len = struct.unpack_from("<I", chunk_bytes, offset + 8)[0]
    if chunk_bytes[offset : offset + 4] != b"BMD0":
        return b""
    return chunk_bytes[offset : offset + bmd0_len]


def parse_chunk_props(chunk_bytes: bytes) -> list[dict]:
    # Parses placed props (model id, world position x/y/z, yaw rotation) from a chunk
    if len(chunk_bytes) < 16:
        return []
    magic = chunk_bytes[:2]
    if magic in (b"WB", b"RD"):
        if len(chunk_bytes) < 20:
            return []
        props_off, end_off = struct.unpack_from("<II", chunk_bytes, 12)
    elif magic == b"GC":
        if len(chunk_bytes) < 24:
            return []
        props_off, end_off = struct.unpack_from("<II", chunk_bytes, 16)
    elif magic == b"NG":
        props_off, end_off = struct.unpack_from("<II", chunk_bytes, 8)
    else:
        return []

    if props_off >= end_off or props_off + 4 > len(chunk_bytes):
        return []

    count = struct.unpack_from("<I", chunk_bytes, props_off)[0]
    props = []
    for i in range(count):
        entry_off = props_off + 4 + i * 16
        if entry_off + 16 > len(chunk_bytes):
            break
        x, y, z, rot, high_id, low_id = struct.unpack_from("<iiiHBB", chunk_bytes, entry_off)
        prop_id = (high_id << 8) | low_id
        # Skip zeroed-out dummy/placeholder prop entries left in ocean/bridge chunks (...driftveil drawvbridge)
        if prop_id == 0 and x == 0 and rot == 0 and (z == 0 or abs(z) <= 32768):
            continue
        props.append({
            "prop_id": prop_id,
            "x": x / 4096.0,
            "y": y / 4096.0,
            "z": z / 4096.0,
            "rot": rot,
        })
    return props


def parse_chunk_walkable_tiles(chunk_bytes: bytes) -> list[tuple[int, int]]:
    # Returns all standable (lx, lz) tile coordinates inside a WB, GC, or RD chunk
    if len(chunk_bytes) < 16:
        return []
    magic = chunk_bytes[:2]
    if magic in (b"WB", b"GC"):
        # Read layer 0 only
        t_off = struct.unpack_from("<I", chunk_bytes, 8)[0]
        tile_stride = 8
        type_rel = 4
        flags_rel = 6
    elif magic == b"RD":
        t_off = struct.unpack_from("<I", chunk_bytes, 8)[0]
        tile_stride = 24
        type_rel = 20
        flags_rel = 22
    else:
        return []

    if t_off == 0 or t_off + 4 > len(chunk_bytes):
        return []
    w, h = struct.unpack_from("<HH", chunk_bytes, t_off)
    if w == 0 or h == 0 or w > 64 or h > 64:
        return []
    if t_off + 4 + w * h * tile_stride > len(chunk_bytes):
        return []

    tiles: list[tuple[int, int]] = []
    for lz in range(h):
        row_base = t_off + 4 + lz * w * tile_stride
        for lx in range(w):
            lo_type, hi_flags = struct.unpack_from("<HH", chunk_bytes, row_base + lx * tile_stride + type_rel)
            # Exclude collision-blocked tiles (bit 0); 0x1F with hi_flags&1==0 is walkable path
            if (hi_flags & 0x01) == 0:
                tiles.append((lx, lz))
    return tiles


def parse_chunk_water_tiles(chunk_bytes: bytes) -> list[tuple[int, int]]:
    # Returns all surfable water/waterfall (lx, lz) tiles inside a WB, GC, or RD chunk for BFS reachability from land walkable tiles
    if len(chunk_bytes) < 16:
        return []
    magic = chunk_bytes[:2]
    if magic in (b"WB", b"GC"):
        t_off = struct.unpack_from("<I", chunk_bytes, 8)[0]
        tile_stride = 8
        type_rel = 4
    elif magic == b"RD":
        t_off = struct.unpack_from("<I", chunk_bytes, 8)[0]
        tile_stride = 24
        type_rel = 20
    else:
        return []
    if t_off == 0 or t_off + 4 > len(chunk_bytes):
        return []
    w, h = struct.unpack_from("<HH", chunk_bytes, t_off)
    if w == 0 or h == 0 or w > 64 or h > 64:
        return []
    if t_off + 4 + w * h * tile_stride > len(chunk_bytes):
        return []
    tiles: list[tuple[int, int]] = []
    for lz in range(h):
        row_base = t_off + 4 + lz * w * tile_stride
        for lx in range(w):
            lo_type = struct.unpack_from("<H", chunk_bytes, row_base + lx * tile_stride + type_rel)[0]
            if lo_type in (0x40, 0x41):
                tiles.append((lx, lz))
    return tiles


def parse_chunk_walkable_bounds(chunk_bytes: bytes) -> tuple[int, int, int, int] | None:
    # Reads the terrain permission grid of a WB, GC, or RD chunk and returns
    # (min_lx, max_lx, min_lz, max_lz) covering all walkable/interactive tiles
    # inside this 32x32 chunk, or None if the chunk has no terrain grid
    tiles = parse_chunk_walkable_tiles(chunk_bytes)
    if not tiles:
        return None
    xs = [t[0] for t in tiles]
    zs = [t[1] for t in tiles]
    return (min(xs), max(xs), min(zs), max(zs))


def parse_map_replace_entries(a010_bytes: bytes) -> list[dict]:
    # Parses a/0/1/0 (ARCID_MAP_REPLACE) using the  MapReplaceEntry struct
    # u16 id (matrixId), u8 kind (0=chunk, 1=matrix), u8 condition, u16 values[6]
    if not a010_bytes:
        return []
    if a010_bytes[:4] == b"NARC":
        import ndspy.narc
        f0 = ndspy.narc.NARC(a010_bytes).files[0]
    else:
        f0 = a010_bytes

    entries = []
    count = len(f0) // 16
    for i in range(count):
        mid, kind, cond, *vals = struct.unpack_from("<HBB6H", f0, i * 16)
        entries.append({
            "matrix_id": mid,
            "kind": kind,
            "condition": cond,
            "values": vals,
        })
    return entries


def apply_map_replace_to_chunks(
    matrix_id: int,
    chunks: list[dict],
    matrices_narc,
    replace_entries: list[dict],
    zone_id: int,
    season_idx: int,
    is_white2: bool = False,
) -> tuple[int, list[dict]]:
    # Applies B2W2 MapReplace rules (SEASON, VERSION, VERSION_SEASON) for a given matrix_id, season_idx (0..3), and game version
    version = 1 if is_white2 else 0
    version_season = 0 if version == 0 else (season_idx + 1)

    eff_matrix = matrix_id
    out_chunks = [dict(c) for c in chunks]

    for entry in replace_entries:
        if entry["matrix_id"] != eff_matrix:
            continue
        cond = entry["condition"]
        if cond == MAP_REPLACE_COND_SEASON:
            idx = season_idx
        elif cond == MAP_REPLACE_COND_VERSION:
            idx = version
        elif cond == MAP_REPLACE_COND_VERSION_SEASON:
            idx = version_season
        else:
            # Story/event replacements default to index 0 (initial/clean state)
            continue

        vals = entry["values"]
        orig_val = vals[0]
        new_val = vals[idx] if idx < len(vals) else orig_val
        if new_val == orig_val or new_val == 0:
            continue

        if entry["kind"] == MAP_REPLACE_KIND_MATRIX:
            if new_val < len(matrices_narc.files):
                eff_matrix = new_val
                out_chunks = extract_matrix_zone_chunks(matrices_narc.files[new_val], zone_id)
        elif entry["kind"] == MAP_REPLACE_KIND_CHUNK:
            for c in out_chunks:
                if c["chunk_id"] == orig_val:
                    c["chunk_id"] = new_val

    return eff_matrix, out_chunks


def extract_matrix_zone_chunks(m_bytes: bytes, zone_id: int) -> list[dict]:
    # Extracts chunks belonging to zone_id from a MapMatrix file (a/0/0/9)
    if len(m_bytes) < 8:
        return []
    fmt, unk, mw, mh = struct.unpack_from("<HHHH", m_bytes, 0)
    cell_count = mw * mh
    if len(m_bytes) < 8 + 4 * cell_count:
        return []
    maps = struct.unpack_from(f"<{cell_count}I", m_bytes, 8)

    zones = None
    if fmt == 1 and len(m_bytes) >= 8 + 8 * cell_count:
        zones = struct.unpack_from(f"<{cell_count}I", m_bytes, 8 + 4 * cell_count)

    raw_cells = []
    for r in range(mh):
        for c in range(mw):
            idx = r * mw + c
            cid = maps[idx]
            if cid == 0xFFFFFFFF:
                continue
            if zones is not None and zones[idx] != zone_id:
                continue
            raw_cells.append({"col": c, "row": r, "chunk_id": cid})

    if not raw_cells:
        return []

    min_col = min(c["col"] for c in raw_cells)
    min_row = min(c["row"] for c in raw_cells)
    return [
        {
            "rel_col": cell["col"] - min_col,
            "rel_row": cell["row"] - min_row,
            "abs_col": cell["col"],
            "abs_row": cell["row"],
            "chunk_id": cell["chunk_id"],
        }
        for cell in raw_cells
    ]


def extract_matrix_halo_chunks(
    m_bytes: bytes,
    zone_chunks: list[dict],
    replace_entries: list[dict],
    matrix_id: int,
    season_idx: int,
    is_white2: bool = False,
) -> list[dict]:
    # For format==1 (multi-zone) matrices, returns the 1-chunk border halo around zone_chunks
    if not zone_chunks or len(m_bytes) < 8:
        return []
    fmt, _unk, mw, mh = struct.unpack_from("<HHHH", m_bytes, 0)
    if fmt != 1:
        return []
    cell_count = mw * mh
    if len(m_bytes) < 8 + 8 * cell_count:
        return []
    maps = struct.unpack_from(f"<{cell_count}I", m_bytes, 8)
    zones = struct.unpack_from(f"<{cell_count}I", m_bytes, 8 + 4 * cell_count)

    own_coords = {(c["abs_col"], c["abs_row"]) for c in zone_chunks if "abs_col" in c}
    if not own_coords:
        return []
    min_col = min(c["abs_col"] for c in zone_chunks)
    max_col = max(c["abs_col"] for c in zone_chunks)
    min_row = min(c["abs_row"] for c in zone_chunks)
    max_row = max(c["abs_row"] for c in zone_chunks)

    # Build chunk replacement lookup for this matrix/season/version
    version = 1 if is_white2 else 0
    version_season = 0 if version == 0 else (season_idx + 1)
    chunk_swaps: dict[int, int] = {}
    for entry in replace_entries:
        if entry["matrix_id"] != matrix_id or entry["kind"] != MAP_REPLACE_KIND_CHUNK:
            continue
        cond = entry["condition"]
        if cond == MAP_REPLACE_COND_SEASON:
            idx = season_idx
        elif cond == MAP_REPLACE_COND_VERSION:
            idx = version
        elif cond == MAP_REPLACE_COND_VERSION_SEASON:
            idx = version_season
        else:
            continue
        vals = entry["values"]
        if idx < len(vals) and vals[idx] not in (0, vals[0]):
            chunk_swaps[vals[0]] = vals[idx]

    halo_coords: set[tuple[int, int]] = set()
    for ac, ar in own_coords:
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                nc, nr = ac + dc, ar + dr
                if (nc, nr) not in own_coords and 0 <= nc < mw and 0 <= nr < mh:
                    halo_coords.add((nc, nr))

    halo = []
    for nc, nr in sorted(halo_coords):
        idx = nr * mw + nc
        cid = maps[idx]
        if cid == 0xFFFFFFFF:
            continue
        cid = chunk_swaps.get(cid, cid)
        nz = zones[idx]
        if nz != 0xFFFFFFFF and (min_col <= nc <= max_col and min_row <= nr <= max_row):
            continue
        halo.append({
            "rel_col": nc - min_col,
            "rel_row": nr - min_row,
            "abs_col": nc,
            "abs_row": nr,
            "chunk_id": cid,
            "neighbor_zone_id": nz if nz != 0xFFFFFFFF else None,
        })
    return halo


def unpack_prop_models(bundle_bytes: bytes) -> dict[int, bytes]:
    # Unpacks prop 3D models (BMD0) by prop_id from a/2/2/5 or a/2/2/6
    if len(bundle_bytes) < 8 or bundle_bytes[:2] != b"AB":
        return {}
    count_flags = struct.unpack_from("<H", bundle_bytes, 2)[0]
    count = count_flags >> 1
    offsets = [struct.unpack_from("<I", bundle_bytes, 4 + i * 4)[0] for i in range(count * 2 + 1)]

    models = {}
    for i in range(count):
        info_off = offsets[i]
        model_off = offsets[count + i]
        next_model_off = offsets[count + i + 1] if count + i + 1 < len(offsets) else len(bundle_bytes)
        res_id = struct.unpack_from("<H", bundle_bytes, info_off)[0]
        model_data = bundle_bytes[model_off:next_model_off]
        if model_data[:4] == b"BMD0":
            models[res_id] = model_data
    return models


def unpack_prop_bundle_info(bundle_bytes: bytes) -> dict[int, dict]:
    # Parses FieldPropResInfo door metadata from an a/2/2/5 or a/2/2/6 prop bundle
    if len(bundle_bytes) < 8 or bundle_bytes[:2] != b"AB":
        return {}
    count_flags = struct.unpack_from("<H", bundle_bytes, 2)[0]
    count = count_flags >> 1
    offsets = [struct.unpack_from("<I", bundle_bytes, 4 + i * 4)[0] for i in range(count * 2 + 1)]

    res_infos = {}
    for i in range(count):
        info_off = offsets[i]
        if info_off + 16 > len(bundle_bytes):
            continue
        res_id, p_type, door_res_id, door_x, door_y, door_z, unk0c, unk0e = struct.unpack_from(
            "<HHHhhhHH", bundle_bytes, info_off
        )
        if door_res_id != 0 and door_res_id != 0xFFFF:
            res_infos[res_id] = {
                "doorResId": door_res_id,
                "doorX": float(door_x),
                "doorY": float(door_y),
                "doorZ": float(door_z),
            }
    return res_infos


def convert_nsbmd_to_glb(apicula_exe: Path, nsbmd_path: Path, nsbtx_paths: list, out_dir: Path):
    # Converts NSBMD 3D model and textures to standard glTF (.glb) using apicula
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(apicula_exe.resolve()),
        "convert",
        str(nsbmd_path.resolve()),
    ]
    for tx in nsbtx_paths:
        if Path(tx).exists():
            cmd.append(str(Path(tx).resolve()))
    cmd.extend(["-o", str(out_dir.resolve()), "-f", "glb", "--overwrite"])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


_LIGHT_CHANGE_HOURS = (
    (5, 10, 17, 20, 0),  # Spring
    (4,  9, 19, 21, 0),  # Summer
    (6, 10, 17, 20, 0),  # Autumn
    (7, 11, 17, 19, 0),  # Winter
)


def _rgb555_to_floats(val: int) -> list[float]:
    return [
        round((val & 0x1F) / 31.0, 5),
        round(((val >> 5) & 0x1F) / 31.0, 5),
        round(((val >> 10) & 0x1F) / 31.0, 5),
    ]


def parse_bmd0_material_lighting(bmd0_bytes: bytes) -> dict[str, dict]:
    # Parses BMD0 (NSBMD) MDL0 -> MAT0 material records (NNSG3dResMatData) and returns per-material lighting metadata keyed by material name
    if not bmd0_bytes or len(bmd0_bytes) < 20 or bmd0_bytes[:4] != b"BMD0":
        return {}
    n_blocks = struct.unpack_from("<H", bmd0_bytes, 14)[0]
    mdl0_off = None
    for bi in range(n_blocks):
        if 16 + bi * 4 + 4 > len(bmd0_bytes):
            break
        boff = struct.unpack_from("<I", bmd0_bytes, 16 + bi * 4)[0]
        if boff + 16 <= len(bmd0_bytes) and bmd0_bytes[boff : boff + 4] == b"MDL0":
            mdl0_off = boff
            break
    if mdl0_off is None:
        return {}

    d_off = mdl0_off + 8
    if d_off + 8 > len(bmd0_bytes):
        return {}
    m_models = bmd0_bytes[d_off + 1]
    if m_models == 0:
        return {}
    ofs_entry = struct.unpack_from("<H", bmd0_bytes, d_off + 6)[0]
    if d_off + ofs_entry + 8 > len(bmd0_bytes):
        return {}
    mdl_rel = struct.unpack_from("<I", bmd0_bytes, d_off + ofs_entry + 4)[0]
    mdl_off = mdl0_off + mdl_rel
    if mdl_off + 16 > len(bmd0_bytes):
        return {}
    ofs_mat = struct.unpack_from("<I", bmd0_bytes, mdl_off + 8)[0]
    mat_blk = mdl_off + ofs_mat
    md_off = mat_blk + 4
    if md_off + 8 > len(bmd0_bytes):
        return {}
    m_cnt = bmd0_bytes[md_off + 1]
    m_ofs_entry = struct.unpack_from("<H", bmd0_bytes, md_off + 6)[0]
    if md_off + m_ofs_entry + 4 > len(bmd0_bytes):
        return {}
    m_size_unit = struct.unpack_from("<H", bmd0_bytes, md_off + m_ofs_entry)[0]
    data_start = md_off + m_ofs_entry + 4
    names_start = data_start + m_cnt * m_size_unit

    out: dict[str, dict] = {}
    for i in range(m_cnt):
        if data_start + (i + 1) * m_size_unit > len(bmd0_bytes):
            break
        if names_start + (i + 1) * 16 > len(bmd0_bytes):
            break
        rel = struct.unpack_from("<I", bmd0_bytes, data_start + i * m_size_unit)[0]
        name = bmd0_bytes[names_start + i * 16 : names_start + (i + 1) * 16].split(b"\x00")[0].decode("ascii", "replace")
        moff = mat_blk + rel
        if moff + 32 > len(bmd0_bytes):
            continue
        _tag, _sz, diff_amb, spec_emi, poly_attr, _pam, _tp, _tpm, _pb, flag = struct.unpack_from(
            "<HHIIIIIIHH", bmd0_bytes, moff
        )
        out[name] = {
            "light_mask": poly_attr & 0x0F,
            "flag": flag,
            "diff": _rgb555_to_floats(diff_amb & 0x7FFF),
            "amb": _rgb555_to_floats((diff_amb >> 16) & 0x7FFF),
            "spec": _rgb555_to_floats(spec_emi & 0x7FFF),
            "emi": _rgb555_to_floats((spec_emi >> 16) & 0x7FFF),
        }
    return out


def resolve_field_light(
    a013_bytes: bytes,
    a060_narc,
    a081_narc,
    zone_id: int,
    area_id: int,
    season_idx: int,
    has_seasonal_area: bool = False,
    day_seconds: int = 12 * 3600,
) -> dict | None:
    # Resolves  daytime DS FieldLightEntry for (zone_id, area_id, season_idx)
    # Converts DS light directions (X=East, Y=Up, Z=South) to Blender space (X=East, Y=North=-Z_ds, Z=Up=Y_ds).
    lf_bytes = None
    if a081_narc is not None and len(a081_narc.files) > 1:
        tbl = a081_narc.files[1]
        for i in range(len(tbl) // 4):
            z, val = struct.unpack_from("<HH", tbl, i * 4)
            if z == zone_id and val < len(a081_narc.files):
                lf_bytes = a081_narc.files[val]
                break

    if lf_bytes is None and a060_narc is not None:
        eff_area = area_id + season_idx if has_seasonal_area else area_id
        if (eff_area + 1) * 10 > len(a013_bytes):
            eff_area = area_id if (area_id + 1) * 10 <= len(a013_bytes) else 0
        lights_id = a013_bytes[eff_area * 10 + 7]
        if lights_id < len(a060_narc.files):
            lf_bytes = a060_narc.files[lights_id]

    if not lf_bytes or len(lf_bytes) < 52:
        return None

    cnt = len(lf_bytes) // 52
    s_hours = _LIGHT_CHANGE_HOURS[season_idx % 4]
    chosen = 0
    prev_end = 0
    for i in range(cnt):
        per, minu = struct.unpack_from("<Hh", lf_bytes, i * 52)
        h = s_hours[per] if 0 <= per < len(s_hours) else 0
        end_sec = h * 3600 + minu * 60
        if prev_end <= day_seconds < end_sec:
            chosen = i
            break
        prev_end = end_sec

    off = chosen * 52
    enabled = list(lf_bytes[off + 4 : off + 8])
    cols = struct.unpack_from("<4H", lf_bytes, off + 8)
    dirs = [struct.unpack_from("<3h", lf_bytes, off + 16 + j * 6) for j in range(4)]
    mats = struct.unpack_from("<6H", lf_bytes, off + 40)

    lights = []
    for j in range(4):
        dx, dy, dz = dirs[j]
        mag = (dx * dx + dy * dy + dz * dz) ** 0.5
        if mag > 1e-6:
            nx, ny, nz = dx / mag, dy / mag, dz / mag
        else:
            nx, ny, nz = 0.0, -1.0, 0.0
        lights.append({
            "enabled": bool(enabled[j]),
            "color": _rgb555_to_floats(cols[j]),
            "dir_bl": [round(nx, 5), round(-nz, 5), round(ny, 5)],
        })

    return {
        "lights": lights,
        "diff": _rgb555_to_floats(mats[0]),
        "amb": _rgb555_to_floats(mats[1]),
        "spec": _rgb555_to_floats(mats[2]),
        "emi": _rgb555_to_floats(mats[3]),
    }
