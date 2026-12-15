import os
import sys
import json
import math
import queue
import shutil
import struct
import hashlib
import tempfile
import argparse
import threading
import subprocess
from pathlib import Path
from collections import deque

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import ndspy.rom
import ndspy.narc
from PIL import Image

from extract_actors import parse_zone_events, extract_standing_sprite, SEASON_FLAGS, ZONE_RAIL_FILE, nudge_blocked_ground_npcs
from extract_map_data import (
    extract_bmd0_from_chunk,
    parse_chunk_props,
    parse_chunk_walkable_tiles,
    parse_chunk_water_tiles,
    parse_map_replace_entries,
    apply_map_replace_to_chunks,
    extract_matrix_halo_chunks,
    unpack_prop_models,
    unpack_prop_bundle_info,
    convert_nsbmd_to_glb,
    parse_bmd0_material_lighting,
    resolve_field_light,
)
from catalogue_zones import build_zone_catalog, area_has_seasons, is_white2_rom

SEASON_NAMES = ("spring", "summer", "autumn", "winter")
SEASON_INDICES = {"spring": 0, "summer": 1, "autumn": 2, "winter": 3}


def fix_foliage_holes(dir_path: Path):
    # Fills enclosed transparent holes in tree foliage textures for ortho rendering
    for img_path in dir_path.glob("*.png"):
        name_lower = img_path.name.lower()
        if ("ki" in name_lower and "bx" in name_lower) or ("ki0" in name_lower and "b" in name_lower):
            try:
                with Image.open(img_path) as im:
                    im_rgba = im.convert("RGBA")
                w, h = im_rgba.size
                px = im_rgba.load()
                is_exterior = [[False] * h for _ in range(w)]
                q = deque()
                for x in range(w):
                    for y in (0, h - 1):
                        if px[x, y][3] < 128 and not is_exterior[x][y]:
                            is_exterior[x][y] = True
                            q.append((x, y))
                for y in range(h):
                    for x in (0, w - 1):
                        if px[x, y][3] < 128 and not is_exterior[x][y]:
                            is_exterior[x][y] = True
                            q.append((x, y))
                while q:
                    cx, cy = q.popleft()
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < w and 0 <= ny < h and not is_exterior[nx][ny] and px[nx, ny][3] < 128:
                            is_exterior[nx][ny] = True
                            q.append((nx, ny))
                holes = [(x, y) for x in range(w) for y in range(h) if px[x, y][3] < 128 and not is_exterior[x][y]]
                if holes:
                    for hx, hy in holes:
                        best_dist = 9999
                        best_col = (8, 115, 82, 255)
                        for r in range(1, 12):
                            for dx in range(-r, r + 1):
                                for dy in range(-r, r + 1):
                                    nx, ny = hx + dx, hy + dy
                                    if 0 <= nx < w and 0 <= ny < h and px[nx, ny][3] >= 128:
                                        dist = dx * dx + dy * dy
                                        if dist < best_dist:
                                            best_dist = dist
                                            best_col = px[nx, ny]
                            if best_dist < 9999:
                                break
                        px[hx, hy] = (best_col[0], best_col[1], best_col[2], 255)
                    im_rgba.save(img_path)
            except Exception:
                pass


def finalize_rectangle(img: Image.Image, is_exterior: bool) -> Image.Image:
    # Composites the rendered map onto solid black so PopTracker gets a clean rectangle
    bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
    bg.alpha_composite(img)
    return bg


def find_blender() -> Path | None:
    if "BLENDER_EXE" in os.environ and Path(os.environ["BLENDER_EXE"]).exists():
        return Path(os.environ["BLENDER_EXE"])
    which = shutil.which("blender")
    if which:
        return Path(which)
    base_dir = Path(r"C:\Program Files\Blender Foundation")
    if base_dir.exists():
        for b_dir in sorted(base_dir.glob("Blender *"), reverse=True):
            exe = b_dir / "blender.exe"
            if exe.exists():
                return exe
    return None


class SharedAssetCache:
    # Thread-safe content-addressed cache for sprites, nsbtx textures, and converted glbs

    def __init__(self, cache_dir: Path):
        self.root = cache_dir.resolve()
        self.sprites_dir = self.root / "sprites"
        self.nsbtx_dir = self.root / "nsbtx"
        self.glb_dir = self.root / "glb"
        self.sprites_dir.mkdir(parents=True, exist_ok=True)
        self.nsbtx_dir.mkdir(parents=True, exist_ok=True)
        self.glb_dir.mkdir(parents=True, exist_ok=True)

        self._meta_lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._nsbtx_mem: dict[str, Path] = {}
        self._glb_mem: dict[str, Path | None] = {}
        self.glb_hits = 0
        self.glb_misses = 0

    def _lock_for(self, key: str) -> threading.Lock:
        with self._meta_lock:
            lk = self._key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[key] = lk
            return lk

    def get_nsbtx(self, tag: str, data: bytes) -> Path:
        h = hashlib.sha1(data).hexdigest()[:12]
        key = f"{tag}_{h}"
        cached = self._nsbtx_mem.get(key)
        if cached is not None:
            return cached
        with self._lock_for(f"tx:{key}"):
            cached = self._nsbtx_mem.get(key)
            if cached is not None:
                return cached
            out_path = self.nsbtx_dir / f"{key}.nsbtx"
            if not out_path.exists():
                tmp_path = self.nsbtx_dir / f".{key}.{threading.get_ident()}.tmp"
                tmp_path.write_bytes(data)
                os.replace(tmp_path, out_path)
            self._nsbtx_mem[key] = out_path
            return out_path

    def get_glb(
        self,
        apicula_exe: Path,
        model_bytes: bytes,
        tx_paths: list[Path],
        fix_foliage: bool = False,
    ) -> Path | None:
        hasher = hashlib.sha1()
        hasher.update(model_bytes)
        hasher.update(b"|F1|" if fix_foliage else b"|F0|")
        for p in tx_paths:
            hasher.update(p.name.encode("utf-8"))
            hasher.update(b"|")
        key = hasher.hexdigest()[:16]

        if key in self._glb_mem:
            with self._meta_lock:
                self.glb_hits += 1
            return self._glb_mem[key]

        with self._lock_for(f"glb:{key}"):
            if key in self._glb_mem:
                with self._meta_lock:
                    self.glb_hits += 1
                return self._glb_mem[key]

            entry_dir = self.glb_dir / key
            done_marker = entry_dir / ".done"
            if done_marker.exists():
                glbs = list(entry_dir.glob("*.glb"))
                res = glbs[0].resolve() if glbs else None
                self._glb_mem[key] = res
                with self._meta_lock:
                    self.glb_hits += 1
                return res

            with self._meta_lock:
                self.glb_misses += 1

            work_dir = self.glb_dir / f".work_{key}_{threading.get_ident()}"
            shutil.rmtree(work_dir, ignore_errors=True)
            work_dir.mkdir(parents=True, exist_ok=True)
            try:
                nsbmd_path = work_dir / "model.nsbmd"
                nsbmd_path.write_bytes(model_bytes)
                out_sub = work_dir / "out"
                convert_nsbmd_to_glb(apicula_exe, nsbmd_path, tx_paths, out_sub)
                if fix_foliage:
                    fix_foliage_holes(out_sub)
                glbs = list(out_sub.glob("*.glb"))
                entry_dir.mkdir(parents=True, exist_ok=True)
                res: Path | None = None
                if glbs:
                    for item in out_sub.iterdir():
                        if item.is_file():
                            os.replace(item, entry_dir / item.name)
                    res = (entry_dir / glbs[0].name).resolve()
                done_marker.write_text("ok", encoding="utf-8")
                self._glb_mem[key] = res
                return res
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)


class _BlenderWorker:
    def __init__(self, blender_exe: Path, render_script: Path):
        self.blender_exe = blender_exe
        self.render_script = render_script
        self.proc: subprocess.Popen | None = None
        self._start()

    def _start(self):
        self.close()
        cmd = [
            str(self.blender_exe),
            "-b",
            "-P",
            str(self.render_script.resolve()),
            "--",
            "--worker",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        # Wait for WORKER_READY banner
        assert self.proc.stdout is not None
        tail: list[str] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Blender worker failed to start: {' | '.join(tail[-8:])}")
            s = line.strip()
            if s == "WORKER_READY":
                break
            if s:
                tail.append(s)

    def render(self, cfg_file: Path) -> tuple[bool, str]:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        tail: list[str] = []
        try:
            self.proc.stdin.write(f"{cfg_file.resolve()}\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    self._start()
                    return False, f"Blender worker exited unexpectedly: {' | '.join(tail[-8:])}"
                s = line.strip()
                if s == "DONE_OK":
                    return True, ""
                if s.startswith("DONE_ERR"):
                    return False, s
                if s:
                    tail.append(s)
        except Exception as exc:
            self._start()
            return False, str(exc)

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


class BlenderWorkerPool:
    # Pool of persistent background Blender workers to avoid per-map cold startup
    def __init__(self, blender_exe: Path, render_script: Path, size: int):
        self._q: queue.Queue[_BlenderWorker] = queue.Queue()
        self._workers: list[_BlenderWorker] = []
        for _ in range(max(1, size)):
            w = _BlenderWorker(blender_exe, render_script)
            self._workers.append(w)
            self._q.put(w)

    def render(self, cfg_file: Path) -> tuple[bool, str]:
        w = self._q.get()
        try:
            return w.render(cfg_file)
        finally:
            self._q.put(w)

    def close(self):
        for w in self._workers:
            w.close()
        self._workers.clear()


def resolve_area_data(a013_bytes: bytes, area_id: int, season_idx: int) -> tuple[int, int, int]:
    # AreaData lookup: returns (prop_bundle_id, tex_set_id, is_exterior)
    eff_area = area_id + season_idx if area_has_seasons(area_id) else area_id
    if (eff_area + 1) * 10 > len(a013_bytes):
        eff_area = area_id if (area_id + 1) * 10 <= len(a013_bytes) else 0
    p_id, t_id, _srt, _pat, is_ext, _lgt, _edg, _act = struct.unpack_from("<HHBBBBBB", a013_bytes, eff_area * 10)
    return p_id, t_id, is_ext


def compute_distinct_seasons(
    zone_id: int,
    zone_meta: dict,
    rom_data: dict,
    replace_entries: list[dict],
    is_white2: bool,
    requested_seasons: list[str],
) -> list[tuple[str, list[str]]]:
    # Groups requested seasons that produce identical map states into (canonical_season, [seasons])
    if len(requested_seasons) <= 1:
        return [(requested_seasons[0], list(requested_seasons))]

    ev_file_id = zone_meta.get("event_file_id")
    ev_bytes = rom_data["a126"].files[ev_file_id] if (ev_file_id is not None and ev_file_id < len(rom_data["a126"].files)) else b""
    # Extract all NPC flags in this zone to detect seasonal NPC presence
    npc_flags = set()
    if len(ev_bytes) >= 8:
        nf, nn = ev_bytes[4], ev_bytes[5]
        off = 8 + nf * 20
        for _ in range(nn):
            if off + 36 > len(ev_bytes):
                break
            flg = struct.unpack_from("<H", ev_bytes, off + 8)[0]
            if flg in SEASON_FLAGS:
                npc_flags.add(flg)
            off += 36

    sig_to_seasons: dict[tuple, list[str]] = {}
    order: list[tuple] = []
    area_id = zone_meta["area_id"]
    has_seas_area = area_has_seasons(area_id)

    for s_name in requested_seasons:
        s_idx = SEASON_INDICES[s_name]
        eff_mat, eff_chunks = apply_map_replace_to_chunks(
            zone_meta["matrix_id"],
            zone_meta["chunks"],
            rom_data["a009"],
            replace_entries,
            zone_id,
            s_idx,
            is_white2=is_white2,
        )
        p_id, t_id, is_ext = resolve_area_data(rom_data["a013"], area_id, s_idx)
        active_s_flags = tuple(sorted(f for f in npc_flags if s_idx in SEASON_FLAGS[f]))
        # Seasonal areas also toggle snow/leaves/flowers materials in Blender across seasons
        mat_tag = s_idx if has_seas_area else 0
        chunk_sig = tuple((c["rel_col"], c["rel_row"], c["chunk_id"]) for c in eff_chunks)
        sig = (eff_mat, chunk_sig, p_id, t_id, is_ext, active_s_flags, mat_tag)
        if sig not in sig_to_seasons:
            sig_to_seasons[sig] = []
            order.append(sig)
        sig_to_seasons[sig].append(s_name)

    return [(sig_to_seasons[sig][0], sig_to_seasons[sig]) for sig in order]


def render_zone(
    zone_id: int,
    zone_meta: dict,
    rom_data: dict,
    replace_entries: list[dict],
    is_white2: bool,
    out_dir: Path,
    blender_exe: Path,
    apicula_exe: Path,
    keep_temp: bool = False,
    no_npcs: bool = False,
    season: str = "spring",
    shared_seasons: list[str] | None = None,
    single_variant: bool = False,
    pitch_override: float | None = None,
    no_mask: bool = False,
    asset_cache: SharedAssetCache | None = None,
    blender_pool: BlenderWorkerPool | None = None,
    state_variant: str | None = None,
):
    # Renders a single zone to an ortho map PNG and exports its PopTracker checks JSON
    season_lower = season.lower()
    s_idx = SEASON_INDICES.get(season_lower, 0)

    maps_dir = out_dir / "images" / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    pop_dir = out_dir / "poptracker_checks"
    pop_dir.mkdir(parents=True, exist_ok=True)

    # Output naming: zone_{id}[_{state_variant}][_{season}].png
    state_sfx = f"_{state_variant}" if state_variant else ""
    out_png = maps_dir / (f"zone_{zone_id}{state_sfx}.png" if single_variant else f"zone_{zone_id}{state_sfx}_{season_lower}.png")
    out_default_png = maps_dir / f"zone_{zone_id}{state_sfx}.png"
    out_checks_json = pop_dir / (f"zone_{zone_id}{state_sfx}.json" if single_variant else f"zone_{zone_id}{state_sfx}_{season_lower}.json")
    out_default_checks_json = pop_dir / f"zone_{zone_id}{state_sfx}.json"

    eff_matrix, chunks_info = apply_map_replace_to_chunks(
        zone_meta["matrix_id"],
        zone_meta["chunks"],
        rom_data["a009"],
        replace_entries,
        zone_id,
        s_idx,
        is_white2=is_white2,
    )
    if zone_id == 120 and state_variant == "frozen":
        fmap = {200: 352, 201: 354, 202: 353, 203: 355} if is_white2 else {74: 356, 75: 357, 76: 358, 77: 359}
        chunks_info = [dict(c, chunk_id=fmap.get(c["chunk_id"], c["chunk_id"])) for c in chunks_info]
    if not chunks_info:
        print(f"Skipping Zone {zone_id}: No 3D terrain chunks.")
        return None

    width_chunks = max(c["rel_col"] for c in chunks_info) + 1
    height_chunks = max(c["rel_row"] for c in chunks_info) + 1

    # Detect 64x64 double-size chunks and shift center by (+256, -256) to align tile (32, 32)
    double_chunk_offset = 0.0
    if len(chunks_info) == 1 and width_chunks == 1 and height_chunks == 1:
        _cid0 = chunks_info[0]["chunk_id"]
        if _cid0 < len(rom_data["a008"].files):
            _cb0 = rom_data["a008"].files[_cid0]
            if len(_cb0) >= 16 and _cb0[:2] in (b"WB", b"GC", b"RD"):
                _toff0 = struct.unpack_from("<I", _cb0, 8)[0]
                if _toff0 > 0 and _toff0 + 4 <= len(_cb0):
                    _pw0, _ph0 = struct.unpack_from("<HH", _cb0, _toff0)
                    if _pw0 == 64 and _ph0 == 64:
                        width_chunks = 2
                        height_chunks = 2
                        double_chunk_offset = 256.0

    temp_dir_obj = tempfile.TemporaryDirectory(prefix=f"map_render_z{zone_id}_{season_lower}_")
    temp_dir = Path(temp_dir_obj.name)

    try:
        if asset_cache is None:
            asset_cache = SharedAssetCache(out_dir / ".render_cache")

        # AreaData lookup (terrain texture, prop bundle, exterior flag)
        area_id = zone_meta["area_id"]
        if zone_id == 120 and state_variant == "frozen":
            area_id = 270 if is_white2 else 266
        has_seas_area = area_has_seasons(area_id)
        prop_bundle_id, tex_set_id, is_ext = resolve_area_data(rom_data["a013"], area_id, s_idx)

        area_tex_bytes = rom_data["a014"].files[tex_set_id] if tex_set_id < len(rom_data["a014"].files) else b""
        area_nsbtx = asset_cache.get_nsbtx(f"area_{tex_set_id}", area_tex_bytes)

        # Collect fallback textures from global bundle 0 (+ common exterior fallback sets if exterior)
        extra_nsbtx = []
        if is_ext:
            for extra_area in (210, 214, 66, 64, 68):
                cand_tex_id = extra_area + (s_idx if area_has_seasons(extra_area) else 0)
                if cand_tex_id != tex_set_id and cand_tex_id < len(rom_data["a014"].files):
                    cand_bytes = rom_data["a014"].files[cand_tex_id]
                    if cand_bytes:
                        extra_nsbtx.append(asset_cache.get_nsbtx(f"area_{cand_tex_id}", cand_bytes))

        # Extract seasonal prop bundles via AreaData
        prop_models_archive = rom_data["a225"] if is_ext else rom_data["a226"]
        prop_tex_archive = rom_data["a174"] if is_ext else rom_data["a175"]

        prop_bundle_bytes = prop_models_archive.files[prop_bundle_id] if prop_bundle_id < len(prop_models_archive.files) else b""
        prop_models_map = unpack_prop_models(prop_bundle_bytes)
        prop_bundle_info = unpack_prop_bundle_info(prop_bundle_bytes)

        # Fallback to global bundle 0 (doors, standard props)
        global_models_bytes = prop_models_archive.files[0] if len(prop_models_archive.files) > 0 else b""
        for k, v in unpack_prop_models(global_models_bytes).items():
            prop_models_map.setdefault(k, v)
        for k, v in unpack_prop_bundle_info(global_models_bytes).items():
            prop_bundle_info.setdefault(k, v)

        ext_tag = "ext" if is_ext else "int"
        global_tex_bytes = prop_tex_archive.files[0] if len(prop_tex_archive.files) > 0 else b""
        global_props_nsbtx = asset_cache.get_nsbtx(f"props_{ext_tag}_0", global_tex_bytes)
        extra_nsbtx.append(global_props_nsbtx)

        prop_tex_bytes = prop_tex_archive.files[prop_bundle_id] if prop_bundle_id < len(prop_tex_archive.files) else b""
        props_nsbtx = asset_cache.get_nsbtx(f"props_{ext_tag}_{prop_bundle_id}", prop_tex_bytes)

        # Extract terrain chunks, props, and walkable tile bounds
        chunks_cfg = []
        all_props_cfg = []
        needed_prop_ids = set()

        play_min_tx, play_max_tx = 10**9, -1
        play_min_tz, play_max_tz = 10**9, -1
        walkable_rel_tiles: set[tuple[int, int]] = set()
        water_rel_tiles: set[tuple[int, int]] = set()

        # Union walkable tiles across all 4 seasons so seasonal variants share identical crop/mask
        if not single_variant:
            for other_s in range(4):
                if other_s == s_idx:
                    continue
                _, other_chunks = apply_map_replace_to_chunks(
                    zone_meta["matrix_id"],
                    zone_meta["chunks"],
                    rom_data["a009"],
                    replace_entries,
                    zone_id,
                    other_s,
                    is_white2=is_white2,
                )
                for oc in other_chunks:
                    ocid = oc["chunk_id"]
                    if ocid >= len(rom_data["a008"].files):
                        continue
                    o_rel_c = oc.get("rel_col", 0)
                    o_rel_r = oc.get("rel_row", 0)
                    for lx, lz in parse_chunk_walkable_tiles(rom_data["a008"].files[ocid]):
                        rtx, rtz = o_rel_c * 32 + lx, o_rel_r * 32 + lz
                        walkable_rel_tiles.add((rtx, rtz))
                        if rtx < play_min_tx: play_min_tx = rtx
                        if rtx > play_max_tx: play_max_tx = rtx
                        if rtz < play_min_tz: play_min_tz = rtz
                        if rtz > play_max_tz: play_max_tz = rtz

        for c_entry in chunks_info:
            cid = c_entry["chunk_id"]
            if cid >= len(rom_data["a008"].files):
                continue
            c_bytes = rom_data["a008"].files[cid]
            bmd0 = extract_bmd0_from_chunk(c_bytes)
            if not bmd0:
                continue

            rel_c = c_entry.get("rel_col", 0)
            rel_r = c_entry.get("rel_row", 0)

            wtiles = parse_chunk_walkable_tiles(c_bytes)
            if wtiles:
                for lx, lz in wtiles:
                    rtx, rtz = rel_c * 32 + lx, rel_r * 32 + lz
                    walkable_rel_tiles.add((rtx, rtz))
                    if rtx < play_min_tx: play_min_tx = rtx
                    if rtx > play_max_tx: play_max_tx = rtx
                    if rtz < play_min_tz: play_min_tz = rtz
                    if rtz > play_max_tz: play_max_tz = rtz
            for lx, lz in parse_chunk_water_tiles(c_bytes):
                water_rel_tiles.add((rel_c * 32 + lx, rel_r * 32 + lz))

            chunk_glb = asset_cache.get_glb(apicula_exe, bmd0, [area_nsbtx] + extra_nsbtx, fix_foliage=True)
            if chunk_glb is None:
                continue

            # Skyarrow Bridge (z249)
            if zone_id == 249:
                x_offset = rel_c * 2048.0 + 768.0
                y_offset = -rel_r * 2048.0 - 768.0
            else:
                x_offset = rel_c * 512.0 + double_chunk_offset
                y_offset = -rel_r * 512.0 - double_chunk_offset
            chunks_cfg.append({
                "glb_path": str(chunk_glb),
                "x_offset": x_offset,
                "y_offset": y_offset,
                "mat_lighting": parse_bmd0_material_lighting(bmd0),
            })

            for p in parse_chunk_props(c_bytes):
                needed_prop_ids.add(p["prop_id"])
                all_props_cfg.append({
                    "prop_id": p["prop_id"],
                    "x": p["x"],
                    "y": p["y"],
                    "z": p["z"],
                    "rot": p["rot"],
                    "chunk_x_offset": x_offset,
                    "chunk_y_offset": y_offset,
                })
                if p["prop_id"] in prop_bundle_info:
                    d_info = prop_bundle_info[p["prop_id"]]
                    d_pid = d_info["doorResId"]
                    rad = p["rot"] * (2.0 * math.pi) / 65536.0
                    cos_r, sin_r = math.cos(rad), math.sin(rad)
                    dx_rot = d_info["doorX"] * cos_r - d_info["doorZ"] * sin_r
                    dz_rot = d_info["doorX"] * sin_r + d_info["doorZ"] * cos_r
                    needed_prop_ids.add(d_pid)
                    all_props_cfg.append({
                        "prop_id": d_pid,
                        "x": p["x"] + dx_rot,
                        "y": p["y"] + d_info["doorY"],
                        "z": p["z"] - dz_rot,
                        "rot": p["rot"],
                        "chunk_x_offset": x_offset,
                        "chunk_y_offset": y_offset,
                    })

        if not chunks_cfg:
            print(f"Skipping Zone {zone_id}: No convertible BMD0 chunks.")
            return None

        # 1-chunk visual halo for multi-zone matrices so adjacent gates/cliffs/water stay seamless
        halo_chunks = []
        if eff_matrix < len(rom_data["a009"].files):
            halo_chunks = extract_matrix_halo_chunks(
                rom_data["a009"].files[eff_matrix],
                chunks_info,
                replace_entries,
                eff_matrix,
                s_idx,
                is_white2=is_white2,
            )

        zd_bytes = rom_data["a012"].files[0]
        num_zones_total = len(zd_bytes) // 48
        nsbtx_cache: dict[int, Path] = {tex_set_id: area_nsbtx}
        halo_prop_models_cache: dict[int, dict[int, bytes]] = {prop_bundle_id: prop_models_map}
        halo_prop_info_cache: dict[int, dict[int, dict]] = {prop_bundle_id: prop_bundle_info}
        halo_prop_tex_cache: dict[int, Path] = {prop_bundle_id: props_nsbtx}

        for h_entry in halo_chunks:
            h_cid = h_entry["chunk_id"]
            if h_cid >= len(rom_data["a008"].files):
                continue
            h_bytes = rom_data["a008"].files[h_cid]
            h_bmd0 = extract_bmd0_from_chunk(h_bytes)
            if not h_bmd0:
                continue

            # Resolve neighbor's own seasonal AreaData if it belongs to a valid zone
            nz = h_entry.get("neighbor_zone_id")
            if nz is not None and nz < num_zones_total:
                h_area = struct.unpack_from("<H", zd_bytes, nz * 48 + 2)[0]
                h_pid, h_tid, h_ext = resolve_area_data(rom_data["a013"], h_area, s_idx)
            else:
                h_pid, h_tid, h_ext = prop_bundle_id, tex_set_id, is_ext

            if h_tid not in nsbtx_cache and h_tid < len(rom_data["a014"].files):
                nsbtx_cache[h_tid] = asset_cache.get_nsbtx(f"area_{h_tid}", rom_data["a014"].files[h_tid])
            h_area_tx = nsbtx_cache.get(h_tid, area_nsbtx)

            h_glb = asset_cache.get_glb(apicula_exe, h_bmd0, [h_area_tx, area_nsbtx] + extra_nsbtx, fix_foliage=True)
            if h_glb is None:
                continue

            hx_off = h_entry["rel_col"] * 512.0
            hy_off = -h_entry["rel_row"] * 512.0
            chunks_cfg.append({
                "glb_path": str(h_glb),
                "x_offset": hx_off,
                "y_offset": hy_off,
                "mat_lighting": parse_bmd0_material_lighting(h_bmd0),
            })

            # Load neighbor prop bundle if different
            if h_pid not in halo_prop_models_cache and h_ext == is_ext:
                hb = prop_models_archive.files[h_pid] if h_pid < len(prop_models_archive.files) else b""
                hm = unpack_prop_models(hb)
                hi_map = unpack_prop_bundle_info(hb)
                for k, v in unpack_prop_models(global_models_bytes).items():
                    hm.setdefault(k, v)
                for k, v in unpack_prop_bundle_info(global_models_bytes).items():
                    hi_map.setdefault(k, v)
                halo_prop_models_cache[h_pid] = hm
                halo_prop_info_cache[h_pid] = hi_map
                ht_bytes = prop_tex_archive.files[h_pid] if h_pid < len(prop_tex_archive.files) else b""
                halo_prop_tex_cache[h_pid] = asset_cache.get_nsbtx(f"props_{ext_tag}_{h_pid}", ht_bytes)

            hm_map = halo_prop_models_cache.get(h_pid, prop_models_map)
            hi_map = halo_prop_info_cache.get(h_pid, prop_bundle_info)
            for p in parse_chunk_props(h_bytes):
                # Merge halo prop models into prop_models_map
                if p["prop_id"] in hm_map and p["prop_id"] not in prop_models_map:
                    prop_models_map[p["prop_id"]] = hm_map[p["prop_id"]]
                needed_prop_ids.add(p["prop_id"])
                all_props_cfg.append({
                    "prop_id": p["prop_id"],
                    "x": p["x"],
                    "y": p["y"],
                    "z": p["z"],
                    "rot": p["rot"],
                    "chunk_x_offset": hx_off,
                    "chunk_y_offset": hy_off,
                })
                if p["prop_id"] in hi_map:
                    d_info = hi_map[p["prop_id"]]
                    d_pid = d_info["doorResId"]
                    if d_pid in hm_map and d_pid not in prop_models_map:
                        prop_models_map[d_pid] = hm_map[d_pid]
                    rad = p["rot"] * (2.0 * math.pi) / 65536.0
                    cos_r, sin_r = math.cos(rad), math.sin(rad)
                    dx_rot = d_info["doorX"] * cos_r - d_info["doorZ"] * sin_r
                    dz_rot = d_info["doorX"] * sin_r + d_info["doorZ"] * cos_r
                    needed_prop_ids.add(d_pid)
                    all_props_cfg.append({
                        "prop_id": d_pid,
                        "x": p["x"] + dx_rot,
                        "y": p["y"] + d_info["doorY"],
                        "z": p["z"] - dz_rot,
                        "rot": p["rot"],
                        "chunk_x_offset": hx_off,
                        "chunk_y_offset": hy_off,
                    })

        # Convert 3D props via GLB cache
        props_glb_dir = temp_dir / "props"
        prop_glb_map: dict[str, str] = {}
        prop_mat_lighting: dict[str, dict] = {}
        all_prop_tx = [props_nsbtx] + [p for k, p in halo_prop_tex_cache.items() if k != prop_bundle_id]
        prop_tx_list = all_prop_tx + [area_nsbtx] + extra_nsbtx
        for pid in needed_prop_ids:
            if pid in prop_models_map:
                p_glb = asset_cache.get_glb(apicula_exe, prop_models_map[pid], prop_tx_list, fix_foliage=True)
                if p_glb is not None:
                    prop_glb_map[str(pid)] = str(p_glb)
                    prop_mat_lighting[str(pid)] = parse_bmd0_material_lighting(prop_models_map[pid])

        # Extract actors, hidden items, and warps
        state_inc_flags: set[int] | None = None
        state_exc_flags: set[int] | None = None
        if zone_id == 120:
            if state_variant == "frozen":
                state_exc_flags = {993}
            else:
                state_inc_flags = {993}
                state_exc_flags = {794, 795, 796, 797, 798}
        elif zone_id == 62:
            state_inc_flags = {764}
            state_exc_flags = {762}
        elif zone_id == 552:
            if state_variant == "pwt":
                state_inc_flags = {829, 830, 831, 832, 833}
                state_exc_flags = {975, 977, 1029, 1478, 1479}
            elif state_variant == "postgame":
                state_exc_flags = {829, 830, 831, 832, 833, 834}

        entities, hidden_items, warps = [], [], []
        ev_file_id = zone_meta.get("event_file_id")
        scr_id = zone_meta.get("script_id")
        scr_bytes = rom_data["a056"].files[scr_id] if (scr_id is not None and scr_id < len(rom_data["a056"].files)) else b""
        if ev_file_id is not None and ev_file_id < len(rom_data["a126"].files):
            ev_bytes = rom_data["a126"].files[ev_file_id]
            sprites_dir = asset_cache.sprites_dir
            entities, hidden_items, warps = parse_zone_events(
                ev_bytes,
                rom_data["a047"],
                rom_data["a048"],
                sprites_dir,
                zone_id=zone_id,
                season=season_lower,
                script_bytes=scr_bytes,
                rail_narc=rom_data.get("a078"),
                include_flags=state_inc_flags,
                exclude_flags=state_exc_flags,
            )

        # Camera & PopTracker projection (padded for overhangs; pure-NG rail maps default to top-down)
        is_pure_ng = (play_max_tx < play_min_tx)
        pitch_deg = pitch_override if pitch_override is not None else 36.0
        theta = math.radians(pitch_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        pad_x = 96
        max_prop_y = max((p["y"] for p in all_props_cfg), default=0.0)
        pad_top = max(128, int(math.ceil(max_prop_y * sin_t)) + 96)
        if zone_id == 214:
            pad_top = max(pad_top, 280)
        pad_bottom = 128
        res_x = width_chunks * 512 + 2 * pad_x
        res_y = int(round(height_chunks * 512 * cos_t)) + pad_top + pad_bottom

        cam_center_x = (width_chunks - 1) * 256.0
        cam_center_y = -((height_chunks - 1) * 256.0) + ((pad_top - pad_bottom) / 2.0) / cos_t
        ortho_scale = float(res_x)

        # Frame Skyarrow Bridge's elevated rail deck
        if zone_id == 249:
            pitch_deg = pitch_override if pitch_override is not None else 0.0
            theta = math.radians(pitch_deg)
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)
            cam_center_x = 1720.0
            cam_center_y = -2750.0
            ortho_scale = 1100.0
            res_x = 660
            res_y = 2280

        abs_cols = [c["abs_col"] for c in chunks_info if "abs_col" in c]
        abs_rows = [c["abs_row"] for c in chunks_info if "abs_row" in c]
        origin_tx = min(abs_cols) * 32 if abs_cols else 0
        origin_tz = min(abs_rows) * 32 if abs_rows else 0
        max_rel_tx = width_chunks * 32 - 1
        max_rel_tz = height_chunks * 32 - 1

        # Include warps & active entities inside this zone's chunk span in playable bounds
        for w in warps:
            rtx, rtz = w["tx"] - origin_tx, w["tz"] - origin_tz
            if 0 <= rtx <= max_rel_tx and 0 <= rtz <= max_rel_tz:
                play_min_tx = min(play_min_tx, rtx)
                play_max_tx = max(play_max_tx, rtx)
                play_min_tz = min(play_min_tz, rtz)
                play_max_tz = max(play_max_tz, rtz)

        poptracker_checks = []

        in_bounds_entities = []
        actor_bmd_res_ids: set[int] = set()
        is_rail_zone = zone_id in ZONE_RAIL_FILE
        nudge_blocked_ground_npcs(entities, walkable_rel_tiles, water_rel_tiles, origin_tx=origin_tx, origin_tz=origin_tz)
        for ent in entities:
            rel_tx = ent["tx"] - origin_tx
            rel_tz = ent["tz"] - origin_tz
            if not is_rail_zone and not (0 <= rel_tx <= max_rel_tx and 0 <= rel_tz <= max_rel_tz):
                continue
            ent["world_x"] = -256.0 + (rel_tx + 0.5) * 16.0
            ent["world_y"] = +256.0 - (rel_tz + 0.5) * 16.0
            ent["world_z"] = ent["elevation"]
            if ent.get("is_3d_bmd"):
                # Place 3D actor (Strength boulder, etc.) as a 3D prop using synthetic negative prop_id
                b_rid = ent["bmd_res_id"]
                syn_pid = 90000 + b_rid
                actor_bmd_res_ids.add(b_rid)
                all_props_cfg.append({
                    "prop_id": syn_pid,
                    "x": ent["world_x"],
                    "y": ent["world_z"],
                    "z": ent["world_y"],
                    "rot": 0,
                    "chunk_x_offset": 0.0,
                    "chunk_y_offset": 0.0,
                })
                continue
            in_bounds_entities.append(ent)

            play_min_tx = min(play_min_tx, rel_tx)
            play_max_tx = max(play_max_tx, rel_tx)
            play_min_tz = min(play_min_tz, rel_tz)
            play_max_tz = max(play_max_tz, rel_tz)

            if zone_id == 249:
                # Top-down projection for Skyarrow Bridge
                px = int(round((ent["world_x"] - (cam_center_x - ortho_scale / 2.0)) * (res_x / ortho_scale)))
                view_h_world = ortho_scale * (res_y / res_x)
                py = int(round(((cam_center_y + view_h_world / 2.0) - ent["world_y"]) * (res_y / view_h_world)))
            else:
                px = int(round((rel_tx + 0.5) * 16.0)) + pad_x
                py = int(round((rel_tz + 0.5) * 16.0 * cos_t - ent["elevation"] * sin_t)) + pad_top
            ent["screen_x"] = px
            ent["screen_y"] = py

            if ent["role"] in ("item", "badge", "gift_npc", "trainer"):
                tids = ent.get("trainer_ids", [])
                sflags = ent.get("script_flags", [])
                chk_flag = ent["flag"]
                if ent["role"] == "trainer" and tids:
                    chk_flag = 1520 + tids[0]
                elif ent["role"] in ("gift_npc", "badge") and sflags:
                    chk_flag = sflags[0]
                check = {
                    "role": ent["role"],
                    "name": f"{ent['role']} (Script {ent['script_id']} Flag {chk_flag})",
                    "x": px,
                    "y": py,
                    "tile_x": ent["tx"],
                    "tile_z": ent["tz"],
                    "script_id": ent["script_id"],
                    "flag": chk_flag,
                    "npc_flag": ent["flag"],
                    "trainer_ids": tids,
                    "script_flags": sflags,
                }
                poptracker_checks.append(check)

        covered_trainer_ids: set[int] = set()
        for c in poptracker_checks:
            if c["role"] == "trainer":
                covered_trainer_ids.update(c.get("trainer_ids", []))

        for hi in hidden_items:
            hi_role = hi.get("role", "hidden_item")
            hi_tids = hi.get("trainer_ids", [])
            if hi_role == "trigger_trainer" and hi_tids and set(hi_tids).issubset(covered_trainer_ids):
                continue
            rel_tx = hi["tx"] - origin_tx
            rel_tz = hi["tz"] - origin_tz
            px = int(round((rel_tx + 0.5) * 16.0)) + pad_x
            py = int(round((rel_tz + 0.5) * 16.0 * cos_t - hi["elevation"] * sin_t)) + pad_top
            hi_flag = hi.get("flag", 0)
            poptracker_checks.append({
                "role": hi_role,
                "name": f"{hi_role} (Script {hi['script_id']} Flag {hi_flag})",
                "x": px,
                "y": py,
                "tile_x": hi["tx"],
                "tile_z": hi["tz"],
                "script_id": hi["script_id"],
                "flag": hi_flag,
                "trainer_ids": hi_tids,
                "script_flags": hi.get("script_flags", []),
            })

        # Convert any 3D actor BMD0s (Strength boulders, etc. from a/0/4/8[0..6])
        for b_rid in actor_bmd_res_ids:
            syn_pid = 90000 + b_rid
            b_glb = asset_cache.get_glb(apicula_exe, rom_data["a048"].files[b_rid], prop_tx_list, fix_foliage=False)
            if b_glb is not None:
                prop_glb_map[str(syn_pid)] = str(b_glb)
                prop_mat_lighting[str(syn_pid)] = parse_bmd0_material_lighting(rom_data["a048"].files[b_rid])

        # Dynamic ov107/ov117 field gimmicks (Chargestone Cave pushable electric rocks)
        CHARGESTONE_ROCKS = {
            195: [(15, 0, 39), (24, 0, 46), (9, 0, 26), (20, 1, 27), (21, 1, 26), (24, 1, 16), (24, 1, 17), (34, 0, 26), (40, 1, 12), (60, 0, 42), (61, 0, 52), (61, 0, 53)],
            196: [(43, 1, 49), (47, 1, 45), (45, 0, 14), (43, 0, 12), (36, 0, 18)],
            197: [(9, 0, 23), (21, 0, 9), (24, 0, 3)],
        }
        if zone_id in CHARGESTONE_ROCKS and "a074" in rom_data:
            stone_bmd = rom_data["a074"].files[78]
            s_glb = asset_cache.get_glb(apicula_exe, stone_bmd, [], fix_foliage=False)
            if s_glb is not None:
                prop_glb_map["92078"] = str(s_glb)
            for stx, sty, stz in CHARGESTONE_ROCKS[zone_id]:
                rel_tx = stx - origin_tx
                rel_tz = stz - origin_tz
                if 0 <= rel_tx <= max_rel_tx and 0 <= rel_tz <= max_rel_tz:
                    all_props_cfg.append({
                        "prop_id": 92078,
                        "x": -256.0 + (rel_tx + 0.5) * 16.0,
                        "y": float(sty) * 16.0 + 4.0,
                        "z": +256.0 - (rel_tz + 0.5) * 16.0,
                        "rot": 0,
                        "chunk_x_offset": 0.0,
                        "chunk_y_offset": 0.0,
                    })

        # Plasma Frigate engine room laser beams, switches, and barriers
        if zone_id in (561, 564) and "a286" in rom_data:
            a286 = rom_data["a286"]
            frigate_needed_files: set[int] = set()
            # 4 rotating emitter switches (file 0)
            for wx, wy, wz in ((136, 0, 712), (136, 0, 824), (360, 0, 712), (360, 0, 824)):
                frigate_needed_files.add(0)
                all_props_cfg.append({
                    "prop_id": 91000,
                    "x": wx - 256.0,
                    "y": float(wy),
                    "z": 256.0 - wz,
                    "rot": 0,
                    "chunk_x_offset": 0.0,
                    "chunk_y_offset": 0.0,
                })
            # 4 upper laser barriers (file 3)
            for wx, wy, wz in ((248, 0, 272), (248, 0, 256), (248, 0, 240), (248, 0, 224)):
                frigate_needed_files.add(3)
                all_props_cfg.append({
                    "prop_id": 91003,
                    "x": wx - 256.0,
                    "y": float(wy),
                    "z": 256.0 - wz,
                    "rot": 0,
                    "chunk_x_offset": 0.0,
                    "chunk_y_offset": 0.0,
                })
            # 16 movable laser beam panels (file 6) in initial B2/W2 state
            panel_placements = [
                (136, -48, 712, 0), (136, -48, 712, 2), (136, -48, 712, 3), (136, -48, 712, 1),
                (136, -48, 824, 0), (136, -48, 824, 2), (136, -48, 824, 3), (136, -48, 824, 1),
                (360, -48, 712, 0), (360, -48, 712, 2), (360, -48, 712, 3), (360, -48, 712, 1),
                (360, -48, 824, 0), (360, -48, 824, 2), (360, -48, 824, 3), (360, -48, 824, 1),
            ]
            starting_on = (
                [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]
                if is_white2 else
                [1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1]
            )
            rot_lut = (0x4000, 0xC000, 0x8000, 0x0000)
            for (wx, wy, wz, r_idx), is_on in zip(panel_placements, starting_on):
                if is_on:
                    frigate_needed_files.add(6)
                    all_props_cfg.append({
                        "prop_id": 91006,
                        "x": wx - 256.0,
                        "y": float(wy),
                        "z": 256.0 - wz,
                        "rot": rot_lut[r_idx],
                        "chunk_x_offset": 0.0,
                        "chunk_y_offset": 0.0,
                    })
            for fid in frigate_needed_files:
                syn_pid = 91000 + fid
                f_glb = asset_cache.get_glb(apicula_exe, a286.files[fid], [], fix_foliage=False)
                if f_glb is not None:
                    prop_glb_map[str(syn_pid)] = str(f_glb)

        # Driftveil Gym conveyor belts and lifts
        if zone_id == 97 and "a138" in rom_data:
            a138 = rom_data["a138"]
            driftveil_needed_files: set[int] = set()
            # 41 conveyor belt pads: 0..17/37..39 vertical, 18..36/40 horizontal
            driftveil_pads = [
                # 0..17: vertical 7-tile (file 0)
                (0, 96, 200), (0, 256, 200), (0, 416, 200), (0, 576, 200),
                (0, 96, 376), (0, 256, 376), (0, 416, 376), (0, 896, 376),
                (0, 96, 552), (0, 416, 552), (0, 896, 552), (0, 256, 728),
                (0, 896, 728), (0, 96, 904), (0, 256, 904), (0, 576, 904),
                (0, 736, 904), (0, 896, 904),
                # 18..36: horizontal 4-tile (file 1)
                (1, 176, 112), (1, 656, 112), (1, 816, 112), (1, 176, 288),
                (1, 336, 288), (1, 496, 288), (1, 336, 464), (1, 496, 464),
                (1, 656, 464), (1, 816, 464), (1, 656, 640), (1, 176, 816),
                (1, 816, 816), (1, 656, 992), (1, 816, 992), (1, 496, 816),
                (1, 656, 816), (1, 336, 992), (1, 496, 992),
                # 37..39: vertical 18-tile (file 2)
                (2, 576, 464), (2, 736, 464), (2, 416, 816),
                # 40: horizontal 14-tile (file 3)
                (3, 416, 112),
            ]
            for fid, px, pz in driftveil_pads:
                driftveil_needed_files.add(fid)
                all_props_cfg.append({
                    "prop_id": 93000 + fid,
                    "x": (px + 8.0) - 256.0,
                    "y": 0.0,
                    "z": 256.0 - (pz + 8.0),
                    "rot": 0,
                    "chunk_x_offset": 0.0,
                    "chunk_y_offset": 0.0,
                })
            # 4 worker lifts (f9), Clay's lift (f11), and entrance freight lift (f5)
            driftveil_lifts = [
                (9, 264, 472), (9, 744, 472), (9, 264, 1000), (9, 744, 1000),
                (11, 744, 296),
                (5, 184, 1400),
            ]
            for fid, lx, lz in driftveil_lifts:
                driftveil_needed_files.add(fid)
                all_props_cfg.append({
                    "prop_id": 93000 + fid,
                    "x": float(lx) - 256.0,
                    "y": 0.0,
                    "z": 256.0 - float(lz),
                    "rot": 0,
                    "chunk_x_offset": 0.0,
                    "chunk_y_offset": 0.0,
                })
            for fid in driftveil_needed_files:
                syn_pid = 93000 + fid
                d_glb = asset_cache.get_glb(apicula_exe, a138.files[fid], [], fix_foliage=False)
                if d_glb is not None:
                    prop_glb_map[str(syn_pid)] = str(d_glb)
            # Clay stands on dynamic lift_yacon01 (y=0) over a crystal pit; keep him at lift deck height
            for ent in in_bounds_entities:
                if 44 <= ent.get("tx", -1) <= 49 and 16 <= ent.get("tz", -1) <= 20:
                    ent["has_explicit_y"] = True
                    ent["world_z"] = 0.0

        # Old Nimbasa Gym roller coaster cars, switches, and tracks
        if zone_id == 585 and "a292" in rom_data:
            a292 = rom_data["a292"]
            rc_placements = [
                # 4 cars (file 0)
                (0, 360, 32, 600), (0, 664, 32, 616), (0, 552, 32, 104), (0, 88, 32, 600),
                # 4 switches (file 2)
                (2, 472, 32, 536), (2, 216, 32, 264), (2, 744, 32, 664), (2, 408, 32, 152),
                # 4 tracks (files 20, 21, 22, 19)
                (20, 360, 32, 600), (21, 664, 32, 616), (22, 552, 32, 104), (19, 88, 32, 600),
            ]
            rc_needed: set[int] = set()
            for fid, wx, wy, wz in rc_placements:
                rc_needed.add(fid)
                all_props_cfg.append({
                    "prop_id": 94000 + fid,
                    "x": float(wx) - 256.0,
                    "y": float(wy),
                    "z": 256.0 - float(wz),
                    "rot": 0,
                    "chunk_x_offset": 0.0,
                    "chunk_y_offset": 0.0,
                })
            for fid in rc_needed:
                syn_pid = 94000 + fid
                r_glb = asset_cache.get_glb(apicula_exe, a292.files[fid], [], fix_foliage=False)
                if r_glb is not None:
                    prop_glb_map[str(syn_pid)] = str(r_glb)

        # Victory Road entrance badge check gates
        if zone_id == 573 and "a284" in rom_data:
            a284 = rom_data["a284"]
            gate_specs = [
                (1, 77, 5, 53), (4, 72, 5, 53), (7, 67, 5, 53), (10, 62, 5, 53),
                (13, 57, 5, 53), (16, 52, 5, 53), (19, 47, 5, 53), (22, 42, 5, 53),
                (25, 36, 5, 47),
            ]
            # File 1 contains shared TEX0 used by gates 4..22
            gate_donor_tx = asset_cache.get_nsbtx("a284_f1_tex", a284.files[1])
            gate_tx_list = [p for p in (gate_donor_tx, area_nsbtx) if p is not None]
            for fid, gtx, gty, gtz in gate_specs:
                rel_tx = gtx - origin_tx
                rel_tz = gtz - origin_tz
                if 0 <= rel_tx <= max_rel_tx and 0 <= rel_tz <= max_rel_tz:
                    syn_pid = 95000 + fid
                    g_glb = asset_cache.get_glb(apicula_exe, a284.files[fid], gate_tx_list, fix_foliage=False)
                    if g_glb is not None:
                        prop_glb_map[str(syn_pid)] = str(g_glb)
                        prop_mat_lighting[str(syn_pid)] = parse_bmd0_material_lighting(a284.files[fid])
                        all_props_cfg.append({
                            "prop_id": syn_pid,
                            "x": -256.0 + float(rel_tx) * 16.0,
                            "y": float(gty) * 16.0,
                            "z": 256.0 - float(rel_tz) * 16.0,
                            "rot": 0,
                            "chunk_x_offset": 0.0,
                            "chunk_y_offset": 0.0,
                        })

        # Run Blender render
        field_light = resolve_field_light(
            rom_data["a013"],
            rom_data.get("a060"),
            rom_data.get("a081"),
            zone_id,
            area_id,
            s_idx,
            has_seasonal_area=has_seas_area,
        )
        blender_cfg = {
            "output_png": str(out_png.resolve()),
            "resolution_x": res_x,
            "resolution_y": res_y,
            "ortho_scale": ortho_scale,
            "cam_center_x": cam_center_x,
            "cam_center_y": cam_center_y,
            "pitch_deg": pitch_deg,
            "season": season_lower,
            "has_seasonal_area": has_seas_area,
            "field_light": field_light,
            "props_dir": str(props_glb_dir.resolve()),
            "prop_glb_map": prop_glb_map,
            "prop_mat_lighting": prop_mat_lighting,
            "auto_fit_bounds": bool(is_pure_ng and zone_id == 28),
            "chunks": chunks_cfg,
            "props": all_props_cfg,
            "npcs": [e for e in in_bounds_entities if (not no_npcs or e.get("is_item"))],
        }
        cfg_file = temp_dir / "blender_scene_cfg.json"
        cfg_file.write_text(json.dumps(blender_cfg, indent=2), encoding="utf-8")

        render_script = SCRIPT_DIR / "blender_render_map.py"
        if blender_pool is not None:
            ok, err_msg = blender_pool.render(cfg_file)
            if not ok:
                print(f"Blender render failed for Zone {zone_id} ({season_lower}): {err_msg}")
                return None
        else:
            cmd = [str(blender_exe), "-b", "-P", str(render_script.resolve()), "--", "--config", str(cfg_file.resolve())]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"Blender render failed for Zone {zone_id} ({season_lower}):")
                print(res.stderr[:1000])
                return None

        # Playable-area cropping and void trim
        if out_png.exists():
            with Image.open(out_png) as raw_im:
                img = raw_im.convert("RGBA")

            total_left = 0
            total_top = 0

            # Crop to standable-tile visibility bounds (skipped for pure-NG rail maps)
            is_l_shaped = False
            if not is_pure_ng and play_max_tx >= play_min_tx and play_max_tz >= play_min_tz:
                bot_elevs = [e["elevation"] for e in in_bounds_entities if (e["tz"] - origin_tz) >= play_max_tz - 8]
                top_elevs = [e["elevation"] for e in in_bounds_entities if (e["tz"] - origin_tz) <= play_min_tz + 8]
                min_elev = min(bot_elevs, default=0.0)
                max_elev = max(top_elevs, default=0.0)
                neg_elev_pad = max(0, int(math.ceil(-min_elev * sin_t)))
                pos_elev_pad = max(0, int(math.ceil(max_elev * sin_t)))
                is_l_shaped = is_ext and halo_chunks and len(chunks_info) < width_chunks * height_chunks
                is_castelia_pier = zone_id in (30, 31, 32, 33, 34, 35)
                has_north_halo = any(h["rel_row"] < 0 for h in halo_chunks)
                has_south_halo = any(h["rel_row"] >= height_chunks for h in halo_chunks)
                has_west_halo = any(h["rel_col"] < 0 for h in halo_chunks)
                has_east_halo = any(h["rel_col"] >= width_chunks for h in halo_chunks)
                margin_x = 4 if (is_l_shaped or is_castelia_pier) else 2
                margin_top = 4 if is_l_shaped else 3
                margin_bottom = 4 if (is_ext and not has_south_halo) else (3 if is_castelia_pier else 2)
                left_tx = play_min_tx - margin_x
                right_tx = play_max_tx + 1 + margin_x
                if is_ext and has_west_halo:
                    left_tx = max(left_tx, 0)
                if is_ext and has_east_halo:
                    right_tx = min(right_tx, width_chunks * 32)
                c_left = max(0, int(math.floor(left_tx * 16.0)) + pad_x)
                c_right = min(img.width, int(math.ceil(right_tx * 16.0)) + pad_x)
                if height_chunks == 1 and not has_north_halo and not is_castelia_pier and zone_id != 250:
                    c_top = 0
                else:
                    c_top = max(
                        0,
                        int(math.floor((play_min_tz - margin_top) * 16.0 * cos_t)) + pad_top - pos_elev_pad - 56,
                    )
                if is_ext and height_chunks == 1 and not has_south_halo and not is_castelia_pier:
                    c_bottom = img.height
                else:
                    bot_tz = play_max_tz + 1 + margin_bottom
                    if is_ext and has_south_halo:
                        # Never bleed past owned chunks into southern neighbor zones (e.g. PWT below Driftveil)
                        bot_tz = min(bot_tz, height_chunks * 32)
                    c_bottom = min(
                        img.height,
                        int(math.ceil(bot_tz * 16.0 * cos_t)) + pad_top + neg_elev_pad,
                    )
                if c_right > c_left + 16 and c_bottom > c_top + 16:
                    img = img.crop((c_left, c_top, c_right, c_bottom))
                    total_left += c_left
                    total_top += c_top

            # Coarsened orthogonal convex hull mask for non-rectangular exterior zones
            if not no_mask and is_ext and halo_chunks and len(chunks_info) < width_chunks * height_chunks and walkable_rel_tiles:
                from PIL import ImageDraw, ImageChops
                # Keep all walkable components except unanchored outer decorative plateaus
                anchors_rel: set[tuple[int, int]] = set()
                for w_ent in warps:
                    anchors_rel.add((w_ent["tx"] - origin_tx, w_ent["tz"] - origin_tz))
                for ent in in_bounds_entities:
                    anchors_rel.add((ent["tx"] - origin_tx, ent["tz"] - origin_tz))
                active_tiles: set[tuple[int, int]] = set()
                visited_w: set[tuple[int, int]] = set()
                max_tx_lim = width_chunks * 32 - 1
                max_tz_lim = height_chunks * 32 - 1
                for t in walkable_rel_tiles:
                    if t in visited_w:
                        continue
                    comp: set[tuple[int, int]] = set()
                    q = deque([t])
                    visited_w.add(t)
                    while q:
                        tx0, tz0 = q.popleft()
                        comp.add((tx0, tz0))
                        for nx, nz in ((tx0 + 1, tz0), (tx0 - 1, tz0), (tx0, tz0 + 1), (tx0, tz0 - 1)):
                            if (nx, nz) in walkable_rel_tiles and (nx, nz) not in visited_w:
                                visited_w.add((nx, nz))
                                q.append((nx, nz))
                    has_anchor = any(
                        (ax + dx, az + dz) in comp
                        for ax, az in anchors_rel
                        for dx in (-2, -1, 0, 1, 2)
                        for dz in (-2, -1, 0, 1, 2)
                    )
                    touches_outer_edge = any(
                        tx0 == 0 or tx0 == max_tx_lim or tz0 == 0 or tz0 == max_tz_lim
                        for tx0, tz0 in comp
                    )
                    if has_anchor or not touches_outer_edge or not anchors_rel:
                        active_tiles.update(comp)
                if not active_tiles:
                    active_tiles = walkable_rel_tiles

                # Dilate active_tiles by perimeter radius on a 1-tile grid
                PAD_G = 10
                gw = width_chunks * 32 + PAD_G * 2
                gh = height_chunks * 32 + PAD_G * 2
                own_coords = {(c.get("rel_col", 0), c.get("rel_row", 0)) for c in chunks_info}
                row_min = [gw] * gh
                row_max = [-1] * gh
                for rtx, rtz in active_tiles:
                    rad = 4
                    x0_min = PAD_G if has_west_halo else 0
                    x1_max = (width_chunks * 32 - 1 + PAD_G) if has_east_halo else (gw - 1)
                    x0 = max(x0_min, rtx - rad + PAD_G)
                    x1 = min(x1_max, rtx + rad + PAD_G)
                    z0 = max(0, rtz - rad + PAD_G)
                    z1_max = (height_chunks * 32 - 1 + PAD_G) if has_south_halo else (gh - 1)
                    z1 = min(z1_max, rtz + rad + PAD_G)
                    for gz in range(z0, z1 + 1):
                        if x0 < row_min[gz]:
                            row_min[gz] = x0
                        if x1 > row_max[gz]:
                            row_max[gz] = x1

                # Include only surfable water BFS-reachable from active land tiles
                if water_rel_tiles and active_tiles:
                    wq = deque()
                    reach_w: set[tuple[int, int]] = set()
                    for wtx, wtz in water_rel_tiles:
                        if any((wtx + dx, wtz + dz) in active_tiles for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                            reach_w.add((wtx, wtz))
                            wq.append((wtx, wtz))
                    while wq:
                        wtx, wtz = wq.popleft()
                        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nb = (wtx + dx, wtz + dz)
                            if nb in water_rel_tiles and nb not in reach_w:
                                reach_w.add(nb)
                                wq.append(nb)
                    for wtx, wtz in reach_w:
                        x0 = max(0, wtx - 2 + PAD_G)
                        x1 = min(gw - 1, wtx + 2 + PAD_G)
                        z0 = max(0, wtz - 2 + PAD_G)
                        z1 = min(gh - 1, wtz + 2 + PAD_G)
                        for gz in range(z0, z1 + 1):
                            if x0 < row_min[gz]:
                                row_min[gz] = x0
                            if x1 > row_max[gz]:
                                row_max[gz] = x1

                # Keep top edge straight when full top row is owned so elevated exits aren't clipped
                if all((rc, 0) in own_coords for rc in range(width_chunks)):
                    top_valid = [gz for gz in range(min(gh, PAD_G + 14)) if row_max[gz] >= row_min[gz]]
                    if top_valid:
                        top_r = max(row_max[gz] for gz in top_valid)
                        for gz in range(top_valid[0], min(gh, PAD_G + 14)):
                            if row_max[gz] < top_r:
                                row_max[gz] = top_r

                valid_zs = [gz for gz in range(gh) if row_max[gz] >= row_min[gz]]
                if valid_zs:
                    z_top, z_bot = valid_zs[0], valid_zs[-1]
                    # Fill vertical gaps to enforce monotone X/Z orthogonal convex hull
                    z_min_l = min(valid_zs, key=lambda gz: row_min[gz])
                    z_max_r = max(valid_zs, key=lambda gz: row_max[gz])
                    L = [gw] * gh
                    R = [-1] * gh
                    cur = row_min[z_top]
                    for gz in range(z_top, z_min_l + 1):
                        if row_min[gz] < cur:
                            cur = row_min[gz]
                        L[gz] = cur
                    cur = row_min[z_bot]
                    for gz in range(z_bot, z_min_l - 1, -1):
                        if row_min[gz] < cur:
                            cur = row_min[gz]
                        L[gz] = cur
                    cur = row_max[z_top]
                    for gz in range(z_top, z_max_r + 1):
                        if row_max[gz] > cur:
                            cur = row_max[gz]
                        R[gz] = cur
                    cur = row_max[z_bot]
                    for gz in range(z_bot, z_max_r - 1, -1):
                        if row_max[gz] > cur:
                            cur = row_max[gz]
                        R[gz] = cur

                    # Coarsen monotone profile by merging small steps outward
                    def _coarsen_nondec(vals: list[int], min_dz: int = 7, min_dx: int = 8) -> list[int]:
                        if len(vals) <= 1:
                            return list(vals)
                        # Build (start, end_excl, val) runs
                        runs: list[list[int]] = []
                        for idx, v in enumerate(vals):
                            if runs and runs[-1][2] == v:
                                runs[-1][1] = idx + 1
                            else:
                                runs.append([idx, idx + 1, v])
                        # Repeatedly merge small steps into their higher (outer) neighbor
                        while len(runs) > 1:
                            best_i = -1
                            best_score = 10**9
                            for i in range(len(runs) - 1):
                                dz = runs[i][1] - runs[i][0]
                                dx = runs[i + 1][2] - runs[i][2]
                                # Preserve only the outermost border-exit gate ledge (i == 0)
                                if i == 0 and dx >= 14 and dz >= 4:
                                    continue
                                if dz < min_dz or dx < min_dx:
                                    score = dz
                                    if score < best_score:
                                        best_score = score
                                        best_i = i
                            if best_i < 0:
                                break
                            # Push runs[best_i] outward to match runs[best_i + 1]'s outer value
                            runs[best_i + 1][0] = runs[best_i][0]
                            runs.pop(best_i)
                        out = [0] * len(vals)
                        for s, e, v in runs:
                            for idx in range(s, e):
                                out[idx] = v
                        return out

                    # Top-Left: L[z_top..z_min_l] is non-increasing -> negate to make non-decreasing
                    tl = [-v for v in _coarsen_nondec([-L[gz] for gz in range(z_top, z_min_l + 1)])]
                    for i, gz in enumerate(range(z_top, z_min_l + 1)):
                        L[gz] = tl[i]
                    # Bottom-Left: L[z_min_l..z_bot] is non-decreasing -> reverse & negate so outer = smaller L
                    bl_rev = [-v for v in _coarsen_nondec([-L[gz] for gz in range(z_bot, z_min_l - 1, -1)])]
                    for i, gz in enumerate(range(z_bot, z_min_l - 1, -1)):
                        L[gz] = bl_rev[i]
                    # Top-Right: R[z_top..z_max_r] is non-decreasing -> coarsen directly
                    tr = _coarsen_nondec([R[gz] for gz in range(z_top, z_max_r + 1)])
                    for i, gz in enumerate(range(z_top, z_max_r + 1)):
                        R[gz] = tr[i]
                    # Bottom-Right: R[z_max_r..z_bot] is non-increasing -> reverse to make non-decreasing
                    br_rev = _coarsen_nondec([R[gz] for gz in range(z_bot, z_max_r - 1, -1)])
                    for i, gz in enumerate(range(z_bot, z_max_r - 1, -1)):
                        R[gz] = br_rev[i]

                    # Rasterise H/V mask
                    mask = Image.new("L", img.size, 0)
                    draw = ImageDraw.Draw(mask)
                    for gz in range(z_top, z_bot + 1):
                        tx0 = L[gz] - PAD_G
                        tx1 = R[gz] - PAD_G + 1
                        tz0 = gz - PAD_G
                        x0 = int(round(tx0 * 16.0)) + pad_x - total_left
                        x1 = int(round(tx1 * 16.0)) + pad_x - total_left
                        y0 = int(round(tz0 * 16.0 * cos_t)) + pad_top - total_top
                        y1 = int(round((tz0 + 1) * 16.0 * cos_t)) + pad_top - total_top
                        if x1 > x0 and y1 > y0:
                            draw.rectangle((x0, y0, x1, y1), fill=255)
                    img.putalpha(ImageChops.darker(img.getchannel("A"), mask))

            # Mask stray out-of-bounds floor geometry in multi-chunk caves/dungeons
            if not no_mask and not is_ext and not is_pure_ng and walkable_rel_tiles and len(chunks_info) >= 2:
                from PIL import ImageDraw, ImageChops
                PAD_I = 8
                gw = width_chunks * 32 + PAD_I * 2
                gh = height_chunks * 32 + PAD_I * 2
                i_min = [gw] * gh
                i_max = [-1] * gh
                int_tiles = set(walkable_rel_tiles) | set(water_rel_tiles)
                for w_ent in warps:
                    int_tiles.add((int(round(w_ent["tx"] - origin_tx)), int(round(w_ent["tz"] - origin_tz))))
                for ent in in_bounds_entities:
                    int_tiles.add((int(round(ent["tx"] - origin_tx)), int(round(ent["tz"] - origin_tz))))
                rad_i = 5
                for rtx, rtz in int_tiles:
                    x0 = max(0, rtx - rad_i + PAD_I)
                    x1 = min(gw - 1, rtx + rad_i + PAD_I)
                    z0 = max(0, rtz - rad_i + PAD_I)
                    z1 = min(gh - 1, rtz + rad_i + PAD_I)
                    for gz in range(z0, z1 + 1):
                        if x0 < i_min[gz]:
                            i_min[gz] = x0
                        if x1 > i_max[gz]:
                            i_max[gz] = x1
                mask = Image.new("L", img.size, 0)
                draw = ImageDraw.Draw(mask)
                for gz in range(gh):
                    if i_max[gz] < i_min[gz]:
                        continue
                    tx0 = i_min[gz] - PAD_I
                    tx1 = i_max[gz] - PAD_I + 1
                    tz0 = gz - PAD_I
                    x0 = int(round(tx0 * 16.0)) + pad_x - total_left
                    x1 = int(round(tx1 * 16.0)) + pad_x - total_left
                    y0 = int(round(tz0 * 16.0 * cos_t)) + pad_top - total_top - 48
                    y1 = int(round((tz0 + 1) * 16.0 * cos_t)) + pad_top - total_top + 16
                    if x1 > x0 and y1 > y0:
                        draw.rectangle((x0, y0, x1, y1), fill=255)
                img.putalpha(ImageChops.darker(img.getchannel("A"), mask))

            # Trim transparent outer border
            alpha_bbox = img.getchannel("A").getbbox()
            if alpha_bbox:
                al, at, ar, ab = alpha_bbox
                if ar > al and ab > at:
                    img = img.crop((al, at, ar, ab))
                    total_left += al
                    total_top += at

            # Trim small partial-width bottom tabs on rectangular exterior maps
            if is_ext and not is_l_shaped and img.height > 80 and img.width > 80:
                a_ch = img.getchannel("A")
                w_c, h_c = img.size
                # Sample row opacity coverage in the bottom 80px
                max_trim = min(80, h_c // 6)
                trim_y = h_c
                for y_row in range(h_c - 1, h_c - 1 - max_trim, -1):
                    row_bytes = a_ch.crop((0, y_row, w_c, y_row + 1)).tobytes()
                    opaque = sum(1 for v in row_bytes if v >= 128)
                    if opaque >= w_c * 0.92:
                        trim_y = y_row + 1
                        break
                if trim_y < h_c:
                    # Only trim if the row above trim_y is full-width (excludes bridges)
                    above_bytes = a_ch.crop((0, max(0, trim_y - 4), w_c, max(1, trim_y - 3))).tobytes()
                    if sum(1 for v in above_bytes if v >= 128) >= w_c * 0.92:
                        img = img.crop((0, 0, w_c, trim_y))

            # Composite onto black void for PopTracker
            img = finalize_rectangle(img, is_exterior=bool(is_ext))

            # Erase out-of-bounds interior scraps, trim void, and split multi-room interiors
            sub_rooms_meta: list[dict] = []
            if not is_ext:
                w_im, h_im = img.size
                # Downsample 4x for floodfill of non-black islands
                sw, sh = max(1, w_im // 4), max(1, h_im // 4)
                small = img.resize((sw, sh), Image.Resampling.NEAREST).load()
                visited = [[False] * sh for _ in range(sw)]
                # Project warps and NPCs into cropped downsampled coords
                anchor_pts: list[tuple[int, int]] = []
                for w_ent in warps:
                    rtx, rtz = w_ent["tx"] - origin_tx, w_ent["tz"] - origin_tz
                    if 0 <= rtx <= max_rel_tx and 0 <= rtz <= max_rel_tz:
                        ax = (int(round((rtx + 0.5) * 16.0)) + pad_x - total_left) // 4
                        ay = (int(round((rtz + 0.5) * 16.0 * cos_t)) + pad_top - total_top) // 4
                        anchor_pts.append((ax, ay))
                for ent in in_bounds_entities:
                    ax = (ent["screen_x"] - total_left) // 4
                    ay = (ent["screen_y"] - total_top) // 4
                    anchor_pts.append((ax, ay))

                px_full = img.load()
                kept_rooms: list[tuple[int, int, int, int, int, bool]] = []  # (l, t, r, b, area_4x, has_anchor)
                for sy in range(sh):
                    for sx in range(sw):
                        if visited[sx][sy]:
                            continue
                        r, g, b, _ = small[sx, sy]
                        if r < 8 and g < 8 and b < 8:
                            continue
                        comp = []
                        q = deque([(sx, sy)])
                        visited[sx][sy] = True
                        min_ix = max_ix = sx
                        min_iy = max_iy = sy
                        while q:
                            cx, cy = q.popleft()
                            comp.append((cx, cy))
                            if cx < min_ix: min_ix = cx
                            if cx > max_ix: max_ix = cx
                            if cy < min_iy: min_iy = cy
                            if cy > max_iy: max_iy = cy
                            for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                                if 0 <= nx < sw and 0 <= ny < sh and not visited[nx][ny]:
                                    nr, ng, nb, _ = small[nx, ny]
                                    if nr >= 8 or ng >= 8 or nb >= 8:
                                        visited[nx][ny] = True
                                        q.append((nx, ny))
                        # Keep if any warp/NPC sits inside this island's bounding box (with 2-cell tolerance)
                        has_anchor = any(
                            (min_ix - 2) <= ax <= (max_ix + 2) and (min_iy - 2) <= ay <= (max_iy + 2)
                            for ax, ay in anchor_pts
                        )
                        if not has_anchor and anchor_pts and len(comp) < (sw * sh) // 8:
                            for cx, cy in comp:
                                for dy in range(4):
                                    for dx in range(4):
                                        fx, fy = cx * 4 + dx, cy * 4 + dy
                                        if fx < w_im and fy < h_im:
                                            px_full[fx, fy] = (0, 0, 0, 255)
                        elif len(comp) >= 16:
                            kept_rooms.append((
                                max(0, min_ix * 4 - 4),
                                max(0, min_iy * 4 - 4),
                                min(w_im, (max_ix + 1) * 4 + 4),
                                min(h_im, (max_iy + 1) * 4 + 4),
                                len(comp),
                                has_anchor,
                            ))

                # Final black-void trim to union of all kept rooms (eliminates stray 1px scraps like Nimbasa Gym)
                if kept_rooms:
                    tl = min(r[0] for r in kept_rooms)
                    tt = min(r[1] for r in kept_rooms)
                    tr = max(r[2] for r in kept_rooms)
                    tb = max(r[3] for r in kept_rooms)
                    if tr > tl + 16 and tb > tt + 16 and (tl > 0 or tt > 0 or tr < w_im or tb < h_im):
                        img = img.crop((tl, tt, tr, tb))
                        total_left += tl
                        total_top += tt
                        kept_rooms = [
                            (rl - tl, rt - tt, rr - tl, rb - tt, area, ha)
                            for (rl, rt, rr, rb, area, ha) in kept_rooms
                        ]

                # Export individual sub-room PNGs/JSONs when >= 2 anchored rooms are separated by void
                anchored_rooms = [rm for rm in kept_rooms if rm[5] and rm[4] >= 64]
                if len(anchored_rooms) >= 2:
                    # Merge room bboxes within 16px so dark doorways don't split one room
                    merged: list[list[int]] = []
                    for rl, rt, rr, rb, area, _ in sorted(anchored_rooms, key=lambda x: (-x[4], x[1], x[0])):
                        found = False
                        for mb in merged:
                            if rl <= mb[2] + 16 and rr >= mb[0] - 16 and rt <= mb[3] + 16 and rb >= mb[1] - 16:
                                mb[0] = min(mb[0], rl)
                                mb[1] = min(mb[1], rt)
                                mb[2] = max(mb[2], rr)
                                mb[3] = max(mb[3], rb)
                                mb[4] += area
                                found = True
                                break
                        if not found:
                            merged.append([rl, rt, rr, rb, area])
                    if len(merged) >= 2:
                        # Sort: largest room first (main hall), then top-to-bottom, left-to-right
                        max_area = max(mb[4] for mb in merged)
                        merged.sort(key=lambda mb: (-mb[4] if mb[4] >= max_area * 0.5 else 0, mb[1] // 64, mb[0]))
                        base_stem = (
                            f"zone_{zone_id}{state_sfx}"
                            if single_variant
                            else f"zone_{zone_id}{state_sfx}_{season_lower}"
                        )
                        for r_idx, (rl, rt, rr, rb, _area) in enumerate(merged):
                            r_img = img.crop((rl, rt, rr, rb))
                            r_png = maps_dir / f"{base_stem}_room_{r_idx}.png"
                            r_json = pop_dir / f"{base_stem}_room_{r_idx}.json"
                            r_img.save(r_png)
                            r_chks = []
                            for chk in poptracker_checks:
                                cx_local = chk["x"] - total_left
                                cy_local = chk["y"] - total_top
                                if rl <= cx_local <= rr and rt <= cy_local <= rb:
                                    r_chk = dict(chk)
                                    r_chk["x"] = cx_local - rl
                                    r_chk["y"] = cy_local - rt
                                    r_chks.append(r_chk)
                            r_json.write_text(json.dumps(r_chks, indent=2), encoding="utf-8")
                            r_warps: list[int] = []
                            for w_ent in warps:
                                rtx, rtz = w_ent["tx"] - origin_tx, w_ent["tz"] - origin_tz
                                if 0 <= rtx <= max_rel_tx and 0 <= rtz <= max_rel_tz:
                                    wx_local = int(round((rtx + 0.5) * 16.0)) + pad_x - total_left
                                    wy_local = int(round((rtz + 0.5) * 16.0 * cos_t)) + pad_top - total_top
                                    if rl - 16 <= wx_local <= rr + 16 and rt - 16 <= wy_local <= rb + 16:
                                        wid = w_ent.get("warp_id")
                                        if wid is not None:
                                            r_warps.append(int(wid))
                            min_tx = origin_tx + int(math.floor((rl + total_left - pad_x) / 16.0))
                            max_tx = origin_tx + int(math.ceil((rr + total_left - pad_x) / 16.0))
                            min_tz = origin_tz + int(math.floor((rt + total_top - pad_top) / (16.0 * cos_t)))
                            max_tz = origin_tz + int(math.ceil((rb + total_top - pad_top) / (16.0 * cos_t)))
                            sub_rooms_meta.append({
                                "room_index": r_idx,
                                "map_key": r_png.stem,
                                "map_image": f"images/maps/{r_png.name}",
                                "checks_file": f"poptracker_checks/{r_json.name}",
                                "width": r_img.width,
                                "height": r_img.height,
                                "checks_count": len(r_chks),
                                "warp_ids": sorted(set(r_warps)),
                                "tile_bounds": [min_tx, min_tz, max_tx, max_tz],
                            })

            img.save(out_png)
            res_x, res_y = img.size

            for check in poptracker_checks:
                check["x"] -= total_left
                check["y"] -= total_top

        out_checks_json.write_text(json.dumps(poptracker_checks, indent=2), encoding="utf-8")
        if not single_variant and season_lower == "spring":
            out_default_checks_json.write_text(json.dumps(poptracker_checks, indent=2), encoding="utf-8")
            if out_png.exists():
                shutil.copy2(out_png, out_default_png)

        variant_label = "all" if single_variant else ",".join(shared_seasons or [season_lower])
        print(
            f"[{zone_id:3d}] {zone_meta['name']} [{variant_label}]: "
            f"{out_png.name} ({res_x}x{res_y}), {len(entities)} NPCs, {len(poptracker_checks)} checks"
        )
        res_dict = {
            "zone_id": zone_id,
            "name": zone_meta["name"],
            "state": state_variant or "",
            "season": "all" if single_variant else season_lower,
            "covers_seasons": shared_seasons or [season_lower],
            "map_key": out_png.stem,
            "map_image": str(out_png.relative_to(out_dir)),
            "checks_file": str(out_checks_json.relative_to(out_dir)),
            "width": res_x,
            "height": res_y,
            "npcs_count": len(entities),
            "checks_count": len(poptracker_checks),
        }
        if sub_rooms_meta:
            res_dict["sub_rooms"] = sub_rooms_meta
        return res_dict

    finally:
        if not keep_temp:
            temp_dir_obj.cleanup()
        else:
            if hasattr(temp_dir_obj, "_finalizer"):
                temp_dir_obj._finalizer.detach()
            print(f"Kept temp directory at: {temp_dir}")


def export_zone_checks_only(
    zone_id: int,
    zone_meta: dict,
    rom_data: dict,
    replace_entries: list[dict],
    is_white2: bool,
    out_dir: Path,
    season: str = "spring",
    shared_seasons: list[str] | None = None,
    single_variant: bool = False,
) -> dict | None:
    # ROM check exporter (no Blender): projects ROM checks onto an already-rendered PNG
    season_lower = season.lower()
    maps_dir = out_dir / "images" / "maps"
    checks_dir = out_dir / "poptracker_checks"
    checks_dir.mkdir(parents=True, exist_ok=True)

    stem = f"zone_{zone_id}" if single_variant else f"zone_{zone_id}_{season_lower}"
    out_png = maps_dir / f"{stem}.png"
    out_checks_json = checks_dir / f"{stem}.json"
    out_default_checks_json = checks_dir / f"zone_{zone_id}.json"

    if not out_png.exists():
        return None

    with Image.open(out_png) as im:
        res_x, res_y = im.size

    chunks = zone_meta.get("chunks", [])
    if chunks and "abs_col" in chunks[0]:
        origin_tx = min(c["abs_col"] for c in chunks) * 32
        origin_tz = min(c["abs_row"] for c in chunks) * 32
        max_rel_tx = (max(c["abs_col"] for c in chunks) - min(c["abs_col"] for c in chunks) + 1) * 32
        max_rel_tz = (max(c["abs_row"] for c in chunks) - min(c["abs_row"] for c in chunks) + 1) * 32
    elif chunks:
        origin_tx = min(c.get("rel_col", 0) for c in chunks) * 32
        origin_tz = min(c.get("rel_row", 0) for c in chunks) * 32
        max_rel_tx = (max(c.get("rel_col", 0) for c in chunks) - min(c.get("rel_col", 0) for c in chunks) + 1) * 32
        max_rel_tz = (max(c.get("rel_row", 0) for c in chunks) - min(c.get("rel_row", 0) for c in chunks) + 1) * 32
    else:
        origin_tx = origin_tz = 0
        max_rel_tx = max_rel_tz = 32

    tilt_rad = math.radians(0.0 if zone_id in (28, 29, 34) else 36.0)
    cos_t = math.cos(tilt_rad)
    sin_t = math.sin(tilt_rad)

    ev_file_id = zone_meta.get("event_file_id")
    scr_id = zone_meta.get("script_id")
    ev_bytes = rom_data["a126"].files[ev_file_id] if (ev_file_id is not None and ev_file_id < len(rom_data["a126"].files)) else b""
    scr_bytes = rom_data["a056"].files[scr_id] if (scr_id is not None and scr_id < len(rom_data["a056"].files)) else b""

    entities, hidden_items, warps = parse_zone_events(
        ev_bytes,
        rom_data["a047"],
        rom_data["a048"],
        None,
        zone_id=zone_id,
        season=season_lower,
        script_bytes=scr_bytes,
        rail_narc=rom_data["a078"],
    )

    # Calibrate (off_x, off_y) from existing zone JSON if available
    off_x = off_y = None
    if out_checks_json.exists():
        try:
            prev = json.loads(out_checks_json.read_text(encoding="utf-8"))
            for c in prev:
                if "x" in c and "y" in c and "tile_x" in c and "tile_z" in c:
                    rtx = float(c["tile_x"]) - origin_tx
                    rtz = float(c["tile_z"]) - origin_tz
                    off_x = float(c["x"]) - round((rtx + 0.5) * 16.0)
                    off_y = float(c["y"]) - round((rtz + 0.5) * 16.0 * cos_t)
                    break
        except Exception:
            pass

    # Fallback calibration: center playable entity/warp tile bounds inside (res_x, res_y)
    pts = [
        (e["tx"] - origin_tx, e["tz"] - origin_tz)
        for e in entities
        if 0 <= e["tx"] - origin_tx <= max_rel_tx and 0 <= e["tz"] - origin_tz <= max_rel_tz
    ] + [
        (w["tx"] - origin_tx, w["tz"] - origin_tz)
        for w in warps
        if 0 <= w["tx"] - origin_tx <= max_rel_tx and 0 <= w["tz"] - origin_tz <= max_rel_tz
    ]
    if off_x is None and pts:
        cx_t = (min(p[0] for p in pts) + max(p[0] for p in pts)) * 0.5
        cz_t = (min(p[1] for p in pts) + max(p[1] for p in pts)) * 0.5
        off_x = res_x * 0.5 - (cx_t + 0.5) * 16.0
        off_y = res_y * 0.5 - (cz_t + 0.5) * 16.0 * cos_t
    elif off_x is None:
        off_x = res_x * 0.5 - (max_rel_tx * 0.5) * 16.0
        off_y = res_y * 0.5 - (max_rel_tz * 0.5) * 16.0 * cos_t

    def to_px(tx: float, tz: float, elev: float) -> tuple[int, int]:
        rtx = tx - origin_tx
        rtz = tz - origin_tz
        px = int(round((rtx + 0.5) * 16.0 + off_x))
        py = int(round((rtz + 0.5) * 16.0 * cos_t - elev * sin_t + off_y))
        return max(4, min(res_x - 5, px)), max(4, min(res_y - 5, py))

    poptracker_checks = []
    is_rail_zone = zone_id in ZONE_RAIL_FILE
    for ent in entities:
        if ent.get("is_3d_bmd"):
            continue
        rtx = ent["tx"] - origin_tx
        rtz = ent["tz"] - origin_tz
        if not is_rail_zone and not (0 <= rtx <= max_rel_tx and 0 <= rtz <= max_rel_tz):
            continue
        if ent["role"] in ("item", "badge", "gift_npc", "trainer"):
            px, py = to_px(ent["tx"], ent["tz"], ent["elevation"])
            tids = ent.get("trainer_ids", [])
            sflags = ent.get("script_flags", [])
            chk_flag = ent["flag"]
            if ent["role"] == "trainer" and tids:
                chk_flag = 1520 + tids[0]
            elif ent["role"] in ("gift_npc", "badge") and sflags:
                chk_flag = sflags[0]
            poptracker_checks.append({
                "role": ent["role"],
                "name": f"{ent['role']} (Script {ent['script_id']} Flag {chk_flag})",
                "x": px,
                "y": py,
                "tile_x": ent["tx"],
                "tile_z": ent["tz"],
                "model": ent["model"],
                "script_id": ent["script_id"],
                "flag": chk_flag,
                "npc_flag": ent["flag"],
                "trainer_ids": tids,
                "script_flags": sflags,
            })

    for hi in hidden_items:
        px, py = to_px(hi["tx"], hi["tz"], hi["elevation"])
        hi_role = hi.get("role", "hidden_item")
        hi_flag = hi.get("flag", 0)
        poptracker_checks.append({
            "role": hi_role,
            "name": f"{hi_role} (Script {hi['script_id']} Flag {hi_flag})",
            "x": px,
            "y": py,
            "tile_x": hi["tx"],
            "tile_z": hi["tz"],
            "script_id": hi["script_id"],
            "flag": hi_flag,
            "trainer_ids": hi.get("trainer_ids", []),
            "script_flags": hi.get("script_flags", []),
        })

    out_checks_json.write_text(json.dumps(poptracker_checks, indent=2), encoding="utf-8")
    if not single_variant and season_lower == "spring":
        out_default_checks_json.write_text(json.dumps(poptracker_checks, indent=2), encoding="utf-8")

    return {
        "zone_id": zone_id,
        "name": zone_meta["name"],
        "season": "all" if single_variant else season_lower,
        "seasons_covered": shared_seasons or [season_lower],
        "image": f"images/maps/{out_png.name}",
        "checks": f"poptracker_checks/{out_checks_json.name}",
        "width": res_x,
        "height": res_y,
        "check_count": len(poptracker_checks),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Dynamic 3D B2W2 Map Renderer & PopTracker Check Generator with strict bounds, auto-seasonal variants, and relevant NPC filtering."
    )
    parser.add_argument("--rom", "-r", required=True, help="Path to Pokemon B2W2 .nds ROM")
    parser.add_argument("--zone", "-z", type=int, help="Single Zone ID to export")
    parser.add_argument("--batch", help="Comma-separated Zone IDs to render (e.g. 427,456,457)")
    parser.add_argument("--all", action="store_true", help="Batch render all catalogued zones")
    parser.add_argument("--list", action="store_true", help="List all catalogued zones and exit")
    parser.add_argument(
        "--season", "-s",
        choices=["spring", "summer", "autumn", "winter", "all"],
        default="all",
        help="Season variant to render: spring, summer, autumn, winter, or all (auto-deduplicated; default: all)",
    )
    parser.add_argument("--out", "-o", default="output_map", help="Output directory (default: output_map)")
    parser.add_argument("--blender", "-b", help="Path to blender.exe")
    parser.add_argument("--keep-temp", action="store_true", help="Keep intermediate Blender & glTF files")
    parser.add_argument("--no-npcs", action="store_true", help="Omit NPCs, rendering only terrain, buildings, and item balls")
    parser.add_argument("--no-mask", action="store_true", help="Skip L-shaped exterior masking (render plain full rectangle)")
    parser.add_argument("--pitch", type=float, default=None, help="Override camera pitch in degrees (default: 36, or 0 for Castelia)")
    parser.add_argument("--workers", "-w", type=int, default=4, help="Parallel Blender worker processes (default: 4)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip zones whose output PNG already exists")
    parser.add_argument("--checks-only", action="store_true", help="Re-export PopTracker check JSONs from the ROM without re-rendering PNGs")
    args = parser.parse_args()

    rom_path = Path(args.rom).resolve()
    if not rom_path.exists():
        print(f"Error: ROM not found at {rom_path}")
        sys.exit(1)

    print(f"Loading ROM archives: {rom_path.name}...")
    rom = ndspy.rom.NintendoDSRom.fromFile(str(rom_path))
    is_w2 = is_white2_rom(rom)
    print(f"Detected version: {'White 2' if is_w2 else 'Black 2'}")

    # Always build catalog fresh from the loaded ROM so B2/W2 never collide on a stale cache
    catalog = build_zone_catalog(rom_path, rom=rom)

    if args.list:
        print(f"Catalogue contains {len(catalog)} renderable zones:")
        for zid, meta in sorted(catalog.items(), key=lambda x: int(x[0])):
            seas = "seasonal" if meta["has_seasonal_area"] else "static"
            print(f"  Zone {int(zid):3d}: {meta['name']} ({meta['width_chunks']}x{meta['height_chunks']} chunks, mat {meta['matrix_id']}, {seas})")
        return

    zones_to_render = []
    if args.zone is not None:
        zones_to_render.append(args.zone)
    elif args.batch:
        zones_to_render.extend([int(x.strip()) for x in args.batch.split(",") if x.strip()])
    elif args.all:
        zones_to_render.extend(sorted(int(k) for k in catalog.keys()))
    else:
        zones_to_render.append(457)

    blender_exe = None
    apicula_exe = SCRIPT_DIR / "bin" / "apicula.exe"
    if not args.checks_only:
        blender_exe = Path(args.blender) if args.blender else find_blender()
        if not blender_exe or not blender_exe.exists():
            print("Error: Could not locate blender.exe. Please install Blender 4.2+ or specify --blender.")
            sys.exit(1)
        if not apicula_exe.exists():
            print(f"Error: apicula.exe not found at {apicula_exe}.")
            sys.exit(1)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rom_data = {
        "a008": ndspy.narc.NARC(rom.getFileByName("a/0/0/8")),
        "a009": ndspy.narc.NARC(rom.getFileByName("a/0/0/9")),
        "a010": rom.getFileByName("a/0/1/0"),
        "a012": ndspy.narc.NARC(rom.getFileByName("a/0/1/2")),
        "a013": rom.getFileByName("a/0/1/3"),
        "a014": ndspy.narc.NARC(rom.getFileByName("a/0/1/4")),
        "a047": ndspy.narc.NARC(rom.getFileByName("a/0/4/7")),
        "a048": ndspy.narc.NARC(rom.getFileByName("a/0/4/8")),
        "a056": ndspy.narc.NARC(rom.getFileByName("a/0/5/6")),
        "a060": ndspy.narc.NARC(rom.getFileByName("a/0/6/0")),
        "a074": ndspy.narc.NARC(rom.getFileByName("a/0/7/4")),
        "a078": ndspy.narc.NARC(rom.getFileByName("a/0/7/8")),
        "a081": ndspy.narc.NARC(rom.getFileByName("a/0/8/1")),
        "a126": ndspy.narc.NARC(rom.getFileByName("a/1/2/6")),
        "a138": ndspy.narc.NARC(rom.getFileByName("a/1/3/8")),
        "a174": ndspy.narc.NARC(rom.getFileByName("a/1/7/4")),
        "a175": ndspy.narc.NARC(rom.getFileByName("a/1/7/5")),
        "a225": ndspy.narc.NARC(rom.getFileByName("a/2/2/5")),
        "a226": ndspy.narc.NARC(rom.getFileByName("a/2/2/6")),
        "a284": ndspy.narc.NARC(rom.getFileByName("a/2/8/4")),
        "a286": ndspy.narc.NARC(rom.getFileByName("a/2/8/6")),
        "a292": ndspy.narc.NARC(rom.getFileByName("a/2/9/2")),
    }
    replace_entries = parse_map_replace_entries(rom_data["a010"])
    requested_seasons = list(SEASON_NAMES) if args.season == "all" else [args.season]

    jobs = []
    maps_dir = out_dir / "images" / "maps"
    for zid in zones_to_render:
        szid = str(zid)
        if szid not in catalog:
            print(f"Warning: Zone {zid} not found in catalog, skipping.")
            continue
        distinct = compute_distinct_seasons(zid, catalog[szid], rom_data, replace_entries, is_w2, requested_seasons)
        single_variant = (args.season == "all" and len(distinct) == 1)
        state_variants = (
            [None, "frozen"] if zid == 120
            else (["pwt", "postgame"] if zid == 552 else [None])
        )
        for sv in state_variants:
            sv_sfx = f"_{sv}" if sv else ""
            for canonical_s, covered in distinct:
                expected_png = maps_dir / (f"zone_{zid}{sv_sfx}.png" if single_variant else f"zone_{zid}{sv_sfx}_{canonical_s}.png")
                if args.skip_existing and expected_png.exists():
                    continue
                jobs.append((zid, catalog[szid], canonical_s, covered, single_variant, sv))

    summary = []
    all_reviews = []
    failed = []
    workers = max(1, int(args.workers))
    print(f"Rendering {len(jobs)} map variant(s) across {len(zones_to_render)} zone(s) with {workers} worker(s) (season mode: {args.season})...")

    import time
    t_start = time.perf_counter()

    asset_cache: SharedAssetCache | None = None
    blender_pool: BlenderWorkerPool | None = None
    if not args.checks_only and jobs:
        asset_cache = SharedAssetCache(out_dir / ".render_cache")
        pool_size = min(workers, len(jobs))
        print(f"Starting {pool_size} persistent Blender worker(s)...")
        blender_pool = BlenderWorkerPool(blender_exe, SCRIPT_DIR / "blender_render_map.py", size=pool_size)

    def _run_job(job):
        zid, meta, canonical_s, covered, single_variant, state_variant = job
        try:
            if args.checks_only:
                if state_variant is not None:
                    return None
                return export_zone_checks_only(
                    zid,
                    meta,
                    rom_data,
                    replace_entries,
                    is_w2,
                    out_dir,
                    season=canonical_s,
                    shared_seasons=covered,
                    single_variant=single_variant,
                )
            return render_zone(
                zid,
                meta,
                rom_data,
                replace_entries,
                is_w2,
                out_dir,
                blender_exe,
                apicula_exe,
                args.keep_temp,
                args.no_npcs,
                season=canonical_s,
                shared_seasons=covered,
                single_variant=single_variant,
                pitch_override=args.pitch,
                no_mask=args.no_mask,
                asset_cache=asset_cache,
                blender_pool=blender_pool,
                state_variant=state_variant,
            )
        except Exception as exc:
            print(f"ERROR Zone {zid} ({canonical_s}): {exc}")
            failed.append({"zone_id": zid, "season": canonical_s, "error": str(exc)})
            return None

    try:
        if workers == 1 or len(jobs) <= 1:
            results = [_run_job(j) for j in jobs]
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_run_job, jobs))
    finally:
        if blender_pool is not None:
            blender_pool.close()

    elapsed = time.perf_counter() - t_start
    for res in results:
        if res:
            summary.append(res)

    (out_dir / "poptracker_checks" / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    try:
        from build_bounce_map import build_bounce_map
        bounce_data = build_bounce_map(out_dir, rom_path)
        (out_dir / "poptracker_checks" / "bounce_map.json").write_text(
            json.dumps(bounce_data, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        print(f"Warning: could not generate bounce_map.json: {exc}")
    if failed:
        (out_dir / "poptracker_checks" / "failed_zones.json").write_text(
            json.dumps(failed, indent=2), encoding="utf-8"
        )
    cache_note = ""
    if asset_cache is not None:
        tot_glb = asset_cache.glb_hits + asset_cache.glb_misses
        pct = (100.0 * asset_cache.glb_hits / tot_glb) if tot_glb else 0.0
        cache_note = f" | GLB cache: {asset_cache.glb_hits}/{tot_glb} hits ({pct:.1f}%)"
    print(f"\nDone in {elapsed:.1f}s. Rendered {len(summary)} map(s), {len(failed)} failed{cache_note} -> {out_dir}")


if __name__ == "__main__":
    main()
