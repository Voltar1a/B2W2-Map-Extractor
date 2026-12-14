import json
import struct
from pathlib import Path
import ndspy.rom
import ndspy.narc

from extract_map_data import extract_matrix_zone_chunks

# 48-byte ZoneHeader struct
HEADER = struct.Struct("<BBHHHHH4HHHHHHHHHiii")


def area_has_seasons(area_id: int) -> bool:
    # AreaData_HasSeasons()
    return 2 <= area_id < 0x11A


def is_white2_rom(rom: ndspy.rom.NintendoDSRom) -> bool:
    # Returns True for White 2 (IRD*), False for Black 2 (IRE*)
    code = getattr(rom, "idCode", b"") or b""
    if isinstance(code, str):
        code = code.encode("ascii", errors="ignore")
    return code[:3] == b"IRD"


def build_zone_catalog(rom_path: Path, rom: ndspy.rom.NintendoDSRom | None = None) -> dict:
    if rom is None:
        rom = ndspy.rom.NintendoDSRom.fromFile(str(rom_path))
    zones_narc = ndspy.narc.NARC(rom.getFileByName("a/0/1/2"))
    matrices_narc = ndspy.narc.NARC(rom.getFileByName("a/0/0/9"))

    data = zones_narc.files[0]
    num_zones = len(data) // 48

    # Pre-index Matrix 0 cells by zone_id for speed
    m0 = matrices_narc.files[0]
    m0_fmt, _, m0_w, m0_h = struct.unpack_from("<HHHH", m0, 0)
    m0_maps = struct.unpack_from(f"<{m0_w * m0_h}I", m0, 8)
    m0_zones = struct.unpack_from(f"<{m0_w * m0_h}I", m0, 8 + 4 * m0_w * m0_h)
    m0_zone_cells: dict[int, list[dict]] = {}
    for r in range(m0_h):
        for c in range(m0_w):
            idx = r * m0_w + c
            map_id = m0_maps[idx]
            if map_id != 0xFFFFFFFF:
                m0_zone_cells.setdefault(m0_zones[idx], []).append(
                    {"col": c, "row": r, "chunk_id": map_id}
                )

    zone_names = {}
    names_cand = Path(__file__).resolve().parent / "zones.json"
    if names_cand.exists():
        zone_names = json.loads(names_cand.read_text(encoding="utf-8"))

    catalog = {}
    for zid in range(num_zones):
        hdr = data[zid * 48 : (zid + 1) * 48]
        (map_type, npc_cache, area, matrix, scripts, init_scripts, text, *rest) = HEADER.unpack(hdr)
        bgm, (encounters, entities, parent, place, env, flags, cam_bound, icon, fly_x, fly_y, fly_z) = (
            rest[:4],
            rest[4:],
        )

        name = zone_names.get(str(zid), f"Zone {zid}")
        chunks = []

        if matrix == 0 and zid in m0_zone_cells:
            raw_cells = m0_zone_cells[zid]
            min_col = min(c["col"] for c in raw_cells)
            min_row = min(c["row"] for c in raw_cells)
            chunks = [
                {
                    "rel_col": cell["col"] - min_col,
                    "rel_row": cell["row"] - min_row,
                    "abs_col": cell["col"],
                    "abs_row": cell["row"],
                    "chunk_id": cell["chunk_id"],
                }
                for cell in raw_cells
            ]
        elif 0 < matrix < len(matrices_narc.files):
            chunks = extract_matrix_zone_chunks(matrices_narc.files[matrix], zid)

        if not chunks:
            continue

        width = max(c["rel_col"] for c in chunks) + 1
        height = max(c["rel_row"] for c in chunks) + 1

        catalog[str(zid)] = {
            "zone_id": zid,
            "name": name,
            "matrix_id": matrix,
            "area_id": area,
            "has_seasonal_area": area_has_seasons(area),
            "event_file_id": entities,
            "script_id": scripts,
            "init_script_id": init_scripts,
            "text_bank_id": text,
            "place_id": place & 0x3FF,
            "cam_bound_id": cam_bound,
            "width_chunks": width,
            "height_chunks": height,
            "chunks": chunks,
        }

    return catalog


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Catalogue all 3D zones and maps from B2W2 ROM.")
    parser.add_argument("--rom", "-r", required=True, help="Path to Pokemon B2W2 ROM")
    default_out = Path(__file__).resolve().parent / "zone_catalog.json"
    parser.add_argument("--out", "-o", default=str(default_out), help="Path to output JSON catalog")
    args = parser.parse_args()

    cat = build_zone_catalog(Path(args.rom))
    out_path = Path(args.out)
    out_path.write_text(json.dumps(cat, indent=2), encoding="utf-8")
    print(f"Catalogued {len(cat)} renderable zones to {out_path}.")
