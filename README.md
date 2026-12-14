# B2W2 Map Renderer and PopTracker Location Generator

Toolchain that converts NDS Pokémon Black 2/White 2 binary map chunks and entities into 3D orthographic maps with DS lighting, NPC standing sprites, depth occlusion, and auto-generated PopTracker check coordinates.

---

## Requirements

- Python 3.10+ with dependencies from `requirements.txt`:
  ```bash
  pip install -r requirements.txt
  ```
- Blender 4.2+ (auto-detected on Windows, or pass `--blender /path/to/blender`)
- [apicula](https://github.com/scurest/apicula) — Windows binary is bundled at `bin/apicula.exe`
- A Pokémon Black 2 or White 2 `.nds` ROM

---

## Output Structure

```
output_dir/
├── images/
│   └── maps/
│       ├── zone_427.png
│       ├── zone_456.png
│       └── zone_457.png
└── poptracker_checks/
    ├── bounce_map.json
    ├── index.json
    ├── zone_427.json
    ├── zone_456.json
    └── zone_457.json
```

All intermediate 3D models (`.glb`), raw texture sheets (`.nsbtx`), unpacked sprite frames, and Blender scene configs are processed in a temporary scratch space and deleted upon completion (unless `--keep-temp` is specified).

---

## Features

- Dynamic ROM loading: supports all 614 zones in B2W2 (overworld Matrix 0 or interior/dungeon matrices).
- Seasonal support: substitutes seasonal chunks and area palette sheets for `spring`, `summer`, `autumn`, or `winter` (or `all`, auto-deduplicated).
- Batch processing:
  - Single zone: `--zone 456`
  - Batch of zones: `--batch 427,439,445,448,456`
  - Export all catalogued zones: `--all`
  - List available zones: `--list`

---

## Usage

### Single zone
```bash
py export_map.py --rom PokemonBlack2.nds --zone 448 --season spring --out poptracker_pack
```

### Batch export w/ seasons
```bash
py export_map.py --rom PokemonBlack2.nds --batch 427,439,445,448,456 --season all --out poptracker_pack
```

### Export all renderable zones
```bash
py export_map.py --rom PokemonBlack2.nds --all --out poptracker_pack
```

### List all catalogued zones
```bash
py export_map.py --rom PokemonBlack2.nds --list
```

### Rebuild bounce map only
`export_map.py` generates `poptracker_checks/bounce_map.json` automatically (mapping Archipelago bounce packets to exported PNGs, seasons, states, and multi-room warps). To regenerate it without re-running Blender:
```bash
py build_bounce_map.py --out-dir output_b2 --rom PokemonBlack2.nds
```

### Black 2 vs White 2
All map/event NARCs are identical between Black 2 and White 2 and version-exclusive areas have separate zone IDs so `--all` on either ROM exports all of them.

Only 18 zones differ when rendered from White 2 vs Black 2 (Route 4, Opelucid City and its interiors, Mistralton City, Driftveil City 7, and Plasma Frigate Engine Room). After running `--all` on Black 2, you only need to batch-export those 18 from White 2:
```bash
py export_map.py --rom PokemonWhite2.nds --batch 105,107,120,123,124,125,126,127,128,129,130,134,135,291,293,326,564,601 --out output_w2
```

### CLI Arguments
| Argument | Flag | Default | Description |
|---|---|---|---|
| `--rom` | `-r` | Required | Path to clean or patched B2W2 `.nds` ROM |
| `--zone` | `-z` | `None` | Single zone ID to export |
| `--batch` | | `None` | Comma-separated list of zone IDs (e.g. `427,456,457`) |
| `--all` | | `False` | Batch export all catalogued 3D zones in the game |
| `--list` | | `False` | List all catalogued zones with chunk counts and exit |
| `--season` | `-s` | `all` | Season to render (`spring`, `summer`, `autumn`, `winter`, or `all`, auto-deduplicated) |
| `--out` | `-o` | `output_map` | Output directory |
| `--blender` | `-b` | Auto | Path to `blender.exe` (auto-detected if omitted) |
| `--workers` | `-w` | `4` | Parallel Blender worker processes |
| `--pitch` | | Auto | Override camera pitch in degrees (`36` default, `0` for Castelia) |
| `--no-npcs` | | `False` | Omit NPCs, rendering only terrain, buildings, and item balls |
| `--no-mask` | | `False` | Skip L-shaped exterior masking (render plain full rectangle) |
| `--skip-existing` | | `False` | Skip zones whose output PNG already exists |
| `--checks-only` | | `False` | Re-export PopTracker check JSONs from the ROM without re-rendering PNGs |
| `--keep-temp` | | `False` | Keep intermediate `.glb`, `.nsbtx`, and Blender files |
