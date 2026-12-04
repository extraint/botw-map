#!/usr/bin/env python3
"""Trace coarse terrain + region masks from a colour-coded BOTW biome map.

Usage: python3 generator/trace_masks.py <source_image> [--out data] [--debug DIR]

The source image is NOT stored in the repo (reference only). Outputs are our own
derived masks, one pixel per source pixel:

  data/masks/terrain.png    palette PNG, index = TERRAIN order below
  data/masks/land.png       255 = playable land, 0 = sea / outside
  data/masks/region_ids.png palette PNG, index = REGIONS order (0 = none)
  data/regions.json         region + terrain metadata, seeds, source size
"""
import argparse
import json
import os
import sys
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

# name: (reference colour sampled from the source map, debug display colour)
TERRAIN = {
    "sea":      ((67, 108, 175),  (40, 80, 200)),
    "outside":  ((102, 119, 94),  (60, 60, 60)),
    "sand":     ((224, 224, 190), (235, 215, 150)),
    "grass":    ((122, 184, 83),  (90, 200, 70)),
    "forest":   ((51, 89, 45),    (20, 100, 30)),
    "rock":     ((131, 155, 136), (130, 130, 130)),
    "orange":   ((191, 151, 83),  (220, 150, 60)),
    "brown":    ((90, 67, 25),    (110, 70, 30)),
    "brown2":   ((140, 110, 56),  (150, 110, 50)),
    "snow":     ((222, 241, 239), (255, 255, 255)),
    "palerock": ((177, 200, 184), (190, 210, 215)),
    "yellowgr": ((177, 192, 136), (180, 200, 110)),
}
T_NAMES = list(TERRAIN)
T_REF = np.array([TERRAIN[n][0] for n in T_NAMES], float)
T_DISP = np.array([TERRAIN[n][1] for n in T_NAMES], np.uint8)

# Playable-area frame (source px, x,y). Anything outside is not land.
FRAME = [(55, 45), (150, 45), (190, 52), (250, 50), (420, 50), (445, 75),
         (450, 200), (447, 300), (240, 400), (0, 400), (0, 285), (10, 200),
         (40, 190), (60, 150)]

# Region seeds in source px. weight > 1 grows a region (weighted nearest seed).
REGIONS = [
    # name,               x,   y,  weight
    ("hebra",           115, 100, 1.15),
    ("great_hyrule_forest", 260, 108, 0.75),
    ("eldin",           345, 100, 1.05),
    ("akkala",          420, 135, 0.8),
    ("lanayru",         365, 205, 0.95),
    ("necluda",         405, 285, 0.8),
    ("faron",           300, 320, 0.85),
    ("hyrule_field",    250, 235, 1.1),
    ("hyrule_ridge",    135, 170, 0.85),
    ("gerudo_highlands", 85, 235, 0.9),
    ("gerudo_desert",    85, 350, 1.1),
]
R_NAMES = ["none"] + [r[0] for r in REGIONS]

R_COLORS = [(0, 0, 0), (230, 25, 75), (60, 180, 75), (245, 130, 48), (0, 130, 200),
            (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60),
            (250, 190, 212), (0, 128, 128), (170, 110, 40)]


def classify(rgb):
    d = ((rgb[:, :, None, :].astype(float) - T_REF[None, None]) ** 2).sum(-1)
    return d.argmin(-1)


def mode_filter(lab, r, n):
    h, w = lab.shape
    pad = np.pad(lab, r, mode="edge")
    cnt = np.zeros((n, h, w), np.int32)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            win = pad[dy:dy + h, dx:dx + w]
            for i in range(n):
                cnt[i] += win == i
    return cnt.argmax(0)


def flood_from_border(mask):
    """Pixels of `mask` that are 4-connected to the image border."""
    h, w = mask.shape
    seen = np.zeros_like(mask, bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if mask[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if mask[y, x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    return seen


def polygon_mask(size, pts):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return np.array(m) > 0


def trace(src):
    rgb = np.array(Image.open(src).convert("RGB"))
    h, w = rgb.shape[:2]
    terrain = mode_filter(classify(rgb), 2, len(T_NAMES))

    sea = terrain == T_NAMES.index("sea")
    outside = terrain == T_NAMES.index("outside")
    # open water / dark void connected to the image edge is not land
    ext = flood_from_border(sea) | flood_from_border(outside)
    frame = polygon_mask((w, h), FRAME)
    land = frame & ~ext

    # weighted nearest seed -> region id (1-based)
    yy, xx = np.mgrid[0:h, 0:w]
    best = np.full((h, w), np.inf)
    rid = np.zeros((h, w), np.uint8)
    for i, (_, sx, sy, wt) in enumerate(REGIONS, start=1):
        d = np.hypot(xx - sx, yy - sy) / wt
        upd = d < best
        best[upd] = d[upd]
        rid[upd] = i
    rid[~land] = 0
    return rgb, terrain, land, rid


def save_palette_png(arr, colors, path):
    im = Image.fromarray(arr.astype(np.uint8), "P")
    pal = [c for col in colors for c in col]
    im.putpalette(pal + [0] * (768 - len(pal)))
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--out", default="data")
    ap.add_argument("--debug", default=None, help="write overlay PNGs here")
    args = ap.parse_args()

    rgb, terrain, land, rid = trace(args.source)
    h, w = land.shape
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    save_palette_png(terrain, [tuple(c) for c in T_DISP], os.path.join(args.out, "masks", "terrain.png"))
    Image.fromarray((land * 255).astype(np.uint8)).save(os.path.join(args.out, "masks", "land.png"))
    save_palette_png(rid, R_COLORS, os.path.join(args.out, "masks", "region_ids.png"))

    stats = {}
    for i, name in enumerate(R_NAMES):
        if i == 0:
            continue
        m = rid == i
        stats[name] = {"pixels": int(m.sum()),
                       "terrain_pixels": {T_NAMES[t]: int(((terrain == t) & m).sum())
                                          for t in range(len(T_NAMES)) if ((terrain == t) & m).any()}}
    meta = {
        "source_size_px": [w, h],
        "note": "Masks traced from a reference map; scale (blocks per px) is still undecided.",
        "terrain_classes": T_NAMES,
        "region_ids": R_NAMES,
        "region_seeds": {r[0]: {"x": r[1], "y": r[2], "weight": r[3]} for r in REGIONS},
        "land_pixels": int(land.sum()),
        "regions": stats,
    }
    with open(os.path.join(args.out, "regions.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if args.debug:
        os.makedirs(args.debug, exist_ok=True)
        S = 2
        base = Image.fromarray(T_DISP[terrain]).resize((w * S, h * S), Image.NEAREST)
        reg = np.array(R_COLORS, np.uint8)[rid]
        ov = Image.blend(base, Image.fromarray(reg).resize((w * S, h * S), Image.NEAREST), 0.45)
        d = ImageDraw.Draw(ov)
        for name, sx, sy, _ in REGIONS:
            d.text((sx * S - 30, sy * S), name, fill=(255, 255, 0))
        ov.save(os.path.join(args.debug, "regions_overlay.png"))
        Image.fromarray((land * 255).astype(np.uint8)).resize((w * S, h * S)).save(
            os.path.join(args.debug, "land.png"))
    print(f"land px: {int(land.sum())} / {w*h}", file=sys.stderr)
    for k, v in stats.items():
        print(f"  {k:20s} {v['pixels']}", file=sys.stderr)


if __name__ == "__main__":
    main()
