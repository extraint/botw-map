#!/usr/bin/env python3
"""Validate landmark positions against the traced masks and render a check image.

Usage: python3 generator/landmarks.py [--data data] [--base <source_image>] [--debug OUT.png]
Prints each landmark's region and terrain and warns when one is not on land.
"""
import argparse, json, os
import numpy as np
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--base", default=None, help="optional image to draw on (reference only)")
    ap.add_argument("--debug", default=None)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.data, "regions.json")))
    lm = json.load(open(os.path.join(a.data, "landmarks.json")))["landmarks"]
    tmpl = json.load(open(os.path.join(a.data, "placeholders.json")))["templates"]
    land = np.array(Image.open(os.path.join(a.data, "masks/land.png"))) > 0
    rid = np.array(Image.open(os.path.join(a.data, "masks/region_ids.png")))
    ter = np.array(Image.open(os.path.join(a.data, "masks/terrain.png")))
    bad = 0
    for l in lm:
        x, y = l["x"], l["y"]
        ok = bool(land[y, x])
        reg = meta["region_ids"][int(rid[y, x])]
        t = meta["terrain_classes"][int(ter[y, x])]
        if l["template"] not in tmpl:
            print(f"!! {l['id']}: unknown template {l['template']}"); bad += 1
        print(f"{'ok' if ok else '!!'} {l['name']:18s} ({x:3d},{y:3d}) region={reg:20s} terrain={t}")
        bad += not ok
    if a.debug:
        w, h = meta["source_size_px"]; S = 2
        base = Image.open(a.base).convert("RGB").resize((w*S, h*S)) if a.base else \
            Image.open(os.path.join(a.data, "masks/terrain.png")).convert("RGB").resize((w*S, h*S), Image.NEAREST)
        d = ImageDraw.Draw(base)
        for l in lm:
            x, y = l["x"]*S, l["y"]*S; r = 7 if l["kind"] == "castle" else 5
            d.ellipse([x-r, y-r, x+r, y+r], fill=(255, 0, 0) if l["kind"] == "castle" else (255, 255, 0), outline=(0, 0, 0))
            d.text((x+8, y-5), l["name"], fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
        base.save(a.debug)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
