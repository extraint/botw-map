#!/usr/bin/env python3
"""Extend a world's <world>_checks.json with samples of specific block types, read from a
--dump snapshot of the built world (so expectations come from the model, not the heightfield).

  python3 -I generator/sample_checks.py <dump.pkl> <checks.json> [leaf_samples=8]
"""
import json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
WANT = ["red_terracotta", "spruce_planks", "lantern", "oak_fence", "glass_pane", "pearlescent_froglight", "basalt",
        "dirt_path", "mossy_cobblestone", "deepslate_tiles", "crimson_hyphae", "gray_stained_glass", "water",
        "oak_leaves", "oak_log", "birch_log", "jungle_leaves", "dark_oak_log", "acacia_leaves", "magma_block"]

dump, checks = sys.argv[1], sys.argv[2]
n_leaves = int(sys.argv[3]) if len(sys.argv) > 3 else 8
w = pickle.load(open(dump, "rb"))["world"]
pts = [[x, y, z, w.get_block(x, y, z)] for x, y, z, _ in json.load(open(checks))]   # refresh from the model
ids = {w.names.index("minecraft:" + n): "minecraft:" + n for n in WANT if "minecraft:" + n in w.names}
lid = w.names.index("minecraft:spruce_leaves"); found, leaves = {}, []
for (cx, cz), ch in w.chunks.items():
    for sy, sec in ch.sections.items():
        for i, n in ids.items():
            if n not in found:
                hit = np.nonzero(sec == i)[0]
                if len(hit):
                    k = int(hit[len(hit) // 2]); found[n] = [cx * 16 + (k & 15), sy * 16 + (k >> 8), cz * 16 + ((k >> 4) & 15), n]
        if len(leaves) < n_leaves:
            hit = np.nonzero(sec == lid)[0]
            if len(hit):
                k = int(hit[0]); leaves.append([cx * 16 + (k & 15), sy * 16 + (k >> 8), cz * 16 + ((k >> 4) & 15), "minecraft:spruce_leaves"])
# lakes above sea level: a surface water block and the block just above it (water on a hillside must hold)
wid = w.names.index("minecraft:water"); lakes = []
for (cx, cz), ch in sorted(w.chunks.items()):
    if len(lakes) >= 12:
        break
    for sy, sec in ch.sections.items():
        if sy < 5:                       # y < 80: sea and low lakes are already covered
            continue
        hit = np.nonzero(sec == wid)[0]
        if len(hit):
            k = int(hit[len(hit) // 2]); x, y, z = cx * 16 + (k & 15), sy * 16 + (k >> 8), cz * 16 + ((k >> 4) & 15)
            lakes += [[x, y, z, "minecraft:water"], [x, y + 1, z, w.get_block(x, y + 1, z)]]
            break
pts += list(found.values()) + leaves + lakes
json.dump(pts, open(checks, "w")); print(len(pts), "checks;", len(found), "block types +", len(leaves), "leaf samples +", len(lakes) // 2, "high-lake samples")
