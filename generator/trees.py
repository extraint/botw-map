"""Trees where the in-game map draws them (tree stipple density), with species by climate.

Shapes are small and blocky on purpose (a few dozen blocks each) so tens of thousands stay cheap.
"""
import numpy as np

GROUND_OK = {"minecraft:" + n for n in ("grass_block", "moss_block", "dirt", "coarse_dirt", "podzol", "snow_block")}


def _blob(w, cx, cy, cz, r, leaf, rng, squash=1.0):
    ri = int(np.ceil(r))
    for a in range(-ri, ri + 1):
        for b in range(-ri, ri + 1):
            for c in range(-ri, ri + 1):
                d = a * a + (b / squash) ** 2 + c * c
                if d <= r * r + 0.5 and (d < (r - 0.6) ** 2 or rng.random() < 0.8):
                    if w.get_block(cx + a, cy + b, cz + c) == "minecraft:air":
                        w.set_block(cx + a, cy + b, cz + c, leaf)


def tree(w, kind, x, g, z, rng):
    if kind == "spruce":
        h = int(rng.integers(7, 12))
        w.fill(x, g + 1, z, x, g + h, z, "spruce_log")
        for i in range(h - 2):
            y = g + 3 + i
            r = max(0, int((h - 2 - i) * 0.45 + (i % 2)))
            for a in range(-r, r + 1):
                for b in range(-r, r + 1):
                    if (a or b) and a * a + b * b <= r * r + 1:
                        w.set_block(x + a, y, z + b, "spruce_leaves")
        w.fill(x, g + h + 1, z, x, g + h + 2, z, "spruce_leaves")
    elif kind == "dark_oak":
        h = int(rng.integers(6, 9))
        w.fill(x, g + 1, z, x + 1, g + h, z + 1, "dark_oak_log")
        _blob(w, x, g + h + 1, z, 3.6, "dark_oak_leaves", rng, squash=0.55)
    elif kind == "big_oak":
        h = int(rng.integers(9, 13))
        w.fill(x, g + 1, z, x + 1, g + h, z + 1, "oak_log")
        _blob(w, x, g + h, z, 4.5, "oak_leaves", rng, squash=0.8)
    elif kind == "jungle":
        h = int(rng.integers(7, 11))
        w.fill(x, g + 1, z, x, g + h, z, "jungle_log")
        _blob(w, x, g + h, z, 3.0, "jungle_leaves", rng, squash=0.6)
    elif kind == "acacia":
        h = int(rng.integers(4, 6)); dx, dz = [(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(0, 4))]
        w.fill(x, g + 1, z, x, g + h - 1, z, "acacia_log")
        tx, tz = x + dx, z + dz
        w.fill(tx, g + h - 1, tz, tx, g + h, tz, "acacia_log")
        for a in range(-3, 4):
            for b in range(-3, 4):
                if a * a + b * b <= 9 and rng.random() < 0.9:
                    w.set_block(tx + a, g + h + 1, tz + b, "acacia_leaves")
    elif kind == "birch":
        h = int(rng.integers(5, 8))
        w.fill(x, g + 1, z, x, g + h, z, "birch_log")
        _blob(w, x, g + h - 1, z, 2.2, "birch_leaves", rng, squash=1.4)
    else:  # oak
        h = int(rng.integers(4, 7))
        w.fill(x, g + 1, z, x, g + h, z, "oak_log")
        _blob(w, x, g + h, z, 2.5, "oak_leaves", rng, squash=0.9)


def plant(w, top, wl, forest, species, road, keep_out=None, cell=4, seed=7, sparse=0.012):
    """One candidate per `cell`x`cell` block cell; planted with a probability from the stipple density."""
    rng = np.random.default_rng(seed)
    h, wd = top.shape
    near_road = road.copy()
    for s in (1, 2):
        near_road[s:] |= road[:-s]; near_road[:-s] |= road[s:]; near_road[:, s:] |= road[:, :-s]; near_road[:, :-s] |= road[:, s:]
    n = 0
    for z0 in range(2, h - 3, cell):
        for x0 in range(2, wd - 3, cell):
            x = x0 + int(rng.integers(0, cell)); z = z0 + int(rng.integers(0, cell))
            if x >= wd - 2 or z >= h - 2:
                continue
            kind = species[z, x]
            if not kind or near_road[z, x] or wl[z, x] > 0 or (keep_out is not None and keep_out[z, x]):
                continue
            p = min(0.95, max(0.0, (forest[z, x] - 0.04) / 0.14)) + sparse
            if rng.random() >= p:
                continue
            g = int(top[z, x])
            if w.get_block(x, g, z) not in GROUND_OK or w.get_block(x, g + 1, z) != "minecraft:air":
                continue
            if abs(int(top[z, x + 1]) - g) > 2 or abs(int(top[z + 1, x]) - g) > 2:
                continue                    # not on cliff edges
            tree(w, kind, x, g, z, rng); n += 1
    return n
