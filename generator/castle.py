"""Procedural Hyrule Castle (Calamity-era look: dark, jagged, tall central spire).

Everything is relative to a centre (cx, cz) and the ground surface y0 of a flattened pad.
Sizes are in blocks. Reference: the dark castle with a tall central spire, flanking
pointed towers and wing-like buttresses.
"""
import numpy as np

WALL = "stone_bricks"
TRIM = "stone_bricks"
ACCENT = "cracked_stone_bricks"
ROOF = "deepslate_tiles"
ROOF2 = "deepslate_tiles"
FLOOR = "stone_bricks"
HORN = "blackstone"
MALICE = ["nether_wart_block", "crimson_nylium", "red_nether_bricks"]


def _box(w, cx, y1, y2, cz, half_x, half_z, block):
    w.fill(cx - half_x, y1, cz - half_z, cx + half_x, y2, cz + half_z, block)


def spire(w, cx, cz, y_start, half, height, block):
    """Pointed roof: square layers shrinking to a tip."""
    for i in range(height):
        h = int(round(half * (1 - i / height)))
        _box(w, cx, y_start + i, y_start + i, cz, h, h, block)


def tower(w, cx, cz, y0, half, body_h, roof_half, roof_h, body=WALL, roof=ROOF, hollow=True):
    _box(w, cx, y0 + 1, y0 + body_h, cz, half, half, body)
    if hollow and half > 3:
        _box(w, cx, y0 + 2, y0 + body_h - 1, cz, half - 2, half - 2, "air")
    spire(w, cx, cz, y0 + body_h + 1, roof_half, roof_h, roof)


def windows(w, cx, cz, half, ys, step=4):
    for y in ys:
        for o in range(-half + 3, half - 2, step):
            for sx, sz in ((o, half), (o, -half), (half, o), (-half, o)):
                w.set_block(cx + sx, y, cz + sz, "air"); w.set_block(cx + sx, y + 1, cz + sz, "air")


def build_castle(w, cx, cz, y0, seed=7):
    rng = np.random.default_rng(seed)
    R = 34  # outer wall half-size
    # courtyard floor and a dark apron around the wall
    _box(w, cx, y0, y0, cz, R + 8, R + 8, "gravel")
    _box(w, cx, y0, y0, cz, R, R, FLOOR)

    # outer wall with battlements, gate (south) and four corner towers
    _box(w, cx, y0 + 1, y0 + 10, cz, R, R, WALL)
    _box(w, cx, y0 + 1, y0 + 10, cz, R - 3, R - 3, "air")
    for i in range(-R, R + 1, 2):
        for sx, sz in ((i, R), (i, -R), (R, i), (-R, i)):
            w.set_block(cx + sx, y0 + 11, cz + sz, WALL)
    w.fill(cx - 3, y0 + 1, cz + R - 3, cx + 3, y0 + 7, cz + R, "air")
    for sx in (-R, R):
        for sz in (-R, R):
            tower(w, cx + sx, cz + sz, y0, 5, 24, 6, 16, body=TRIM, roof=ROOF2)

    # keep: hollow hall with a south door
    K = 14
    _box(w, cx, y0 + 1, y0 + 30, cz, K, K, WALL)
    _box(w, cx, y0 + 1, y0 + 29, cz, K - 2, K - 2, "air")
    w.fill(cx - 3, y0 + 1, cz + K - 2, cx + 3, y0 + 8, cz + K, "air")
    windows(w, cx, cz, K, (y0 + 12, y0 + 22))

    # four keep-corner spires
    for sx in (-K, K):
        for sz in (-K, K):
            tower(w, cx + sx, cz + sz, y0, 4, 38, 5, 22, body=TRIM, roof=ROOF)

    # slim, tiered central tower: narrower body, two wider lookout rings, tall spire
    CT = 5
    _box(w, cx, y0 + 31, y0 + 80, cz, CT, CT, WALL)
    _box(w, cx, y0 + 32, y0 + 79, cz, CT - 2, CT - 2, "air")
    for ring_y in (y0 + 50, y0 + 66):
        _box(w, cx, ring_y, ring_y + 2, cz, CT + 2, CT + 2, ACCENT)
        _box(w, cx, ring_y + 3, ring_y + 3, cz, CT + 2, CT + 2, "air")
        for i in range(-CT - 2, CT + 3, 2):
            for sx, sz in ((i, CT + 2), (i, -CT - 2), (CT + 2, i), (-CT - 2, i)):
                w.set_block(cx + sx, ring_y + 3, cz + sz, WALL)
    windows(w, cx, cz, CT, (y0 + 40, y0 + 58, y0 + 72), step=3)
    spire(w, cx, cz, y0 + 81, CT + 1, 40, ROOF2)
    for i in range(7):
        w.set_block(cx, y0 + 121 + i, cz, "iron_bars")

    # curved malice horns sweeping up and out on the east and west flanks
    for side in (-1, 1):
        for k, (rise, reach, thick) in enumerate(((22, 26, 5), (30, 20, 4), (16, 30, 4))):
            for i in range(90):
                t = i / 89.0
                x = cx + side * int(K + 1 + reach * t)
                y = y0 + 22 + k * 3 + int(rise * (t ** 1.6))
                z = cz + (k - 1) * 5
                th = max(0, int(round(thick * (1 - t))))
                w.fill(x - 1, y - th, z - th, x + 1, y + th, z + th, HORN)
    # malice pools / embers in the apron
    for _ in range(26):
        a = rng.uniform(0, 2 * np.pi); r = rng.uniform(R + 1, R + 8)
        w.set_block(int(cx + r * np.cos(a)), y0, int(cz + r * np.sin(a)), MALICE[int(rng.integers(0, len(MALICE)))])
    return {"tip_y": y0 + 128, "wall_half": R, "keep_half": K}
