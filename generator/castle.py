"""Procedural Hyrule Castle (Calamity-era look: dark, jagged, tall central spire).

Everything is relative to a centre (cx, cz) and the ground surface y0 of a flattened pad.
Sizes are in blocks. Reference: the dark castle with a tall central spire, flanking
pointed towers and wing-like buttresses.

build_castle() is the Sanctum core (unchanged defaults). build_castle_complex() adds the
rest of the site from BOTW screenshots: tiered gatehouses on the south approach, curtain
walls on the tier edges, west round building with twin conical roofs, east hall with a roof
cluster, a tall watch column, an arcade on the east cliffs, edge watchtowers, flying bridges
and balconies. Banners are plain colour strips (no emblems).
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
PARAPET = "stone_brick_wall"
SLAB = "stone_brick_slab"
FINIAL = "gold_block"
BANNER = "red_wool"
BANNER_TRIM = "yellow_wool"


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


# ---------------------------------------------------------------- shape helpers
def runs_fill(w, mask, ox, oz, y1, y2, block):
    """Fill vertical columns y1..y2 for every True cell of mask[z][x] (origin ox, oz), row runs at a time."""
    for zi in range(mask.shape[0]):
        row = mask[zi]
        if not row.any():
            continue
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        for s0, e0 in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            w.fill(ox + s0, y1, oz + zi, ox + e0 - 1, y2, oz + zi, block)


def disk_mask(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r + r * 0.8


def octagon_mask(R, cut):
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    return (np.abs(x) + np.abs(y)) <= cut


def finial(w, x, y, z, h=3):
    for i in range(h):
        w.set_block(x, y + i, z, FINIAL if i == 0 else "lightning_rod")


def cone(w, x, z, y_start, r, h, block):
    for i in range(h):
        rr = r * (1 - i / h)
        if rr < 0.5:
            w.set_block(x, y_start + i, z, block)
        else:
            m = disk_mask(int(np.ceil(rr))) & (np.hypot(*np.mgrid[-int(np.ceil(rr)):int(np.ceil(rr)) + 1,
                                                                -int(np.ceil(rr)):int(np.ceil(rr)) + 1]) <= rr + 0.35)
            n = m.shape[0] // 2
            runs_fill(w, m, x - n, z - n, y_start + i, y_start + i, block)


def round_tower(w, x, z, yb, r, h, roof_r=None, roof_h=None, body=WALL, roof=ROOF, base_depth=6, windows_every=6):
    """Hollow cylinder with a conical roof, slit windows and a gold finial. yb = ground surface."""
    roof_r = roof_r or r + 1; roof_h = roof_h or int(r * 2.6)
    outer = disk_mask(r); inner = np.pad(disk_mask(r - 2), 2) if r > 2 else np.zeros_like(outer)
    runs_fill(w, outer, x - r, z - r, yb - base_depth, yb + h, body)
    runs_fill(w, inner, x - r, z - r, yb + 1, yb + h - 1, "air")
    for y in range(yb + 4, yb + h - 2, windows_every):
        for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            wx, wz = x + int(round(r * np.cos(a))), z + int(round(r * np.sin(a)))
            w.set_block(wx, y, wz, "air"); w.set_block(wx, y + 1, wz, "air")
    # corbelled rim under the roof
    runs_fill(w, disk_mask(r + 1) & ~np.pad(disk_mask(r - 1), 2), x - r - 1, z - r - 1, yb + h, yb + h, ACCENT)
    cone(w, x, z, yb + h + 1, roof_r, roof_h, roof)
    finial(w, x, yb + h + 1 + roof_h, z)


def gable_hall(w, x1, z1, x2, z2, yb, h, axis="x", body=WALL, roof=ROOF, base_depth=6):
    """Rectangular hall with arched windows and a stepped gable roof running along `axis`."""
    w.fill(x1, yb - base_depth, z1, x2, yb + h, z2, body)
    w.fill(x1 + 1, yb + 1, z1 + 1, x2 - 1, yb + h - 1, z2 - 1, "air")
    for y in (yb + 4, yb + h - 6):
        if y <= yb + 2:
            continue
        for x in range(x1 + 3, x2 - 1, 4):
            w.fill(x, y, z1, x, y + 2, z1, "air"); w.fill(x, y, z2, x, y + 2, z2, "air")
        for z in range(z1 + 3, z2 - 1, 4):
            w.fill(x1, y, z, x1, y + 2, z, "air"); w.fill(x2, y, z, x2, y + 2, z, "air")
    span = (z2 - z1) if axis == "x" else (x2 - x1)
    for i in range(span // 2 + 2):
        y = yb + h + 1 + i
        if axis == "x":
            a, b = z1 - 1 + i, z2 + 1 - i
            if a > b: break
            w.fill(x1 - 1, y, a, x2 + 1, y, b, roof)
        else:
            a, b = x1 - 1 + i, x2 + 1 - i
            if a > b: break
            w.fill(a, y, z1 - 1, b, y, z2 + 1, roof)


def battlements(w, x1, z1, x2, z2, y, block=WALL):
    for x in range(x1, x2 + 1, 2):
        w.set_block(x, y, z1, block); w.set_block(x, y, z2, block)
    for z in range(z1, z2 + 1, 2):
        w.set_block(x1, y, z, block); w.set_block(x2, y, z, block)


def banner(w, x, y_top, z, length=7, axis="z", side=1):
    """Plain hanging banner strip on a wall face (no emblem)."""
    for i in range(length):
        for o in (0, 1):
            bx, bz = (x + o, z) if axis == "x" else (x, z + o)
            w.set_block(bx, y_top - i, bz, BANNER_TRIM if i == 0 else BANNER)


def gatehouse(w, x, z, yb, width, depth, h, arch_w, arch_h, turret_h=None, turret_roof=10, base_depth=8):
    """Gatehouse spanning a north-south road at (x, z); arched passage along z, turrets on the front."""
    hw, hd = width // 2, depth // 2
    w.fill(x - hw, yb - base_depth, z - hd, x + hw, yb + h, z + hd, WALL)
    # arched passage
    aw = arch_w // 2
    w.fill(x - aw, yb + 1, z - hd - 1, x + aw, yb + arch_h - aw, z + hd + 1, "air")
    for dx_ in range(-aw, aw + 1):
        top = yb + arch_h - aw + int(round(np.sqrt(max(aw * aw - dx_ * dx_, 0))))
        w.fill(x + dx_, yb + 1, z - hd - 1, x + dx_, top, z + hd + 1, "air")
    w.fill(x - aw, yb, z - hd - 1, x + aw, yb, z + hd + 1, FLOOR)
    # accent band, windows, battlements
    w.fill(x - hw, yb + h - 3, z - hd, x + hw, yb + h - 3, z + hd, ACCENT)
    for wx in range(x - hw + 3, x + hw - 2, 4):
        if abs(wx - x) > aw + 1:
            w.fill(wx, yb + h - 9, z + hd, wx, yb + h - 6, z + hd, "air")
    battlements(w, x - hw, z - hd, x + hw, z + hd, yb + h + 1)
    # banners either side of the arch on the outer (south) face
    for bx in (x - aw - 3, x + aw + 2):
        banner(w, bx, yb + h - 4, z + hd + 1, length=min(9, h - 6), axis="x")
    th = turret_h or h + 6
    for tx in (x - hw, x + hw):
        tower(w, tx, z + hd, yb, 2, th, 3, turret_roof, body=WALL, roof=ROOF, hollow=False)
        finial(w, tx, yb + th + 1 + turret_roof, z + hd)


def wall_along(w, site, pts, height, thick=3, crenel=True, skip=None, win=9):
    """Curtain wall following a polyline of (x, z). The top follows the local ground (running
    median along the path, so it steps with the terrain instead of spanning the highest point);
    cells over the moat/water are left out."""
    path = []
    for (xa, za), (xb, zb) in zip(pts[:-1], pts[1:]):
        n = int(max(abs(xb - xa), abs(zb - za))) + 1
        for t in np.linspace(0, 1, n):
            path.append((int(round(xa + (xb - xa) * t)), int(round(za + (zb - za) * t))))
    if not path:
        return 0
    g = np.array([site.ground(x, z) for x, z in path], float)
    tops = np.array([np.median(g[max(0, i - win):i + win + 1]) for i in range(len(g))]) + height
    tops = np.rint(tops).astype(int)
    done = {}
    for i, (x, z) in enumerate(path):
        for ox in range(-(thick // 2), thick // 2 + 1):
            for oz in range(-(thick // 2), thick // 2 + 1):
                c = (x + ox, z + oz)
                if c not in done or tops[i] > done[c]:
                    done[c] = tops[i]
    for (x, z), top_y in done.items():
        if skip and skip(x, z):
            continue
        gy = site.ground(x, z)
        if gy <= site.sea + 1 or top_y - gy > height + 10:      # over water / off a cliff edge
            continue
        w.fill(x, gy - 4, z, x, top_y, z, WALL)
        if crenel and (x + z) % 2 == 0:
            w.set_block(x, top_y + 1, z, WALL)
    return int(tops.max())


def bridge(w, x1, z1, x2, z2, y, width=3, deck=FLOOR, arch_depth=7, parapet=True):
    """Straight deck from (x1,z1) to (x2,z2) at height y with an arched underside."""
    L = max(abs(x2 - x1), abs(z2 - z1))
    ux, uz = (x2 - x1) / max(L, 1), (z2 - z1) / max(L, 1)
    px, pz = -uz, ux  # perpendicular
    hw = width // 2
    for i in range(L + 1):
        t = i / max(L, 1)
        cx_, cz_ = x1 + ux * i, z1 + uz * i
        depth = 1 + int(round(arch_depth * (2 * t - 1) ** 2))
        for o in range(-hw - 1, hw + 2):
            bx, bz = int(round(cx_ + px * o)), int(round(cz_ + pz * o))
            if abs(o) <= hw:
                w.fill(bx, y - depth, bz, bx, y, bz, deck if abs(o) < hw + 1 else WALL)
            elif parapet:
                w.fill(bx, y - depth, bz, bx, y, bz, WALL); w.set_block(bx, y + 1, bz, PARAPET)


def balcony(w, x, z, y, dx, dz, width=5, depth=3):
    """Slab platform sticking out in direction (dx, dz) with a parapet."""
    px, pz = -dz, dx
    for d in range(1, depth + 1):
        for o in range(-(width // 2), width // 2 + 1):
            bx, bz = x + dx * d + px * o, z + dz * d + pz * o
            w.set_block(bx, y, bz, WALL)
            w.set_block(bx, y - 1, bz, SLAB if d > 1 else WALL)
            if d == depth or abs(o) == width // 2:
                w.set_block(bx, y + 1, bz, PARAPET)


def arcade(w, site, pts, yb, h, span=6, thick=3):
    """Arched arcade wall following pts at base height yb (piers sink to the ground)."""
    (xa, za), (xb, zb) = pts
    L = int(max(abs(xb - xa), abs(zb - za)))
    for i in range(L + 1):
        t = i / max(L, 1)
        x, z = int(round(xa + (xb - xa) * t)), int(round(za + (zb - za) * t))
        k = i % span
        r = span / 2 - 1
        arch_top = yb + h - 3 - int(round(np.sqrt(max(r * r - (k - span / 2) ** 2, 0)))) if 0 < k < span else None
        for o in range(-(thick // 2), thick // 2 + 1):
            ox, oz = (0, o) if abs(xb - xa) >= abs(zb - za) else (o, 0)
            g = site.ground(x + ox, z + oz)
            w.fill(x + ox, min(g, yb) - 3, z + oz, x + ox, yb + h, z + oz, WALL)
            if arch_top is not None and k not in (0, span):
                w.fill(x + ox, max(g, yb - 20) + 1, z + oz, x + ox, arch_top, z + oz, "air")
        if i % 2 == 0:
            w.set_block(x, yb + h + 1, z, WALL)


def build_castle(w, cx, cz, y0, seed=7, R=34, K=14, CT=5, keep_h=30, tower_top=80, spire_h=40,
                 octagon=False, apron=True, horns=True, ring_h=10):
    """Sanctum core. Defaults reproduce the previous build exactly."""
    rng = np.random.default_rng(seed)
    # courtyard floor and a dark apron around the wall
    if apron:
        _box(w, cx, y0, y0, cz, R + 8, R + 8, "gravel")
    if octagon:
        cut = int(R * 1.45)
        outer = octagon_mask(R, cut); inner = octagon_mask(R - 3, cut - 4)
        runs_fill(w, octagon_mask(R, cut), cx - R, cz - R, y0, y0, FLOOR)
        ring = outer & ~np.pad(inner, 3)
        runs_fill(w, ring, cx - R, cz - R, y0 - 6, y0 + ring_h, WALL)
        crenel = ring & ((np.add.outer(np.arange(2 * R + 1), np.arange(2 * R + 1)) % 2) == 0)
        edge = outer & ~np.pad(octagon_mask(R - 1, cut - 1), 1)
        runs_fill(w, crenel & edge, cx - R, cz - R, y0 + ring_h + 1, y0 + ring_h + 1, WALL)
        w.fill(cx - 3, y0 + 1, cz + R - 3, cx + 3, y0 + min(7, ring_h - 1), cz + R, "air")
        corners = [(int(round(R * np.cos(a))), int(round(R * np.sin(a))))
                   for a in np.radians([22.5 + 45 * i for i in range(8)])]
        for sx, sz in corners:
            tower(w, cx + sx, cz + sz, y0, 4, 26, 5, 16, body=TRIM, roof=ROOF2)
            finial(w, cx + sx, y0 + 26 + 17, cz + sz)
    else:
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
    _box(w, cx, y0 + 1, y0 + keep_h, cz, K, K, WALL)
    _box(w, cx, y0 + 1, y0 + keep_h - 1, cz, K - 2, K - 2, "air")
    w.fill(cx - 3, y0 + 1, cz + K - 2, cx + 3, y0 + 8, cz + K, "air")
    windows(w, cx, cz, K, (y0 + 12, y0 + 22))

    # four keep-corner spires
    for sx in (-K, K):
        for sz in (-K, K):
            tower(w, cx + sx, cz + sz, y0, 4, keep_h + 8, 5, 22, body=TRIM, roof=ROOF)

    # slim, tiered central tower: narrower body, two wider lookout rings, tall spire
    _box(w, cx, y0 + keep_h + 1, y0 + tower_top, cz, CT, CT, WALL)
    _box(w, cx, y0 + keep_h + 2, y0 + tower_top - 1, cz, CT - 2, CT - 2, "air")
    rings = (y0 + 50, y0 + 66) if tower_top == 80 else tuple(y0 + keep_h + int(f * (tower_top - keep_h)) for f in (0.3, 0.6, 0.85))
    for ring_y in rings:
        _box(w, cx, ring_y, ring_y + 2, cz, CT + 2, CT + 2, ACCENT)
        _box(w, cx, ring_y + 3, ring_y + 3, cz, CT + 2, CT + 2, "air")
        for i in range(-CT - 2, CT + 3, 2):
            for sx, sz in ((i, CT + 2), (i, -CT - 2), (CT + 2, i), (-CT - 2, i)):
                w.set_block(cx + sx, ring_y + 3, cz + sz, WALL)
    win_ys = (y0 + 40, y0 + 58, y0 + 72) if tower_top == 80 else tuple(r - 8 for r in rings) + (y0 + tower_top - 8,)
    windows(w, cx, cz, CT, win_ys, step=3)
    spire(w, cx, cz, y0 + tower_top + 1, CT + 1, spire_h, ROOF2)
    tip = y0 + tower_top + 1 + spire_h
    for i in range(7):
        w.set_block(cx, tip + i, cz, "iron_bars")

    # curved malice horns sweeping up and out on the east and west flanks
    for side in ((-1, 1) if horns else ()):
        for k, (rise, reach, thick) in enumerate(((22, 26, 5), (30, 20, 4), (16, 30, 4))):
            for i in range(90):
                t = i / 89.0
                x = cx + side * int(K + 1 + reach * t)
                y = y0 + 22 + k * 3 + int(rise * (t ** 1.6))
                z = cz + (k - 1) * 5
                th = max(0, int(round(thick * (1 - t))))
                w.fill(x - 1, y - th, z - th, x + 1, y + th, z + th, HORN)
    # malice pools / embers in the apron
    for _ in range(26 if apron else 0):
        a = rng.uniform(0, 2 * np.pi); r = rng.uniform(R + 1, R + 8)
        w.set_block(int(cx + r * np.cos(a)), y0, int(cz + r * np.sin(a)), MALICE[int(rng.integers(0, len(MALICE)))])
    return {"tip_y": tip + 6, "wall_half": R, "keep_half": K}


GLASS = "gray_stained_glass"
PILASTER = "chiseled_stone_bricks"


def keep_facade(w, cx, cz, K, y0, h, core_half, bays=6, levels=None):
    """Break up a plain keep box: pilasters, string courses, tall window bays and a hipped
    slate roof stepping in around the central tower (core_half), like the Sanctum's main body."""
    levels = levels or (y0 + 5, y0 + 15, y0 + 26)
    for o in range(-K, K + 1, bays):
        for sx, sz, px, pz in ((o, K, 0, 1), (o, -K, 0, -1), (K, o, 1, 0), (-K, o, -1, 0)):
            w.fill(cx + sx + px, y0 + 1, cz + sz + pz, cx + sx + px, y0 + h + 1, cz + sz + pz, PILASTER)
    for y in (y0 + 12, y0 + 23, y0 + h):
        for i in range(-K - 1, K + 2):
            for sx, sz in ((i, K + 1), (i, -K - 1), (K + 1, i), (-K - 1, i)):
                w.set_block(cx + sx, y, cz + sz, ACCENT)
    for y in levels:
        for o in range(-K + bays // 2, K - 1, bays):
            for sx, sz in ((o, K), (o, -K), (K, o), (-K, o)):
                for dy in range(4):
                    w.set_block(cx + sx, y + dy, cz + sz, GLASS)
                w.set_block(cx + sx, y + 4, cz + sz, PILASTER)        # arch head
    # hipped roof: rings stepping in 2 per layer, leaving the central tower clear
    y, half = y0 + h + 1, K + 1
    while half > core_half:
        for x1, z1, x2, z2 in ((-half, -half, half, -half + 1), (-half, half - 1, half, half),
                               (-half, -half, -half + 1, half), (half - 1, -half, half, half)):
            w.fill(cx + x1, y, cz + z1, cx + x2, y, cz + z2, ROOF)
        y += 1; half -= 2
    return y


# ---------------------------------------------------------------- full site
def build_castle_complex(w, site, seed=7):
    """Whole castle site on the tiered mount from castle_site.shape_castle_site().

    Layout follows the BOTW screenshots: road over the moat -> first gatehouse at the cliff
    foot -> ramp -> second gatehouse in a curtain wall on tier 2 -> Sanctum on the summit.
    """
    rng = np.random.default_rng(seed)
    cx, cz, y0 = site.cx, site.cz, site.summit
    t1, t2 = site.tiers_y[0], site.tiers_y[1]
    pol = lambda k, a, f=1.0: (int(round(cx + site.r(k, a) * f * np.cos(a))), int(round(cz + site.r(k, a) * f * np.sin(a))))
    on_road = lambda x, z: abs(x - cx) <= site.road_half + 1 and z > cz

    # --- summit: enlarged Sanctum core (existing builder, larger parameters) -------------
    core = build_castle(w, cx, cz, y0, seed=seed, R=46, K=20, CT=7, keep_h=36, tower_top=104,
                        spire_h=44, octagon=True, apron=False, horns=True, ring_h=5)
    K = core["keep_half"]
    keep_facade(w, cx, cz, K, y0, 36, core_half=7)
    # four mid-side spires on the keep: the cluster of slender towers around the central tower
    for sx, sz in ((0, -K), (0, K), (-K, 0), (K, 0)):
        tower(w, cx + sx, cz + sz, y0, 3, 52, 4, 20, body=TRIM, roof=ROOF)
        finial(w, cx + sx, y0 + 52 + 21, cz + sz)
    # flying bridges from the central tower to the keep-corner spires, and balconies
    for sx, sz in ((-K, -K), (K, -K), (-K, K), (K, K)):
        bridge(w, cx + np.sign(sx) * 8, cz + np.sign(sz) * 8, cx + sx - np.sign(sx) * 4, cz + sz - np.sign(sz) * 4,
               y0 + 44, width=1, arch_depth=4)
        finial(w, cx + sx, y0 + 44 + 1 + 22, cz + sz)
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        balcony(w, cx + dx * 7, cz + dz * 7, y0 + 60, dx, dz, width=5, depth=3)
        balcony(w, cx + dx * K, cz + dz * K, y0 + 24, dx, dz, width=7, depth=2)

    # summit wings: west hall + round tower, east hall + square watch tower, north observatory
    gable_hall(w, cx - 42, cz - 9, cx - K - 1, cz + 9, y0, 16, axis="x")
    round_tower(w, cx - 36, cz - 20, y0, 6, 30)
    gable_hall(w, cx + K + 1, cz - 14, cx + 40, cz + 6, y0, 18, axis="x")
    tower(w, cx + 32, cz + 20, y0, 4, 46, 5, 18, body=WALL, roof=ROOF)
    finial(w, cx + 32, y0 + 46 + 19, cz + 20)
    round_tower(w, cx + 8, cz - 34, y0, 5, 50, roof_r=6, roof_h=22)

    # --- tier 2: second gatehouse in a curtain wall on the south edge --------------------
    south = np.pi / 2
    g2z = int(cz + site.r(1, south)) - 2
    curtain = [pol(1, a, 0.96) for a in np.linspace(south - 1.0, south + 1.0, 24)]
    wall_along(w, site, curtain, 9, skip=lambda x, z: abs(x - cx) <= 12 and abs(z - g2z) <= 6)
    gatehouse(w, cx, g2z, t2, width=24, depth=11, h=26, arch_w=7, arch_h=12, turret_h=32, turret_roof=12)

    # west tier-2 building: round hall with twin conical roofs (left building in the references)
    lx, lz = pol(1, np.pi, 0.86)
    lx2, lz2 = pol(2, np.pi, 1.0)
    mx, mz = (lx + lx2) // 2, lz
    round_tower(w, mx, mz, t2, 9, 18, roof_r=1, roof_h=1)          # drum, flat-ish top
    for oz in (-4, 4):
        round_tower(w, mx, mz + oz, t2 + 18, 3, 6, roof_r=4, roof_h=14, base_depth=0)
    gable_hall(w, mx + 8, mz - 5, lx2 - 2, mz + 5, t2, 12, axis="x")

    # east tier-2 building: large hall with a cluster of pointed roofs
    ex, ez = pol(1, 0.0, 0.85)
    ex2, _ = pol(2, 0.0, 1.0)
    hx1, hx2 = min(ex, ex2 + 3), max(ex, ex2 + 3)
    if hx2 - hx1 < 16: hx1 = hx2 - 16
    gable_hall(w, hx1, ez - 8, hx2, ez + 8, t2, 15, axis="z")
    for i, ox in enumerate(range(hx1 + 3, hx2 - 2, 6)):
        tower(w, ox, ez - 8, t2, 2, 20 + 4 * (i % 2), 3, 11, body=WALL, roof=ROOF, hollow=False)
        finial(w, ox, t2 + 20 + 4 * (i % 2) + 12, ez - 8)

    # --- tier 1: first gatehouse at the cliff foot, bridge over the moat ------------------
    g1z = site.gate1_z
    gatehouse(w, cx, g1z, site.bridge_y, width=18, depth=9, h=20, arch_w=6, arch_h=10, turret_h=24, turret_roof=10)
    bank_z = int(g1z + site.moat_w_south + 4)
    bridge(w, cx, g1z + 5, cx, bank_z, site.bridge_y, width=9, arch_depth=6)
    # torch-post banners along the bridge approach
    for z in range(g1z + 8, bank_z, 6):
        for x in (cx - 6, cx + 6):
            w.fill(x, site.bridge_y + 1, z, x, site.bridge_y + 4, z, WALL)
            w.set_block(x, site.bridge_y + 5, z, "lantern")
    # lower curtain on the tier-1 south edge either side of the ramp
    low = [pol(0, a, 0.97) for a in np.linspace(south - 0.75, south + 0.75, 20)]
    wall_along(w, site, low, 7, skip=lambda x, z: abs(x - cx) <= 9)

    # east cliffs: arcade on tier 1 and a tall watch column
    a0, a1 = 0.15, 0.6
    arcade(w, site, [pol(0, a0, 0.93), pol(0, a1, 0.93)], t1, 13, span=7)
    colx, colz = pol(0, 0.95, 0.9)
    gy = site.ground(colx, colz)
    tower(w, colx, colz, gy, 3, 44, 3, 6, body=WALL, roof=WALL, hollow=False)
    battlements(w, colx - 3, colz - 3, colx + 3, colz + 3, gy + 45)

    # small watchtowers on tier edges all round
    for a in (2.2, 2.75, 3.5, 4.2, 4.9, 5.6, 0.6, 1.25):
        tx, tz = pol(0, a, 0.95)
        if on_road(tx, tz):
            continue
        round_tower(w, tx, tz, site.ground(tx, tz), 3, 12 + int(rng.integers(0, 6)), roof_r=4, roof_h=9)
    for a in (3.9, 4.6, 5.3, 0.3):
        tx, tz = pol(1, a, 0.95)
        round_tower(w, tx, tz, site.ground(tx, tz), 3, 10 + int(rng.integers(0, 6)), roof_r=4, roof_h=9)

    return {"tip_y": core["tip_y"], "wall_half": core["wall_half"], "keep_half": K,
            "gate1": (cx, site.bridge_y, g1z), "gate2": (cx, t2, g2z), "bank_z": bank_z}
