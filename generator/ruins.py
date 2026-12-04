"""Castle Town ruins: the walled town between the moat and the field, in ruins.

Reference (BOTW): a ring of broken town walls outside the moat, roofless stone house shells
with jagged tops, rubble, a central plaza, dead trees; the main road runs straight south
from the castle bridge through the town gate.
"""
import numpy as np

WALLS = ["stone_bricks", "cracked_stone_bricks", "mossy_stone_bricks", "cobblestone", "mossy_cobblestone"]
RUBBLE = ["cobblestone", "mossy_cobblestone", "gravel", "cracked_stone_bricks", "andesite"]


def _pick(rng, opts):
    return opts[int(rng.integers(0, len(opts)))]


def house_shell(w, site, x, z, hx, hz, rng):
    """Roofless broken house: 1-thick walls with jagged tops, a doorway, scattered rubble."""
    g = min(site.ground(x + a, z + b) for a in (-hx, hx) for b in (-hz, hz))
    w.fill(x - hx, g - 3, z - hz, x + hx, g, z + hz, "cobblestone")          # foundation
    full_h = int(rng.integers(5, 10))
    for a in range(-hx, hx + 1):
        for b in range(-hz, hz + 1):
            if abs(a) != hx and abs(b) != hz:
                continue
            # jagged: height falls off along the wall with noise, some walls mostly gone
            hh = int(full_h * (0.35 + 0.65 * rng.random() ** 0.6))
            if rng.random() < 0.12:
                hh = int(rng.integers(0, 2))
            for y in range(g + 1, g + 1 + hh):
                w.set_block(x + a, y, z + b, _pick(rng, WALLS))
    # doorway on a random side
    side = int(rng.integers(0, 4))
    dx, dz = [(0, hz), (0, -hz), (hx, 0), (-hx, 0)][side]
    w.fill(x + dx, g + 1, z + dz, x + dx, g + 3, z + dz, "air")
    # window holes
    for _ in range(2):
        a = int(rng.integers(-hx + 1, hx)); b = hz if rng.random() < 0.5 else -hz
        w.set_block(x + a, g + 3, z + b, "air")
    # fallen roof rubble inside
    for _ in range(int(hx * hz * 0.8)):
        a, b = int(rng.integers(-hx + 1, hx)), int(rng.integers(-hz + 1, hz))
        w.set_block(x + a, g + 1, z + b, _pick(rng, RUBBLE))
    # occasional surviving roof fragment (dark slab pieces at the top corner)
    if rng.random() < 0.3:
        w.fill(x - hx, g + full_h, z - hz, x - hx + 2, g + full_h, z + hz, "deepslate_tile_slab")


def rubble_pile(w, site, x, z, r, rng):
    for a in range(-r, r + 1):
        for b in range(-r, r + 1):
            d = a * a + b * b
            if d <= r * r and rng.random() < 0.7:
                g = site.ground(x + a, z + b)
                hh = max(1, int((r - np.sqrt(d)) * 0.6 + rng.random()))
                w.fill(x + a, g + 1, z + b, x + a, g + hh, z + b, _pick(rng, RUBBLE))


def dead_tree(w, site, x, z, rng):
    g = site.ground(x, z)
    h = int(rng.integers(4, 8))
    w.fill(x, g + 1, z, x, g + h, z, "dark_oak_log")
    for _ in range(int(rng.integers(2, 4))):
        dx, dz = [(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(0, 4))]
        yb = g + int(rng.integers(h // 2, h + 1))
        for k in range(1, int(rng.integers(2, 4))):
            w.set_block(x + dx * k, yb + k // 2, z + dz * k, "dark_oak_log")


def ring_wall(w, site, radius, height, rng, gap_every=0.5, thick=2, road_half=6):
    """Broken circular town wall at `radius` from the castle centre, with breaches and towers."""
    cx, cz = site.cx, site.cz
    n = int(2 * np.pi * radius)
    breach = rng.random(n // 12 + 1) < 0.28
    th_ = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for i, t in enumerate(th_):
        if breach[i // 12]:
            continue
        for k in range(thick):
            x = int(round(cx + (radius + k) * np.cos(t))); z = int(round(cz + (radius + k) * np.sin(t)))
            if not (0 <= x < site.top.shape[1] and 0 <= z < site.top.shape[0]):
                continue
            if abs(x - cx) <= road_half and z > cz:
                continue                                        # town gate on the road
            if site.ground(x, z) < site.sea:
                continue
            g = site.ground(x, z)
            hh = height if rng.random() > 0.15 else int(height * rng.random())
            w.fill(x, g - 2, z, x, g + hh, z, _pick(rng, WALLS[:3]))
            if k == thick - 1 and hh == height and i % 2 == 0:
                w.set_block(x, g + hh + 1, z, "stone_brick_wall")
    # towers on the ring
    for t in np.linspace(0, 2 * np.pi, 14, endpoint=False) + 0.11:
        x = int(round(cx + radius * np.cos(t))); z = int(round(cz + radius * np.sin(t)))
        if not (3 <= x < site.top.shape[1] - 3 and 3 <= z < site.top.shape[0] - 3) or site.ground(x, z) < site.sea:
            continue
        if abs(x - cx) <= road_half + 4 and z > cz:
            continue
        g = site.ground(x, z)
        hh = height + int(rng.integers(3, 9))
        if rng.random() < 0.4:
            hh = height - 2                                     # collapsed tower stump
        w.fill(x - 3, g - 2, z - 3, x + 3, g + hh, z + 3, _pick(rng, WALLS[:3]))
        w.fill(x - 2, g + 1, z - 2, x + 2, g + hh, z + 2, "air")
    # town gate towers flanking the road
    gz = int(round(cz + np.sqrt(max(radius ** 2 - 0, 0))))
    if gz < site.top.shape[0] - 4:
        for sx in (-1, 1):
            x = cx + sx * (road_half + 4); g = site.ground(x, gz)
            w.fill(x - 3, g - 2, gz - 3, x + 3, g + height + 8, gz + 3, "stone_bricks")
            w.fill(x - 2, g + height + 9, gz - 2, x + 2, g + height + 9, gz + 2, "deepslate_tiles")


def plaza(w, site, x, z, r, rng):
    """Circular paved plaza with a broken fountain in the middle."""
    for a in range(-r, r + 1):
        for b in range(-r, r + 1):
            if a * a + b * b <= r * r:
                g = site.ground(x + a, z + b)
                w.set_block(x + a, g, z + b, "stone_bricks" if rng.random() < 0.6 else
                            ("cracked_stone_bricks" if rng.random() < 0.6 else "gravel"))
    g = site.ground(x, z)
    for a in range(-4, 5):
        for b in range(-4, 5):
            d = a * a + b * b
            if 9 <= d <= 17 and rng.random() < 0.85:
                w.set_block(x + a, g + 1, z + b, "stone_bricks")
            elif d < 9:
                w.set_block(x + a, g, z + b, "water")
    w.fill(x, g + 1, z, x, g + int(rng.integers(2, 5)), z, "chiseled_stone_bricks")


def build_ruins(w, site, seed=31, town_r_in=None, town_r_out=None, n_houses=70):
    """Scatter the town between the outer moat bank and the ring wall."""
    rng = np.random.default_rng(seed)
    cx, cz = site.cx, site.cz
    hgt, wid = site.top.shape
    r_in = town_r_in or site.base_r[0] + 34
    r_out = town_r_out or r_in + 70
    ring_wall(w, site, r_out + 4, 8, rng, road_half=site.road_half + 2)
    # plaza on the road, just south of the bridge bank
    pz = min(int(cz + r_in + 18), hgt - 20)
    plaza(w, site, cx, pz, 13, rng)
    placed = 0
    tries = 0
    while placed < n_houses and tries < n_houses * 20:
        tries += 1
        t = rng.uniform(0, 2 * np.pi); r = rng.uniform(r_in, r_out)
        x = int(round(cx + r * np.cos(t))); z = int(round(cz + r * np.sin(t)))
        hx, hz = int(rng.integers(3, 6)), int(rng.integers(3, 6))
        if not (hx + 2 <= x < wid - hx - 2 and hz + 2 <= z < hgt - hz - 2):
            continue
        if abs(x - cx) <= site.road_half + hx + 3 and z > cz:   # keep the main road clear
            continue
        if abs(x - cx) <= 16 + hx and abs(z - pz) <= 16 + hz:   # keep the plaza clear
            continue
        if min(site.ground(x + a, z + b) for a in (-hx, hx) for b in (-hz, hz)) <= site.sea:
            continue
        house_shell(w, site, x, z, hx, hz, rng); placed += 1
        if rng.random() < 0.5:
            rubble_pile(w, site, x + int(rng.integers(-hx - 4, hx + 5)), z + int(rng.integers(-hz - 4, hz + 5)),
                        int(rng.integers(1, 4)), rng)
    for _ in range(40):
        t = rng.uniform(0, 2 * np.pi); r = rng.uniform(r_in - 10, r_out + 30)
        x = int(round(cx + r * np.cos(t))); z = int(round(cz + r * np.sin(t)))
        if 2 <= x < wid - 2 and 2 <= z < hgt - 2 and site.ground(x, z) > site.sea and not (abs(x - cx) <= 7 and z > cz):
            dead_tree(w, site, x, z, rng)
    return {"houses": placed, "plaza": (cx, pz), "ring_r": r_out + 4}
