"""Terrain for the Hyrule Castle site: a tiered rock mount, moat, shoreline and approach road.

Reference (BOTW screenshots): the castle stands on stacked rock tiers with sheer grey cliffs
and grass caps; a moat rings the base; a straight road from the south crosses the moat to a
gatehouse at the cliff foot and climbs ramps through the tiers to the summit.

Works on the heightfield arrays used by build_terrain.py (indexed [z][x]):
  top  - surface y per column       tid - surface block id     sid - sub-surface block id
and returns a `Site` describing tiers, radii and the road for the castle/ruins builders.
"""
import numpy as np


class Site:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def ground(self, x, z):
        """Surface y at block (x, z) of the window (clamped)."""
        h, w = self.top.shape
        return int(self.top[min(max(int(z), 0), h - 1), min(max(int(x), 0), w - 1)])

    def r(self, k, theta):
        """Tier-k outline radius (0 = lowest tier, 2 = summit) at angle theta."""
        return float(self._radius(k, np.asarray(theta, float)))


def _fourier(rng, n_terms=7, amp=0.09):
    ks = np.arange(2, 2 + n_terms)
    a = rng.normal(0, amp, n_terms) / np.sqrt(ks / 2)
    ph = rng.uniform(0, 2 * np.pi, n_terms)
    return lambda th: (a * np.cos(ks * np.asarray(th, float)[..., None] + ph)).sum(-1)


def _value_noise(rng, shape, cell):
    h, w = shape
    g = rng.random((h // cell + 3, w // cell + 3))
    yy, xx = np.mgrid[0:h, 0:w] / cell
    y0, x0 = yy.astype(int), xx.astype(int); fy, fx = yy - y0, xx - x0
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx
    b = g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy  # 0..1


def shape_castle_site(top, tid, sid, ids, cx, cz, sea, seed=11, ground0=None):
    """Reshape terrain around (cx, cz). `ids(name)` maps a block name to the world's id.

    Returns a Site. Arrays are modified in place; the Site carries a `rock` mask (columns whose
    stone gets layered strata) and a `moat` mask (columns whose water surface is `sea`).
    `sea` is the castle's own water level (the moat surface); with real elevation it is taken from
    the lakes/field around the castle, and `ground0` is the height the tiers are stacked on.
    """
    rng = np.random.default_rng(seed)
    h, w = top.shape
    zz, xx = np.mgrid[0:h, 0:w]
    dx, dz = xx - cx, zz - cz
    d = np.hypot(dx, dz)
    th = np.arctan2(dz, dx)  # +z (south) is +pi/2

    if ground0 is None:
        ground0 = int(np.median(top[max(0, cz - 10):cz + 10, max(0, cx - 10):cx + 10]))
    ground0 = int(ground0)
    # tier tops relative to the old pad height (summit keeps the existing y_pad = ground + 34)
    summit = ground0 + 34
    tiers_y = [ground0 + 12, ground0 + 23, summit]
    base_r = [118, 92, 64]                       # lowest -> summit
    outl = [_fourier(rng, amp=a) for a in (0.07, 0.08, 0.06)]

    # rugged edge noise so cliff lines are not smooth curves
    edge_n = (_value_noise(rng, (h, w), 9) - 0.5) * 9 + (_value_noise(rng, (h, w), 3) - 0.5) * 3

    def radius(k, theta):
        return base_r[k] * (1 + outl[k](theta))

    r_k = [radius(k, th) + edge_n for k in range(3)]

    new = top.astype(float).copy()
    rock = np.zeros((h, w), bool)
    # ledges: a narrow intermediate bench just outside each tier edge, on part of the perimeter
    ledge_on = _value_noise(rng, (h, w), 40) > 0.55
    ledge_w = 3 + 4 * _value_noise(rng, (h, w), 20)
    tier_noise = (_value_noise(rng, (h, w), 14) - 0.5) * 2.5   # gentle undulation on tier tops

    lowest = d <= r_k[0]
    new[lowest] = tiers_y[0] + tier_noise[lowest]
    for k in (1, 2):
        m = d <= r_k[k]
        new[m] = tiers_y[k] + (tier_noise[m] * 0.6 if k == 2 else tier_noise[m])
        bench = (~m) & (d <= r_k[k] + ledge_w) & ledge_on & (d <= r_k[k - 1])
        new[bench] = (tiers_y[k] + tiers_y[k - 1]) / 2 + tier_noise[bench]
    summit_flat = d <= r_k[2] - 6
    new[summit_flat] = summit

    # moat ring around the lowest tier, with a sand/gravel shore on the outside bank
    moat_w = 20 + 6 * _fourier(rng, amp=0.5)(th)
    in_moat = (d > r_k[0]) & (d <= r_k[0] + moat_w)
    new[in_moat] = sea - 6 + 2 * _value_noise(rng, (h, w), 6)[in_moat]
    shore = (d > r_k[0] + moat_w) & (d <= r_k[0] + moat_w + 6)
    new[shore] = np.minimum(new[shore], sea + 1)
    # outer blend back to the field over 30 blocks
    blend = (d > r_k[0] + moat_w + 6) & (d <= r_k[0] + moat_w + 36)
    t = np.clip((d - (r_k[0] + moat_w + 6)) / 30, 0, 1)
    new[blend] = (sea + 1) * (1 - t[blend]) + top[blend] * t[blend]

    # approach road from the south: straight corridor x in [cx-4, cx+4]
    south = np.pi / 2
    rs = [radius(k, south) for k in range(3)]
    gate1_z = int(cz + rs[0])                       # first gatehouse at the cliff foot
    bridge_y = sea + 3
    road = (np.abs(dx) <= 4) & (dz > 0)
    # ramp from the gate (bridge level) up to tier 1 top, then to tier 2, then summit
    ramp_pts = [(gate1_z, bridge_y), (int(cz + rs[1]) + 4, tiers_y[0]), (int(cz + rs[1]) - 2, tiers_y[1]),
                (int(cz + rs[2]) + 4, tiers_y[1]), (int(cz + rs[2]) - 4, summit)]
    zs = [p[0] for p in ramp_pts][::-1]; ys = [p[1] for p in ramp_pts][::-1]
    ramp = road & (zz <= gate1_z) & (zz >= int(cz + rs[2]) - 4)
    new[ramp] = np.interp(zz[ramp], zs, ys)
    # road beyond the moat to the window edge (ground level)
    outer_road = road & (d > r_k[0] + moat_w)

    new = np.rint(new).astype(int)
    # rock: cliff columns (big drop to any 4-neighbour) get stone surfaces and strata
    pad = np.pad(new, 1, mode="edge")
    drop = np.maximum.reduce([new - pad[:-2, 1:-1], new - pad[2:, 1:-1], new - pad[1:-1, :-2], new - pad[1:-1, 2:]])
    cliff = drop >= 3
    mount = d <= r_k[0] + 2
    rock[mount] = True

    top[:] = new
    G, D, S_, GR, ST, AN, SA, PATH, SB = (ids(n) for n in ("grass_block", "dirt", "stone", "gravel", "stone",
                                                          "andesite", "sand", "dirt_path", "stone_bricks"))
    # grass caps on tiers, stone on cliff tops and mount sub-surface
    tid[mount] = G; sid[mount] = S_
    tid[mount & cliff] = AN
    tid[summit_flat] = GR
    tid[in_moat] = GR; sid[in_moat] = SA
    tid[shore] = SA; sid[shore] = SA
    tid[ramp] = SB; sid[ramp] = S_
    tid[outer_road & ~in_moat] = PATH
    return Site(top=top, cx=cx, cz=cz, sea=sea, ground0=ground0, summit=summit, tiers_y=tiers_y,
                base_r=base_r, _radius=radius, r_south=rs, gate1_z=gate1_z, bridge_y=bridge_y,
                moat_w_south=float(moat_w[min(gate1_z + 1, h - 1), cx]) if gate1_z + 1 < h else 20.0,
                rock=rock, road_half=4, moat=in_moat)


def _tree(w, x, g, z, rng):
    """Small conifer: log trunk with a stepped cone of leaves (like the trees on the castle tiers)."""
    h = int(rng.integers(6, 10))
    w.fill(x, g + 1, z, x, g + h, z, "spruce_log")
    for i, r in enumerate(range(3, -1, -1)):
        y = g + h - 5 + i * 2
        for a in range(-r, r + 1):
            for b in range(-r, r + 1):
                if a * a + b * b <= r * r + 1 and (a or b or y > g + h):
                    w.set_block(x + a, y, z + b, "spruce_leaves")
                    if r > 1:
                        w.set_block(x + a, y + 1, z + b, "spruce_leaves") if a * a + b * b <= (r - 1) ** 2 else None
    w.set_block(x, g + h + 1, z, "spruce_leaves")


def plant_trees(w, site, n=90, seed=13):
    """Conifers on the grass caps of the tiers, kept clear of buildings and the road."""
    rng = np.random.default_rng(seed)
    hgt, wid = site.top.shape
    placed = tries = 0
    while placed < n and tries < n * 30:
        tries += 1
        t = rng.uniform(0, 2 * np.pi); k = int(rng.integers(0, 2))
        lo, hi = site.r(k + 1, t) + 4, site.r(k, t) - 4
        if hi - lo < 2:
            continue
        r = rng.uniform(lo, hi)
        x, z = int(round(site.cx + r * np.cos(t))), int(round(site.cz + r * np.sin(t)))
        if not (4 <= x < wid - 4 and 4 <= z < hgt - 4) or (abs(x - site.cx) <= site.road_half + 4 and z > site.cz):
            continue
        g = site.ground(x, z)
        if w.get_block(x, g, z) != "minecraft:grass_block":
            continue
        if any(w.get_block(x + a, g + y, z + b) != "minecraft:air"
               for a in (-3, 0, 3) for b in (-3, 0, 3) for y in (1, 5, 9)):
            continue
        _tree(w, x, g, z, rng); placed += 1
    return placed


def town_paths(top, tid, ids, site, seed=17):
    """Castle Town streets (heightfield pass): a ring street and radial lanes off the main road,
    worn dirt path with gravel and cobble patches."""
    rng = np.random.default_rng(seed)
    h, w = top.shape
    zz, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - site.cx, zz - site.cz); th = np.arctan2(zz - site.cz, xx - site.cx)
    r_ring = site.base_r[0] + 70
    wob = 3 * np.sin(th * 5 + 1.3)
    ring = np.abs(d - r_ring - wob) <= 1.5
    lanes = np.zeros((h, w), bool)
    for a in (np.pi / 2 - 0.9, np.pi / 2 + 0.9, 0.2, np.pi - 0.2):
        da = np.angle(np.exp(1j * (th - a)))
        lanes |= (np.abs(da * d) <= 1.5) & (d > site.base_r[0] + 32) & (d < r_ring + 40)
    m = (ring | lanes) & (top > site.sea)
    pick = rng.random((h, w))
    tid[m] = ids("dirt_path")
    tid[m & (pick < 0.18)] = ids("gravel")
    tid[m & (pick > 0.9)] = ids("cobblestone")
    return m
