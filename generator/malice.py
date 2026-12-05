"""Malice: organic corruption for the castle site.

Keeps the existing concept (dark horns + red/crimson blocks) and adds:
  * ground carpets  - noise-shaped crimson pools on the surface (heightfield pass, before painting)
  * tendrils        - random walks that crawl over walls, cliffs and roofs, thickening into blobs,
                      branching, with glowing spots and amber "eyes"
  * spikes          - black leaning spikes around the pools
  * monoliths       - two huge leaning rock pillars with glowing spots, as in the Calamity shots
"""
import numpy as np

CORE = "nether_wart_block"
EDGE = "crimson_nylium"
DARK = "red_nether_bricks"
VEIN = "crimson_hyphae"
GLOW = "pearlescent_froglight"
EYE = "ochre_froglight"
SPIKE = "blackstone"
PILLAR = ["basalt", "blackstone", "polished_basalt", "deepslate"]


def _noise(rng, shape, cell):
    h, w = shape
    g = rng.random((h // cell + 3, w // cell + 3))
    yy, xx = np.mgrid[0:h, 0:w] / cell
    y0, x0 = yy.astype(int), xx.astype(int); fy, fx = yy - y0, xx - x0
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    return (g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx) * (1 - fy) + (g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx) * fy


def carpets(top, tid, ids, site, seed=21, inner=None, outer=None, protect=None):
    """Paint crimson pools on the ground between radius inner..outer (heightfield pass).

    Returns the pool mask so spikes can be placed on it."""
    rng = np.random.default_rng(seed)
    h, w = top.shape
    zz, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - site.cx, zz - site.cz)
    n = 0.65 * _noise(rng, (h, w), 22) + 0.35 * _noise(rng, (h, w), 7)
    band = (d >= inner) & (d <= outer) & (top > site.sea) & (top <= site.ground0 + 14)   # not up the hillsides
    if protect is not None:
        band &= ~protect
    core = band & (n > 0.67)
    edge = band & (n > 0.63) & ~core
    tid[core] = ids(CORE); tid[edge] = ids(EDGE)
    # a few pools up on the tiers too
    tiers = (d < site.base_r[0] - 8) & (n > 0.74) & (top > site.sea)
    if protect is not None:
        tiers &= ~protect
    tid[tiers] = ids(CORE)
    return core | tiers


_N6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


_MAL = {"minecraft:" + n for n in (CORE, EDGE, DARK, VEIN, GLOW, EYE)}


def _solid(w, x, y, z):
    b = w.get_block(x, y, z)
    return b != "minecraft:air" and b != "minecraft:water"


def _support(w, x, y, z):
    """Solid and not malice itself, so tendrils hug real surfaces instead of growing on each other."""
    b = w.get_block(x, y, z)
    return b != "minecraft:air" and b != "minecraft:water" and b not in _MAL


def tendrils(w, anchors, seed=5, steps=140, branch=0.04, up_bias=0.35, outward=None, max_rise=45):
    """Surface-crawling random walks from anchor points.

    Each step moves to a neighbouring air cell that touches a solid block, preferring up and
    (optionally) away from `outward` (x, z). Leaves a vein; sometimes swells into a blob with a
    glowing spot or an eye."""
    rng = np.random.default_rng(seed)
    placed = 0
    stack = [(int(x), int(y), int(z), steps) for x, y, z in anchors]
    moves = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
    while stack:
        x, y, z, n = stack.pop()
        y_lim = y + max_rise
        for _ in range(n):
            cands, wts = [], []
            for dx, dy, dz in moves:
                nx, ny, nz = x + dx, y + dy, z + dz
                if ny > y_lim or _solid(w, nx, ny, nz):
                    continue
                if not any(_support(w, nx + a, ny + b, nz + c) for a, b, c in _N6):
                    continue
                wt = 1.0 + up_bias * dy + (0.3 if dy == 0 else 0)
                if outward is not None:
                    ox, oz = outward
                    wt += 0.25 * np.sign((nx - ox) * dx + (nz - oz) * dz)
                cands.append((nx, ny, nz)); wts.append(max(wt, 0.05))
            if not cands:
                break
            p = np.array(wts) / sum(wts)
            x, y, z = cands[int(rng.choice(len(cands), p=p))]
            r = rng.random()
            w.set_block(x, y, z, VEIN if r < 0.55 else (CORE if r < 0.85 else DARK)); placed += 1
            if rng.random() < 0.05:            # swell into a blob
                rad = int(rng.integers(1, 3))
                for a in range(-rad, rad + 1):
                    for b in range(-rad, rad + 1):
                        for c in range(-rad, rad + 1):
                            if a * a + b * b + c * c <= rad * rad + 1 and not _solid(w, x + a, y + b, z + c):
                                if any(_support(w, x + a + e, y + b + f, z + c + g) for e, f, g in _N6):
                                    w.set_block(x + a, y + b, z + c, CORE if rng.random() < 0.7 else EDGE); placed += 1
                w.set_block(x, y, z, EYE if rng.random() < 0.4 else GLOW)
            elif rng.random() < 0.025:
                w.set_block(x, y, z, GLOW)
            if rng.random() < branch and n > 30:
                stack.append((x, y, z, n // 2))
    return placed


def spike(w, x, yb, z, h, lean, rng):
    """A black leaning spike: tapered column bending in direction `lean` (dx, dz)."""
    r0 = max(1.0, h / 7)
    for i in range(h):
        t = i / h
        r = r0 * (1 - t) + 0.3
        ox, oz = lean[0] * (t ** 1.5) * h * 0.35, lean[1] * (t ** 1.5) * h * 0.35
        ri = int(np.ceil(r))
        for a in range(-ri, ri + 1):
            for b in range(-ri, ri + 1):
                if a * a + b * b <= r * r + 0.3:
                    w.set_block(int(round(x + ox)) + a, yb + i, int(round(z + oz)) + b, SPIKE)


def spikes(w, site, pool_mask, n=40, seed=9):
    rng = np.random.default_rng(seed)
    zs, xs = np.nonzero(pool_mask)
    if len(xs) == 0:
        return 0
    for k in rng.choice(len(xs), size=min(n, len(xs)), replace=False):
        x, z = int(xs[k]), int(zs[k])
        a = np.arctan2(z - site.cz, x - site.cx) + rng.normal(0, 0.5)
        spike(w, x, site.ground(x, z) - 2, z, int(rng.integers(6, 16)), (np.cos(a), np.sin(a)), rng)
    return n


def monolith(w, site, x, z, height, half_w, half_d, lean, seed=0):
    """Huge leaning rock pillar (blocky slab that tilts with height) with glowing spots."""
    rng = np.random.default_rng(seed)
    yb = site.ground(x, z) - 6
    for i in range(height):
        t = i / height
        ox, oz = lean[0] * t * height * 0.45, lean[1] * t * height * 0.45
        shrink = 1 - 0.35 * t
        hw, hd = max(2, int(half_w * shrink)), max(2, int(half_d * shrink))
        cx_, cz_ = int(round(x + ox)), int(round(z + oz))
        w.fill(cx_ - hw, yb + i, cz_ - hd, cx_ + hw, yb + i, cz_ + hd, PILLAR[(i // 4 + int(rng.integers(0, 2))) % len(PILLAR)])
        # glowing spots on the faces
        for _ in range(2):
            if rng.random() < 0.35:
                side = int(rng.integers(0, 4))
                fx = cx_ + (hw if side == 0 else -hw if side == 1 else int(rng.integers(-hw, hw + 1)))
                fz = cz_ + (hd if side == 2 else -hd if side == 3 else int(rng.integers(-hd, hd + 1)))
                w.set_block(fx, yb + i, fz, GLOW)
    # jagged broken top
    for _ in range(10):
        t = 1.0
        cx_, cz_ = int(round(x + lean[0] * height * 0.45)), int(round(z + lean[1] * height * 0.45))
        hx, hz = int(rng.integers(-half_w // 2, half_w // 2 + 1)), int(rng.integers(-half_d // 2, half_d // 2 + 1))
        w.fill(cx_ + hx, yb + height, cz_ + hz, cx_ + hx, yb + height + int(rng.integers(1, 6)), cz_ + hz, PILLAR[1])
    return yb + height
