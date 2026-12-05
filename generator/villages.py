"""Rough village placeholders from data/placeholders.json templates.

Two steps so they fit the existing pipeline:
  flatten_pad()  - heightfield pass (before painting): level a disc, set its surface block
  build_village() - after painting: scatter simple houses (hollow box, door facing the centre,
                    stepped gable roof), a central plaza and lamp posts.
A later pass replaces these with real builds.
"""
import numpy as np


def flatten_pad(top, tid, sid, ids, cx, cz, tmpl, blend=8):
    h, w = top.shape
    r = tmpl["pad_radius"]
    z0, z1, x0, x1 = max(cz - r - blend, 0), min(cz + r + blend + 1, h), max(cx - r - blend, 0), min(cx + r + blend + 1, w)
    zz, xx = np.mgrid[z0:z1, x0:x1]
    d = np.hypot(xx - cx, zz - cz)
    h0 = int(np.median(top[z0:z1, x0:x1][d <= r]))
    sub = top[z0:z1, x0:x1]
    t = np.clip((d - r) / blend, 0, 1)
    sub[:] = np.where(d <= r, h0, np.rint(h0 * (1 - t) + sub * t)).astype(sub.dtype)
    tid[z0:z1, x0:x1][d <= r] = ids(tmpl["pad_block"])
    sid[z0:z1, x0:x1][d <= r] = ids("dirt")
    return {"cx": cx, "cz": cz, "y": h0, "tmpl": tmpl}


def _house(w, x, z, y, sx, sz, hgt, wall, roof, door_dir):
    hx, hz = sx // 2, sz // 2
    w.fill(x - hx, y - 2, z - hz, x + hx, y, z + hz, "cobblestone")
    w.fill(x - hx, y + 1, z - hz, x + hx, y + hgt, z + hz, wall)
    w.fill(x - hx + 1, y + 1, z - hz + 1, x + hx - 1, y + hgt, z + hz - 1, "air")
    # roof ridge runs along the longer side
    along_x = sx >= sz
    span = (hz if along_x else hx) + 1
    for i in range(span + 1):
        yy = y + hgt + 1 + i
        if along_x:
            a, b = z - hz - 1 + i, z + hz + 1 - i
            if a > b: break
            w.fill(x - hx - 1, yy, a, x + hx + 1, yy, b, roof)
        else:
            a, b = x - hx - 1 + i, x + hx + 1 - i
            if a > b: break
            w.fill(a, yy, z - hz - 1, b, yy, z + hz + 1, roof)
    dx, dz = door_dir
    px, pz = x + dx * hx, z + dz * hz
    w.fill(px, y + 1, pz, px, y + 2, pz, "air")
    wx, wz = (x + (hx if dz else 0) * 0, z)
    for k in (-1, 1):                                       # a window either side
        qx = x + (k * (hx - 1) if dz else dx * hx); qz = z + (dz * hz if dz else k * (hz - 1))
        if (qx, qz) != (px, pz):
            w.set_block(qx, y + 2, qz, "glass_pane")


def build_village(w, v, seed=3):
    rng = np.random.default_rng(seed + v["cx"] * 7 + v["cz"])
    t = v["tmpl"]; cx, cz, y = v["cx"], v["cz"], v["y"]
    wall, roof = t["wall"], ("moss_block" if t["roof"].endswith("_leaves") else t["roof"])
    r = t["pad_radius"]; sx0, sz0 = t["building_size"]; hgt = t["height"]
    # plaza + well
    w.fill(cx - 2, y, cz - 2, cx + 2, y, cz + 2, "cobblestone")
    w.fill(cx - 1, y, cz - 1, cx + 1, y, cz + 1, "water")
    for a in (-2, 2):
        for b in (-2, 2):
            w.fill(cx + a, y + 1, cz + b, cx + a, y + 3, cz + b, "oak_fence")
    placed, boxes, tries = 0, [], 0
    while placed < t["buildings"] and tries < 400:
        tries += 1
        ang = rng.uniform(0, 2 * np.pi); rad = rng.uniform(7, r - max(sx0, sz0) / 2 - 1)
        sx = sx0 + int(rng.integers(0, 3)) | 1; sz = sz0 + int(rng.integers(0, 3)) | 1
        x, z = int(cx + rad * np.cos(ang)), int(cz + rad * np.sin(ang))
        if any(abs(x - bx) < (sx + bsx) // 2 + 3 and abs(z - bz) < (sz + bsz) // 2 + 3 for bx, bz, bsx, bsz in boxes):
            continue
        if abs(x - cx) < sx // 2 + 4 and abs(z - cz) < sz // 2 + 4:
            continue
        if abs(x - cx) > abs(z - cz):
            door = (-int(np.sign(x - cx)), 0)
        else:
            door = (0, -int(np.sign(z - cz)))
        _house(w, x, z, y, sx, sz, hgt, wall, roof, door); boxes.append((x, z, sx, sz)); placed += 1
    for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):    # lamp posts at the pad edge
        x, z = int(cx + (r - 1) * np.cos(a)), int(cz + (r - 1) * np.sin(a))
        w.fill(x, y + 1, z, x, y + 3, z, "oak_fence"); w.set_block(x, y + 4, z, "lantern")
    return placed


def snap_pad(top, cx, cz, r, sea, maxd=90, need=0.93, avoid=None, wl=None, relief=14):
    """Nearest spot to (cx, cz) where a disc of radius r (plus a blend margin) lies >= `need` dry and
    inside the array; landmark positions are only approximate, so villages move to dry land.
    `avoid` = (x, z, radius) keep-out disc (e.g. the castle town) the whole pad must stay clear of.
    `wl` = optional per-column water level array (real elevation: lakes sit above sea level);
    `relief` = largest height range allowed across the pad."""
    h, w = top.shape
    m = r + 10
    best = None
    for d in range(0, maxd + 1, 3):
        for a in np.linspace(0, 2 * np.pi, max(1, int(d * 0.8)), endpoint=False):
            x, z = int(cx + d * np.cos(a)), int(cz + d * np.sin(a))
            if not (m <= x < w - m and m <= z < h - m):
                continue
            if avoid and np.hypot(x - avoid[0], z - avoid[1]) < avoid[2] + r + 6:
                continue
            zz, xx = np.mgrid[z - r:z + r + 1:3, x - r:x + r + 1:3]
            dd = np.hypot(xx - x, zz - z) <= r
            sub = top[z - r:z + r + 1:3, x - r:x + r + 1:3]
            lvl = sea if wl is None else np.maximum(wl[z - r:z + r + 1:3, x - r:x + r + 1:3], 0)
            lvl = lvl[dd] if np.ndim(lvl) else lvl
            if (sub[dd] > lvl + 2).mean() >= need and np.ptp(sub[dd]) <= relief:
                return x, z
    return None
