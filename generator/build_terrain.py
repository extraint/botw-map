#!/usr/bin/env python3
"""Terrain pass: turn the traced masks into a block world (placeholder heights).

  python3 generator/build_terrain.py <out_world_dir> [--scale 4] [--window x0 y0 x1 y1] [--preview img.png]

Heights are a rough proxy from terrain class (no real elevation data yet), blurred and
upsampled so slopes are smooth. One source pixel = --scale blocks.
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from world_writer import World
from castle import build_castle_complex
from castle_site import shape_castle_site, plant_trees, town_paths
import malice, ruins, villages as villages_mod
from render_elevation import elevation
from render_3d import render_views


def box_blur(a, r, n=2):
    k = 2 * r + 1
    for _ in range(n):
        p = np.pad(a, r, mode="edge")
        c = np.cumsum(np.cumsum(p, 0), 1)
        c = np.pad(c, ((1, 0), (1, 0)))
        a = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
    return a


def upsample(a, s, resample):
    h, w = a.shape
    return np.array(Image.fromarray(a.astype(np.float32), "F").resize((w * s, h * s), resample))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--window", type=int, nargs=4, default=[170, 110, 310, 270], metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--preview", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--villages", action="store_true", help="add rough village placeholders for landmarks inside the window")
    ap.add_argument("--name", default="botw_terrain", help="world name shown in the Minecraft menu")
    ap.add_argument("--dump", default=None, help="pickle the in-memory world here for quick re-rendering")
    ap.add_argument("--castle", action="store_true", help="flatten a pad and build Hyrule Castle at its landmark")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data, "regions.json")))
    pal = json.load(open(os.path.join(a.data, "palette.json")))
    T = meta["terrain_classes"]; R = meta["region_ids"]
    x0, y0, x1, y1 = a.window; S = a.scale
    sl = (slice(y0, y1), slice(x0, x1))
    ter = np.array(Image.open(os.path.join(a.data, "masks/terrain.png")))[sl].astype(int)
    land = (np.array(Image.open(os.path.join(a.data, "masks/land.png"))) > 0)[sl]
    reg = np.array(Image.open(os.path.join(a.data, "masks/region_ids.png")))[sl].astype(int)
    sea_i = T.index("sea")
    ter = np.where(land, ter, sea_i)  # outside the playable area is open water

    cls_default = pal["classes"]
    base = np.array([cls_default[T[i]]["base"] for i in range(len(T))], float)[ter]
    hsrc = box_blur(base, 3, 2)
    rng = np.random.default_rng(a.seed)
    noise = upsample(box_blur(rng.normal(0, 3, ter.shape), 1, 1), S, Image.BICUBIC)
    H = upsample(hsrc, S, Image.BICUBIC) + noise
    top = np.clip(np.rint(H), -60, 300).astype(int)

    tb = np.kron(ter, np.ones((S, S), int)); rb = np.kron(reg, np.ones((S, S), int))
    h, w = top.shape
    w_ = World(a.out, name=a.name, spawn=(w // 2, int(top[h // 2, w // 2]) + 2, h // 2))
    sea = pal["sea_level"]

    # surface/sub block per (class, region)
    cache = {}
    def ids(ci, ri):
        k = (ci, ri)
        if k not in cache:
            d = dict(cls_default[T[ci]]); d.update(pal["region_overrides"].get(R[ri], {}).get(T[ci], {}))
            cache[k] = (w_._id(d["surface"]), w_._id(d["sub"]))
        return cache[k]
    tid = np.zeros((h, w), np.uint16); sid = np.zeros((h, w), np.uint16)
    for ci, ri in {(c, r) for c, r in zip(tb.ravel(), rb.ravel())}:
        m = (tb == ci) & (rb == ri); t_, s_ = ids(ci, ri); tid[m] = t_; sid[m] = s_

    castle = None
    if a.castle:
        lm = {l["id"]: l for l in json.load(open(os.path.join(a.data, "landmarks.json")))["landmarks"]}["hyrule_castle"]
        ccx, ccz = (lm["x"] - x0) * S, (lm["y"] - y0) * S
        nm = lambda b: w_._id("minecraft:" + b)
        site = shape_castle_site(top, tid, sid, nm, ccx, ccz, sea)    # tiered mount, moat, shore, road
        yy, xx = np.mgrid[0:h, 0:w]
        road = (np.abs(xx - ccx) <= site.road_half + 2) & (yy > ccz)
        site.pools = malice.carpets(top, tid, nm, site, inner=site.base_r[0] + 30, outer=site.base_r[0] + 110,
                                    protect=road)
        town_paths(top, tid, nm, site)
        castle = (ccx, ccz, site.summit)
    vlist = []
    if a.villages:
        tm = json.load(open(os.path.join(a.data, "placeholders.json")))["templates"]
        nmv = lambda b: w_._id("minecraft:" + b)
        for l in json.load(open(os.path.join(a.data, "landmarks.json")))["landmarks"]:
            if l["kind"] == "castle" or not l["template"].startswith("village_"):
                continue
            vx, vz = (l["x"] - x0) * S, (l["y"] - y0) * S
            if not (40 <= vx < w - 40 and 40 <= vz < h - 40):
                continue          # landmark outside this window: belongs to another region's build
            keepout = (castle[0], castle[1], site.base_r[0] + 34 + 70 + 6) if castle else None   # castle town ring
            spot = villages_mod.snap_pad(top, vx, vz, tm[l["template"]]["pad_radius"], sea, avoid=keepout)
            if spot is None:
                print("village skipped (no dry spot near):", l["name"]); continue
            vlist.append((l["name"], villages_mod.flatten_pad(top, tid, sid, nmv, spot[0], spot[1], tm[l["template"]])))
    n = 0
    for cz in range((h + 15) // 16):
        for cx in range((w + 15) // 16):
            sz, sx = slice(cz * 16, cz * 16 + 16), slice(cx * 16, cx * 16 + 16)
            def pad(arr, fill):
                b = np.full((16, 16), fill, arr.dtype); sub = arr[sz, sx]; b[:sub.shape[0], :sub.shape[1]] = sub; return b
            rk = pad(site.rock, False) if castle else None
            w_.paint_chunk(cx, cz, pad(top, sea - 8), pad(tid, w_._id("minecraft:water")), pad(sid, w_._id("minecraft:sand")), sea,
                           rock=rk)
            n += 1
    for nm_, v in vlist:
        print("village", nm_, (v["cx"], v["y"], v["cz"]), villages_mod.build_village(w_, v), "houses")
    print(f"window {a.window} scale {S} -> {w}x{h} blocks, {n} chunks; height {top.min()}..{top.max()}")
    if castle:
        info = build_castle_complex(w_, site)
        print("castle at", castle, {k: v for k, v in info.items()})
        print("ruins", ruins.build_ruins(w_, site))
        print("tier trees", plant_trees(w_, site))
        # malice: two leaning monoliths (east/west of the keep), spikes on the pools, crawling tendrils
        ccx, ccz = castle[0], castle[1]
        malice.monolith(w_, site, ccx - 70, ccz + 10, 70, 6, 4, (-0.35, 0.1), seed=1)
        malice.monolith(w_, site, ccx + 66, ccz - 6, 78, 5, 6, (0.3, -0.15), seed=2)
        malice.spikes(w_, site, site.pools, n=45)
        rng_m = np.random.default_rng(4); anchors = []
        for _ in range(70):     # cliff feet and wall bases around the mount
            t = rng_m.uniform(0, 2 * np.pi); k = int(rng_m.integers(0, 3))
            rr = site.r(k, t) + 1
            x, z = int(round(ccx + rr * np.cos(t))), int(round(ccz + rr * np.sin(t)))
            if abs(x - ccx) <= site.road_half + 2 and z > ccz:
                continue
            anchors.append((x, site.ground(x, z) + 1, z))
        print("tendril blocks", malice.tendrils(w_, anchors, steps=120, outward=None))
        if a.preview:
            cx_, cz_, y_ = castle; base = a.preview.rsplit(".", 1)[0]
            box = (cx_ - 130, cx_ + 130, y_ - 40, y_ + 120, cz_ - 130, cz_ + 130)
            elevation(w_, box, "z", base + "_south.png"); elevation(w_, box, "x", base + "_east.png")
            bz = info["bank_z"]
            approach = {"approach": ((cx_ + 3, site.ground(cx_, bz + 40) + 10, bz + 40), (cx_, site.summit, cz_ + 40)),
                        "town": ((cx_ + 150, site.ground0 + 40, cz_ + 230), (cx_, site.ground0 + 20, cz_ + 120))}
            render_views(w_, (cx_, site.ground0 + 10, cz_), 210, 190, base, dist=380, extra=approach)
        if a.dump:
            import pickle
            pickle.dump({"world": w_, "site": {k: v for k, v in site.__dict__.items() if not callable(v)},
                         "info": info}, open(a.dump, "wb"))
        w_.spawn = (ccx, site.ground(ccx, info["bank_z"] + 6) + 2, info["bank_z"] + 6)
    print("saved chunks:", w_.save())
    # spot checks (x, y, z, block) for verifying the saved world with the real server
    pts = []
    for zz, xx in rng.integers(0, [h, w], size=(12, 2)):
        zz, xx = int(zz), int(xx); y = int(top[zz, xx]); y = y if y >= sea else sea
        pts.append([xx, y, zz, w_.get_block(xx, y, zz)])   # from the built model: castle/ruins/malice may sit on the surface
    if castle:  # sample the castle volume (solid and air) straight from the model
        for _ in range(30):
            xx = int(castle[0] + rng.integers(-150, 151)); zz = int(castle[1] + rng.integers(-150, 151))
            yy = int(castle[2] + rng.integers(-40, 130))
            pts.append([xx, yy, zz, w_.get_block(xx, yy, zz)])
    json.dump(pts, open(a.out.rstrip("/") + "_checks.json", "w"))
    if a.preview:
        col = {"grass_block": (90, 180, 60), "moss_block": (40, 110, 40), "sand": (230, 215, 150), "stone": (125, 125, 125),
               "andesite": (150, 150, 150), "terracotta": (180, 100, 70), "coarse_dirt": (120, 85, 55), "snow_block": (250, 250, 250),
               "blackstone": (40, 35, 45), "nether_wart_block": (130, 20, 20), "crimson_nylium": (150, 30, 40), "dirt_path": (150, 120, 70), "stone_bricks": (120, 120, 120), "basalt": (70, 70, 75), "red_sandstone": (190, 100, 40), "gravel": (140, 135, 130), "cobblestone": (115, 115, 115), "dirt": (120, 85, 55), "moss_block": (40, 110, 40)}
        img = np.zeros((h, w, 3), np.uint8)
        for i, nme in enumerate(w_.names):
            m = tid == i
            if m.any(): img[m] = col.get(nme.split(":")[1], (255, 0, 255))
        shade = np.clip((top - sea) / 60.0, 0, 1)[..., None] * 0.35 + 0.8
        img = np.clip(img * shade, 0, 255).astype(np.uint8)
        img[top < sea] = (40, 90, 200)
        Image.fromarray(img).save(a.preview)


if __name__ == "__main__":
    main()
