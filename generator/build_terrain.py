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
    w_ = World(a.out, name="botw_terrain", spawn=(w // 2, int(top[h // 2, w // 2]) + 2, h // 2))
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

    n = 0
    for cz in range((h + 15) // 16):
        for cx in range((w + 15) // 16):
            sz, sx = slice(cz * 16, cz * 16 + 16), slice(cx * 16, cx * 16 + 16)
            def pad(arr, fill):
                b = np.full((16, 16), fill, arr.dtype); sub = arr[sz, sx]; b[:sub.shape[0], :sub.shape[1]] = sub; return b
            w_.paint_chunk(cx, cz, pad(top, sea - 8), pad(tid, w_._id("minecraft:water")), pad(sid, w_._id("minecraft:sand")), sea)
            n += 1
    print(f"window {a.window} scale {S} -> {w}x{h} blocks, {n} chunks; height {top.min()}..{top.max()}")
    print("saved chunks:", w_.save())
    # spot checks (x, y, z, block) for verifying the saved world with the real server
    pts = []
    for zz, xx in rng.integers(0, [h, w], size=(12, 2)):
        zz, xx = int(zz), int(xx); y = int(top[zz, xx]); nm = w_.names[int(tid[zz, xx])] if y >= sea else "minecraft:water"
        pts.append([xx, y if y >= sea else sea, zz, nm])
    json.dump(pts, open(a.out.rstrip("/") + "_checks.json", "w"))
    if a.preview:
        col = {"grass_block": (90, 180, 60), "moss_block": (40, 110, 40), "sand": (230, 215, 150), "stone": (125, 125, 125),
               "andesite": (150, 150, 150), "terracotta": (180, 100, 70), "coarse_dirt": (120, 85, 55), "snow_block": (250, 250, 250),
               "blackstone": (40, 35, 45), "basalt": (70, 70, 75), "red_sandstone": (190, 100, 40), "gravel": (140, 135, 130)}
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
