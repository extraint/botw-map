"""Real BotW elevation for the block world.

Source: the Hyrule Main Field height map (data/elevation/main_field_lod5_hght.png, ZeldaMods wiki,
CC BY-SA 3.0).  Its 1024x1024 grey values map to metres (Y = 3.07*grey + 22, fitted against ~1080
object-map elevations) and its frame is centred on the game origin at 15.625 units/pixel.

The world is a compressed copy of Hyrule (S blocks per traced-map pixel => about 6 game units per
block at S=4); heights are compressed by the same factor, so slopes keep their real proportions:

    y = sea + (Y_metres - sea_m) / metres_per_block

`build_elevation()` returns the block heightfield plus per-column water levels (open sea, flat
lake surfaces) so lakes can sit above sea level.  Rivers are not carved yet.
"""
import json, os
from collections import deque
import numpy as np
from PIL import Image


def box_blur(a, r, n=2):
    k = 2 * r + 1
    for _ in range(n):
        p = np.pad(a, r, mode="edge")
        c = np.cumsum(np.cumsum(p, 0), 1)
        c = np.pad(c, ((1, 0), (1, 0)))
        a = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
    return a


def _noise(rng, shape, cell):
    h, w = shape
    g = rng.random((h // cell + 3, w // cell + 3))
    yy, xx = np.mgrid[0:h, 0:w] / cell
    y0, x0 = yy.astype(int), xx.astype(int); fy, fx = yy - y0, xx - x0
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    return (g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx) * (1 - fy) + (g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx) * fy


def label(mask):
    """4-connected component labels (0 = background) of a boolean array."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32); n = 0
    for y, x in zip(*np.nonzero(mask)):
        if lab[y, x]:
            continue
        n += 1; lab[y, x] = n; q = deque([(y, x)])
        while q:
            a, b = q.popleft()
            for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= c < H and 0 <= d < W and mask[c, d] and not lab[c, d]:
                    lab[c, d] = n; q.append((c, d))
    return lab, n


class Elevation:
    def __init__(self, data="data"):
        self.p = json.load(open(os.path.join(data, "elevation/params.json")))
        self.img = Image.fromarray(np.array(Image.open(os.path.join(data, "elevation/main_field_lod5_hght.png")).convert("L"), np.float32), "F")
        self.mw, self.mh = self.p["map_px"]

    def grey(self, x0, y0, x1, y1, size):
        """Bicubic-resampled grey values over the traced-map pixel rectangle [x0,x1) x [y0,y1) as a (size[1], size[0]) array."""
        hx, hz = self.p["map_half_extent"]; c = self.p["center_px"]; u = self.p["units_per_px"]
        ux = lambda px: ((px / self.mw * 2 - 1) * hx) / u + c
        vz = lambda py: ((py / self.mh * 2 - 1) * hz) / u + c
        return np.array(self.img.resize(size, Image.BICUBIC, box=(ux(x0), vz(y0), ux(x1), vz(y1))))

    def metres(self, grey):
        return self.p["m_per_grey"] * np.clip(grey, 0, 255) + self.p["m_offset"]


def build_elevation(data, window, S, ter, land, T, sea, seed=1):
    """Heightfield for `window` (traced-map pixels) at S blocks/pixel.

    `ter`/`land` are the *full-map* class and land masks.  Returns a dict:
      top   int block heights      wl    int water level per column (0 = dry)
      ocean, lake  bool block masks      mpb   game metres per block
    """
    el = Elevation(data); p = el.p
    x0, y0, x1, y1 = window
    mpb = 12000.0 / (el.mw * S)                       # game units (~metres) per block
    # --- pixel-level water bodies from the whole map --------------------------------------------
    Ypx = el.metres(el.grey(0, 0, el.mw, el.mh, (el.mw, el.mh)))
    water = (ter == T.index("sea")) | (~land)
    lab, n = label(water)
    sizes = np.bincount(lab.ravel(), minlength=n + 1); sizes[0] = 0
    ocean_lab = int(sizes.argmax())
    ocean_px = lab == ocean_lab
    lake_lv = np.zeros(ter.shape, np.float32)          # lake surface in metres, 0 = none
    for k in range(1, n + 1):
        if k == ocean_lab or sizes[k] < 20:
            continue
        m = lab == k
        lvl = np.percentile(Ypx[m], p["lake_level_percentile"])
        lake_lv[m & (Ypx <= lvl + p["lake_tolerance_m"])] = lvl
    # --- block-level fields -------------------------------------------------------------------
    sl = (slice(y0, y1), slice(x0, x1))
    big = lambda a: np.kron(a, np.ones((S, S), a.dtype))
    ocean = box_blur(big(ocean_px[sl].astype(np.float32)), S, 2) > 0.5
    lakes_raw = big((lake_lv[sl] > 0).astype(np.float32))
    lake = box_blur(lakes_raw, S, 2) > 0.5
    lvw = box_blur(big(lake_lv[sl]), S, 2) / np.maximum(box_blur(lakes_raw, S, 2), 1e-3)
    lake &= lvw > 0
    lake_level = np.where(lake, np.rint(sea + (lvw - p["sea_m"]) / mpb), 0).astype(int)

    size = ((x1 - x0) * S, (y1 - y0) * S)
    Hm = el.metres(el.grey(x0, y0, x1, y1, size))
    Hf = sea + (Hm - p["sea_m"]) / mpb
    # the height map is clipped to a flat floor over open sea; the traced coast can sit seaward of the
    # real one, so floor-level columns near the ocean are sea too (instead of a dry plain just below sea level)
    ocean |= (Hm <= p["sea_clip_m"]) & (box_blur(ocean.astype(float), 24, 2) > 0.02)

    # --- surface detail: more broken ground on rock than on plains -------------------------------
    rng = np.random.default_rng(seed)
    tb = big(ter[sl].astype(np.int32))
    rocky = np.isin(tb, [T.index(n_) for n_ in ("rock", "palerock", "orange", "brown", "brown2", "snow")]).astype(float)
    rough = box_blur(rocky, 3, 2)
    h, w = Hf.shape
    detail = (_noise(rng, (h, w), 7) - 0.5) * 2.0 + (_noise(rng, (h, w), 3) - 0.5) * 1.0
    Hf = Hf + detail * (0.35 + 1.5 * rough)

    Hf = np.where(ocean | lake, Hf, np.maximum(Hf, sea + 0.5))      # dry land never dips under the sea datum
    # --- sea floor: shelf that deepens away from the shore -------------------------------------
    inner = box_blur(ocean.astype(float), 18, 3)
    depth = 3 + 22 * np.clip((inner - 0.55) / 0.4, 0, 1)
    Hf = np.where(ocean, np.minimum(Hf, sea - depth), Hf)
    # --- lakes: flat surface, basin deepens towards the middle -----------------------------------
    linner = box_blur(lake.astype(float), 5, 2)
    bed = lake_level - 2 - 7 * np.clip((linner - 0.55) / 0.4, 0, 1)
    Hf = np.where(lake, np.minimum(Hf, bed), Hf)

    top = np.clip(np.rint(Hf), -50, 310).astype(int)
    wl = np.zeros((h, w), int)
    near_ocean = box_blur(ocean.astype(float), 6, 2) > 0.08
    wl[near_ocean] = sea
    near_lake = box_blur(lake.astype(float), 3, 2) > 0.1
    # a lake's level wins over sea level where both claim a column
    lvn = np.where(lake, lake_level, 0)
    spread = box_blur(lvn.astype(float), 3, 2) / np.maximum(box_blur(lake.astype(float), 3, 2), 1e-3)
    wl = np.where(near_lake, np.rint(spread).astype(int), wl)
    return {"top": top, "wl": wl, "ocean": ocean, "lake": lake, "mpb": mpb}
