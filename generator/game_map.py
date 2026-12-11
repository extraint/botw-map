"""Surface, regions, water and roads from BotW's own map data (replaces the hand-traced biome masks).

Sources (data/game/, from objmap.zeldamods.org game_files):
  maptex_base.png  the in-game map texture, 3000x2500 px at 4 game units/px. It is drawn in one sepia
                   tone, so it cannot tell grass from sand, but it shows every river and lake (blue),
                   the road network (pale lines) and trees (dark stipple), and lava in red.
  field_areas.png  the game's FieldMapArea polygons rasterised (AreaNumber+1, 0 = outside the field)
  areas.json       AreaNumber -> area name and climate (HyrulePlain, HebraFrost, GerudoDesert, ...)

Surface type comes from the climate of each column plus its real height (snow lines) and slope;
water surfaces come from the heights under the mapped water, so rivers step down their valleys.

`build(...)` returns arrays at block resolution for a window given in traced-map pixels (498x401
frame), the same window/scale convention as the rest of the generator.
"""
import json, os
import numpy as np
from PIL import Image

from elevation import Elevation, box_blur, _noise, label

TEX_PER_PX = 3000 / 498            # texture pixels per traced-map pixel

AREA_REGION = {
    "GerudoHighlands": "gerudo_highlands", "GerudoDesert": "gerudo_desert",
    "WestHateru": "necluda", "EastHateru": "necluda", "HateruSea": "necluda",
    "TamulPlateau": "akkala", "TamulOutback": "akkala", "TamulSea": "akkala",
    "HeburaMountains": "hebra", "TabantaFrontier": "hyrule_ridge", "HyruleHill": "hyrule_ridge",
    "EldinCanyon": "eldin", "EldinMountains": "eldin", "DeathMountain": "eldin",
    "HyruleForest": "great_hyrule_forest", "HyliaLake": "faron", "FironeGrassland": "faron", "FironeSea": "faron",
    "LanayruWaterSources": "lanayru", "LanayruWetlands": "lanayru", "LanayruSea": "lanayru",
    "CentralHyrule": "hyrule_field", "LiveMountain": "hyrule_field",
}
# climate -> (class on low ground, class above the snow line, snow line in metres or None)
CLIMATE_CLASS = {
    "HyrulePlainClimate": "grass", "NorthHyrulePlainClimate": "grass", "HateruPlainClimate": "grass",
    "TamourPlainClimate": "grass", "ZoraTemperateClimate": "grass", "SouthHateruHumidTemperateClimate": "grass",
    "FiloneSubtropicalClimate": "forest", "KorogForest": "forest", "LostWoodClimate": "forest", "DarkWoodsClimat": "forest",
    "TabantaAridClimate": "yellowgr", "GerudoDesertClimate": "sand", "GerudoDesertClimateLv2": "sand",
    "GerudoPlateauClimate": "orange", "HebraFrostClimate": "grass", "GerudoFrostClimate": "grass", "FrostClimate": "grass",
    "EldinClimateLv0": "brown", "EldinClimateLv1": "orange", "EldinClimateLv2": "orange",
}
SNOW_LINE_M = {"HebraFrostClimate": 250, "GerudoFrostClimate": 250, "FrostClimate": 400}
# tree species per climate for the planting pass (None = no trees)
CLIMATE_TREES = {
    "HyrulePlainClimate": "oak", "NorthHyrulePlainClimate": "oak", "HateruPlainClimate": "oak",
    "TamourPlainClimate": "oak", "ZoraTemperateClimate": "birch", "SouthHateruHumidTemperateClimate": "jungle",
    "FiloneSubtropicalClimate": "jungle", "KorogForest": "big_oak", "LostWoodClimate": "dark_oak", "DarkWoodsClimat": "dark_oak",
    "TabantaAridClimate": "acacia", "GerudoPlateauClimate": "acacia", "HebraFrostClimate": "spruce",
    "GerudoFrostClimate": "spruce", "FrostClimate": "spruce", "EldinClimateLv0": "spruce",
    "GerudoDesertClimate": None, "GerudoDesertClimateLv2": None, "EldinClimateLv1": None, "EldinClimateLv2": None,
}


def _sample(img, box, size, resample):
    return np.array(img.resize(size, resample, box=box))


def _minfilter(a, k):
    """Running minimum over a (2k+1)^2 window (separable)."""
    p = np.pad(a, k, mode="edge")
    v = np.lib.stride_tricks.sliding_window_view(p, 2 * k + 1, axis=0).min(-1)
    return np.lib.stride_tricks.sliding_window_view(v, 2 * k + 1, axis=1).min(-1)


def build(data, window, S, T, R, sea, seed=1):
    el = Elevation(data); p = el.p
    gdir = os.path.join(data, "game")
    areas_meta = json.load(open(os.path.join(gdir, "areas.json")))
    x0, y0, x1, y1 = window
    W, H = (x1 - x0) * S, (y1 - y0) * S
    box = (x0 * TEX_PER_PX, y0 * TEX_PER_PX, x1 * TEX_PER_PX, y1 * TEX_PER_PX)
    mpb = 12000.0 / (el.mw * S)

    # --- texture layers at texture resolution, then resampled to blocks -------------------------
    tex = np.array(Image.open(os.path.join(gdir, "maptex_base.png")).convert("RGB")).astype(np.float32)
    r, g, b = tex[..., 0], tex[..., 1], tex[..., 2]
    lum = (r + g + b) / 3
    water_t = (b > r + 8) & (b >= g)
    road_t = (r > 150) & (g > 140) & (b > 85) & (r - b < 90)
    lava_t = (r > g + 50) & (r > 100)
    near_road = box_blur(road_t.astype(np.float32), 2, 1) > 0
    dots_t = (lum < box_blur(lum, 6, 1) - 14) & ~water_t & ~near_road & ~lava_t
    forest_t = box_blur(dots_t.astype(np.float32), 5, 2)            # tree stipple density
    F = lambda a: Image.fromarray(a.astype(np.float32), "F")
    water = _sample(F(water_t), box, (W, H), Image.BILINEAR) > 0.5
    road = _sample(F(road_t), box, (W, H), Image.BILINEAR) > 0.3
    lava = _sample(F(lava_t), box, (W, H), Image.BILINEAR) > 0.5
    forest = _sample(F(forest_t), box, (W, H), Image.BILINEAR)
    area = _sample(Image.open(os.path.join(gdir, "field_areas.png")), box, (W, H), Image.NEAREST).astype(int) - 1

    # --- per-column area metadata ---------------------------------------------------------------
    ids = sorted({int(a) for a in np.unique(area)})
    climate = np.full((H, W), "", object); reg = np.zeros((H, W), int)
    for a in ids:
        m = area == a
        meta = areas_meta.get(str(a))
        climate[m] = meta["climate"] if meta else ""
        reg[m] = R.index(AREA_REGION.get(meta["area"], "none")) if meta else R.index("none")

    # --- heights (same calibration as elevation.py) -------------------------------------------
    Hm = el.metres(el.grey(x0, y0, x1, y1, (W, H)))
    Hraw = sea + (Hm - p["sea_m"]) / mpb

    # --- surface class from climate, snow lines and forest stipple -----------------------------
    cls = np.full((H, W), T.index("grass"), int)
    for c in set(climate.ravel()):
        m = climate == c
        cls[m] = T.index(CLIMATE_CLASS.get(c, "outside" if c == "" else "grass"))
        if c in SNOW_LINE_M:
            cls[m & (Hm > SNOW_LINE_M[c])] = T.index("snow")
    grassy = np.isin(cls, [T.index("grass"), T.index("yellowgr")])
    cls[grassy & (forest > 0.12)] = T.index("forest")

    # --- surface detail (rougher on rock and snow) ---------------------------------------------
    rng = np.random.default_rng(seed)
    rocky = np.isin(cls, [T.index(n) for n in ("orange", "brown", "snow")]).astype(float)
    rough = box_blur(rocky, 3, 2)
    detail = (_noise(rng, (H, W), 7) - 0.5) * 2.0 + (_noise(rng, (H, W), 3) - 0.5) * 1.0
    Hf = Hraw + detail * (0.35 + 1.5 * rough)

    # --- water: sea where the height map sits on its sea floor, else levels from the ground -------
    ocean = water & (Hm <= p["sea_clip_m"] + 6)
    ocean |= (Hm <= p["sea_clip_m"]) & (area < 0)
    inland = water & ~ocean
    big_ = np.where(inland, Hraw, np.inf)
    mn = _minfilter(big_, 3)
    wsum = box_blur(np.where(inland, np.where(np.isfinite(mn), mn, 0), 0), 6, 2)
    wcnt = box_blur(inland.astype(float), 6, 2)
    level = np.where(inland, np.rint(wsum / np.maximum(wcnt, 1e-6)), 0).astype(int)
    level = np.maximum(level, sea)
    # beds: shallow at the banks, deeper in the middle of wide water
    inner = box_blur(inland.astype(float), 4, 2)
    bed = level - 1 - np.rint(5 * np.clip((inner - 0.5) / 0.45, 0, 1))
    Hf = np.where(inland, np.minimum(Hf, bed), Hf)
    oin = box_blur(ocean.astype(float), 18, 3)
    Hf = np.where(ocean, np.minimum(Hf, sea - 3 - 22 * np.clip((oin - 0.55) / 0.4, 0, 1)), Hf)
    wl = np.where(inland, level, 0)
    wl[ocean] = sea
    # banks hold the water: dry columns next to water never sit below the neighbouring surface
    wet = wl > 0
    near = box_blur(wet.astype(float), 2, 1) > 0
    nl = _minfilter(np.where(wet, -wl, 0).astype(float), 2) * -1        # highest neighbouring level
    bank = near & ~wet
    Hf = np.where(bank, np.maximum(Hf, nl), Hf)
    Hf = np.where(wet, Hf, np.maximum(Hf, sea + 0.5))
    top = np.clip(np.rint(Hf), -50, 310).astype(int)
    cls[wet & (cls != T.index("snow"))] = T.index("sea")

    trees = np.full((H, W), "", object)
    for c in set(climate.ravel()):
        trees[climate == c] = CLIMATE_TREES.get(c) or ""
    print(f"game map: water {wet.mean():.3f} (sea {ocean.mean():.3f}), roads {road.mean():.3f}, "
          f"forest {(cls == T.index('forest')).mean():.3f}, lava {lava.mean():.4f}, areas {len(ids)}")
    return {"top": top, "wl": wl, "cls": cls, "reg": reg, "road": road & ~wet, "lava": lava & ~wet,
            "forest": forest, "trees": trees, "climate": climate, "Hm": Hm, "mpb": mpb}
