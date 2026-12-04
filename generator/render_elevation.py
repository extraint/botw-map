"""Render block-data elevation views (no game client needed): nearest block along the view axis."""
import numpy as np
from PIL import Image

COLORS = {"deepslate_bricks": (70, 70, 80), "polished_blackstone_bricks": (50, 45, 55), "blackstone": (35, 32, 40),
          "deepslate_tiles": (55, 55, 62), "cobbled_deepslate": (85, 85, 92), "stone_bricks": (120, 120, 120),
          "gravel": (130, 125, 120), "grass_block": (90, 170, 60), "stone": (110, 110, 110), "iron_bars": (180, 180, 190),
          "crying_obsidian": (90, 30, 140), "magma_block": (200, 80, 20), "water": (50, 90, 200), "sand": (225, 210, 150),
          "dirt": (120, 85, 55), "moss_block": (40, 110, 40), "bedrock": (30, 30, 30), "air": (0, 0, 0), "cracked_stone_bricks": (105, 105, 105), "andesite": (150, 150, 150),
          "terracotta": (160, 90, 65), "coarse_dirt": (120, 85, 55), "snow_block": (245, 245, 250), "basalt": (70, 70, 75),
          "blackstone": (40, 35, 45), "red_sandstone": (190, 100, 40), "sandstone": (220, 205, 150), "nether_wart_block": (150, 20, 40), "crimson_nylium": (130, 30, 50), "red_nether_bricks": (100, 15, 20)}


def volume(w, x1, x2, y1, y2, z1, z2):
    v = np.zeros((y2 - y1 + 1, z2 - z1 + 1, x2 - x1 + 1), np.uint16)  # [y][z][x]
    for cx in range(x1 >> 4, (x2 >> 4) + 1):
        for cz in range(z1 >> 4, (z2 >> 4) + 1):
            ch = w.chunks.get((cx, cz))
            if not ch: continue
            for sy, sec in ch.sections.items():
                a = sec.reshape(16, 16, 16)
                for ly in range(16):
                    y = sy * 16 + ly
                    if not (y1 <= y <= y2): continue
                    xs, xe = max(x1, cx * 16), min(x2, cx * 16 + 15)
                    zs, ze = max(z1, cz * 16), min(z2, cz * 16 + 15)
                    v[y - y1, zs - z1:ze - z1 + 1, xs - x1:xe - x1 + 1] = a[ly, zs - cz * 16:ze - cz * 16 + 1, xs - cx * 16:xe - cx * 16 + 1]
    return v


def elevation(w, box, axis, out, scale=4):
    """axis 'z': look north from +z (south side). axis 'x': look west from +x."""
    x1, x2, y1, y2, z1, z2 = box
    v = volume(w, x1, x2, y1, y2, z1, z2)
    pal = np.array([COLORS.get(n.split(":")[1], (255, 0, 255)) for n in w.names] + [(255, 0, 255)], float)
    if axis == "z":
        depth = v.shape[1]; order = range(depth - 1, -1, -1)   # nearest = largest z
        get = lambda k: v[:, k, :]
    else:
        depth = v.shape[2]; order = range(depth - 1, -1, -1)
        get = lambda k: v[:, :, k]
    H, W = get(0).shape
    img = np.zeros((H, W, 3)); found = np.zeros((H, W), bool)
    for step, k in enumerate(order):
        sl = get(k); hit = (sl != 0) & ~found
        shade = 1.0 - 0.45 * (step / depth)
        img[hit] = pal[sl[hit]] * shade; found |= hit
    img[~found] = (150, 190, 235)
    img = img[::-1]  # y up
    Image.fromarray(img.astype(np.uint8)).resize((W * scale // 2, H * scale // 2), Image.NEAREST).save(out)
