"""Perspective voxel renderer (numpy ray marcher) for checking builds in 3D without a game client.

  from render_3d import render_views
  render_views(world, centre=(x, y, z), radius=90, height=140, out_prefix="x", views=...)

Shaded by face direction, with distance fog and a sky gradient.
"""
import numpy as np
from PIL import Image
from render_elevation import COLORS, volume

SKY_TOP, SKY_BOT = np.array([110, 160, 225.]), np.array([200, 225, 245.])


def _palette(w):
    pal = np.array([COLORS.get(n.split(":")[1], (255, 0, 255)) for n in w.names] + [(255, 0, 255)], float)
    fluid = np.array([n in ("minecraft:water", "minecraft:lava") for n in w.names] + [False])
    return pal, fluid


def render(w, box, cam, target, out, size=(800, 450), fov=52, max_dist=420, step=0.5):
    """box=(x1,x2,y1,y2,z1,z2) volume to render; cam/target in world coords (x,y,z)."""
    x1, x2, y1, y2, z1, z2 = box
    v = volume(w, x1, x2, y1, y2, z1, z2)  # [y][z][x]
    pal, fluid = _palette(w)
    H, Wd = size[1], size[0]
    cam = np.array(cam, float); tgt = np.array(target, float)
    fwd = tgt - cam; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = np.tan(np.radians(fov) / 2)
    us = (np.arange(Wd) + 0.5) / Wd * 2 - 1; vs = 1 - (np.arange(H) + 0.5) / H * 2
    d = (fwd[None, None] + right[None, None] * (us[None, :, None] * f) + up[None, None] * (vs[:, None, None] * f * H / Wd))
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    d = d.reshape(-1, 3)
    n = d.shape[0]
    pos = np.tile(cam, (n, 1)); prev_cell = np.floor(pos).astype(int)
    hit_id = np.zeros(n, int); hit_t = np.zeros(n); axis = np.full(n, 1); done = np.zeros(n, bool)
    t = 0.0
    shape = np.array(v.shape)  # y,z,x
    for _ in range(int(max_dist / step)):
        t += step
        p = cam[None] + d * t
        c = np.floor(p).astype(int)
        inside = ((c[:, 0] >= x1) & (c[:, 0] <= x2) & (c[:, 1] >= y1) & (c[:, 1] <= y2) & (c[:, 2] >= z1) & (c[:, 2] <= z2))
        act = inside & ~done
        if act.any():
            idx = np.where(act)[0]
            cc = c[idx]
            bid = v[cc[:, 1] - y1, cc[:, 2] - z1, cc[:, 0] - x1]
            hit = bid != 0
            if hit.any():
                hi = idx[hit]
                ch = c[hi] - prev_cell[hi]
                axis[hi] = np.where(ch[:, 1] != 0, 1, np.where(ch[:, 0] != 0, 0, 2))
                hit_id[hi] = bid[hit]; hit_t[hi] = t; done[hi] = True
        prev_cell = c
        if done.all():
            break
    col = np.zeros((n, 3)); sky = (SKY_BOT[None] * (1 - np.clip(d[:, 1:2] * 2, 0, 1)) + SKY_TOP[None] * np.clip(d[:, 1:2] * 2, 0, 1))
    col[:] = sky
    h = done
    base = pal[hit_id[h]]
    shade = np.where(axis[h] == 1, np.where(d[h, 1] < 0, 1.0, 0.5), np.where(axis[h] == 0, 0.72, 0.84))
    fog = 0.55 * np.clip(hit_t[h] / max_dist, 0, 1)[:, None] ** 2
    wet = fluid[hit_id[h]][:, None]
    c_ = base * shade[:, None]
    c_ = np.where(wet, c_ * 0.9 + 15, c_)
    col[h] = c_ * (1 - fog) + sky[h] * fog
    Image.fromarray(np.clip(col, 0, 255).reshape(H, Wd, 3).astype(np.uint8)).save(out)


def render_views(w, centre, radius, height, out_prefix, size=(800, 450), dist=230, extra=None):
    """Orbit views around `centre` plus optional extra {name: (cam, target)} shots."""
    cx, cy, cz = centre
    rb = max(radius, dist + 60)   # keep the cameras inside the box so terrain is not cut off
    box = (cx - rb, cx + rb, cy - 60, cy + height, cz - rb, cz + rb)
    tgt = (cx, cy + height * 0.42, cz)
    views = {"south": (0, 28, 1), "southwest": (-1, 24, 1), "northeast": (1, 28, -1), "east": (1, 22, 0),
             "aerial": (0.35, 190, 1), "west": (-1, 26, -0.3)}
    shots = {}
    for name, (dx, dy, dz) in views.items():
        n = np.hypot(dx, dz) or 1
        shots[name] = ((cx + dx / n * dist, cy + dy + height * 0.3, cz + dz / n * dist), tgt)
    # low view: from just above the field, looking up at the cliffs
    shots["crag_low"] = ((cx - dist * 0.42, cy + 8, cz + dist * 0.42), (cx, cy + 30, cz))
    shots.update(extra or {})
    for name, (cam, target) in shots.items():
        render(w, box, cam, target, f"{out_prefix}_3d_{name}.png", size=size, max_dist=max(420, dist + radius * 1.4))
