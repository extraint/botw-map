#!/usr/bin/env python3
"""Re-render 3D views from a world pickled by build_terrain.py --dump (no rebuild).

  python3 -I generator/rerender.py <dump.pkl> <out_prefix> [name cx cy cz tx ty tz ...]
With no camera args, renders the standard castle views."""
import os, pickle, sys
sys.path.insert(0, os.path.dirname(__file__))
from render_3d import render, render_views

d = pickle.load(open(sys.argv[1], "rb")); w = d["world"]; s = d["site"]; out = sys.argv[2]
cx, cz, g0 = s["cx"], s["cz"], s["ground0"]
args = sys.argv[3:]
if not args:
    render_views(w, (cx, g0 + 10, cz), 210, 190, out, dist=380)
for i in range(0, len(args), 7):
    name = args[i]; v = list(map(float, args[i + 1:i + 7]))
    xs = [k[0] for k in w.chunks]; zs = [k[1] for k in w.chunks]     # whole built extent
    box = (min(xs) * 16, max(xs) * 16 + 16, 40, g0 + 200, min(zs) * 16, max(zs) * 16 + 16)
    render(w, box, tuple(v[:3]), tuple(v[3:]), f"{out}_{name}.png", max_dist=1400, step=1.0)
