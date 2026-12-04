#!/usr/bin/env python3
"""M0: write a small test world, then (optionally) verify it with the real 26.1.2 server.

  python3 generator/m0_test.py build  <out_world_dir>
  python3 generator/m0_test.py verify <server_dir> <world_dir> <java>   # server_dir has server.jar + eula.txt

The patch is 64x64 blocks (4x4 chunks) with known blocks at known coordinates.
"""
import os, re, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from world_writer import World

CHECKS = [  # (x, y, z, block, expect_true)
    (10, 63, 10, "minecraft:grass_block", True),
    (10, 62, 10, "minecraft:dirt", True),
    (10, 20, 10, "minecraft:stone", True),
    (5, -64, 5, "minecraft:bedrock", True),
    (10, 64, 10, "minecraft:air", True),
    (32, 63, 32, "minecraft:water", True),
    (31, 63, 32, "minecraft:sand", True),
    (40, 70, 40, "minecraft:stone_bricks", True),
    (50, 63, 3, "minecraft:oak_log", False),   # negative control: nothing here
    (10, 63, 10, "minecraft:stone", False),     # negative control
]


def build(out):
    w = World(out, name="botw_m0", spawn=(32, 64, 10))
    w.fill(0, -64, 0, 63, -64, 63, "bedrock")
    w.fill(0, -63, 0, 63, 58, 63, "stone")
    w.fill(0, 59, 0, 63, 62, 63, "dirt")
    w.fill(0, 63, 0, 63, 63, 63, "grass_block")
    w.fill(28, 60, 28, 35, 63, 35, "sand")        # pond basin
    w.fill(29, 62, 29, 34, 63, 34, "water")
    w.set_block(31, 63, 32, "sand"); w.set_block(32, 63, 32, "water")
    w.set_block(40, 70, 40, "stone_bricks")
    print("chunks written:", w.save())


def verify(server_dir, world, java, checks_json=None):
    global CHECKS
    if checks_json:
        import json
        CHECKS = [(x, y, z, b, True) for x, y, z, b in json.load(open(checks_json))]
        CHECKS += [(x, y + 5, z, "minecraft:stone", False) for x, y, z, b in json.load(open(checks_json))[:3]]
    name = "botw_m0"
    dst = os.path.join(server_dir, name)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(world, dst)
    with open(os.path.join(server_dir, "server.properties"), "w") as f:
        f.write(f"level-name={name}\nonline-mode=false\nserver-port=25598\nview-distance=4\n"
                "simulation-distance=4\nmax-tick-time=-1\nspawn-protection=0\n")
    p = subprocess.Popen([java, "-Xmx1500M", "-jar", "server.jar", "nogui"], cwd=server_dir,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    import threading
    t = threading.Thread(target=lambda: out.extend(iter(p.stdout.readline, "")), daemon=True); t.start()
    def wait_for(pat, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if any(re.search(pat, l) for l in out): return True
            time.sleep(0.5)
        return False
    if not wait_for(r"Done \(", 150):
        p.kill(); print("server never finished starting"); print("".join(out[-30:])); return 1
    for c in CHECKS:  # load each chunk we need (forceload is capped per command)
        p.stdin.write(f"forceload add {c[0]} {c[2]}\n")
    p.stdin.flush(); time.sleep(20)
    results = []
    for (x, y, z, b, expect) in CHECKS:
        n = len(out)
        p.stdin.write(f"execute if block {x} {y} {z} {b}\n"); p.stdin.flush()
        time.sleep(1.0)
        txt = "".join(out[n:])
        got = "Test passed" in txt
        results.append((x, y, z, b, expect, got))
    p.stdin.write("save-all flush\n"); p.stdin.flush(); time.sleep(4)
    p.stdin.write("stop\n"); p.stdin.flush()
    try: p.wait(60)
    except Exception: p.kill()
    log = "".join(out)
    bad = [r for r in results if r[4] != r[5]]
    for r in results:
        print(("ok " if r[4] == r[5] else "FAIL"), f"{r[3]} @ ({r[0]},{r[1]},{r[2]}) expected={'present' if r[4] else 'absent'} got={'present' if r[5] else 'absent'}")
    # the offline sandbox cannot reach Mojang's auth servers; that is unrelated to the world
    benign = r"Yggdrasil|minecraftservices|UnknownHostException|MinecraftClientException"
    issues = [l for l in log.splitlines()
              if re.search(r"ERROR|Exception|corrupt|Failed to", l) and not re.search(benign, l)]
    print("server problems:", len(issues))
    for l in issues[:10]: print("  ", l[:200])
    return 1 if bad or issues else 0


if __name__ == "__main__":
    if sys.argv[1] == "build": build(sys.argv[2])
    else: sys.exit(verify(*sys.argv[2:6]))
