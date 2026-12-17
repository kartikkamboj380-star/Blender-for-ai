"""Shot diagnostic for BILLIONAIRE'S LAST LAP -- geometric, costs no render time.

For every authored camera, at the first / middle / last frame of its shot:

  * the *animated* eye position and its clearance above the road surface (a camera that
    slips under the bridge deck or into the asphalt produces a whiteout or a black frame --
    exactly what the first dailies produced, and it is invisible in a shot table);
  * where each subject lands in frame, projected through the real camera matrix, so a
    shot that misses its car is caught here instead of 20 seconds of Cycles later;
  * range and horizontal angle, to catch subjects that are too far away to read.

Run:  .venv/bin/python film/check_framing.py
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

sp = importlib.util.spec_from_file_location("lastlap", "film/lastlap.py")
LL = importlib.util.module_from_spec(sp)
sp.loader.exec_module(LL)

from kartik import mathx
from kartik.animation import evaluate_object_channel
from kartik.camera import CameraRig, project_points


def build_road_lookup(route):
    pts = np.array([route.position(st.s, 0.0, 0.0) for st in route.stations], float)
    return pts[:, 0], pts[:, 1], pts[:, 2], pts


def road_height(px, py, pz, xy):
    i = int(np.argmin((px - xy[0]) ** 2 + (py - xy[1]) ** 2))
    return float(pz[i]), i


def camera_at(spec, name, frame, resolution):
    ob = spec.object(name)
    if ob is None:
        return None
    loc = np.array([evaluate_object_channel(ob, f"location[{c}]", frame, spec) for c in range(3)], float)
    rot = np.array([evaluate_object_channel(ob, f"rotation_euler[{c}]", frame, spec) for c in range(3)], float)
    cam = (ob.camera or {})
    rig = CameraRig(name=name, matrix=mathx.compose_matrix(loc, rot, np.ones(3)),
                    lens=float(cam.get("lens", 50.0)),
                    sensor_width=float(cam.get("sensor_width", 36.0)),
                    resolution=tuple(resolution),
                    fstop=float(cam.get("fstop", 4.0)),
                    dof=bool(cam.get("use_dof", False)),
                    focus_distance=float(cam.get("focus_distance", 0.0)))
    return loc, rot, rig


def subjects_at(spec, ctx, frame):
    """World positions of everything a shot might be about, at a story frame."""
    route = ctx["route"]
    out = {}
    for i, parts in enumerate(ctx["cars"]):
        stt = parts.get("plan") or ctx["states"][i]
        d = stt.at(frame)
        out[f"car{i}"] = np.asarray(route.position(d["s"], d["lateral"], 0.45), float)
    imp = ctx.get("crash") or {}
    if imp.get("position"):
        out["impact"] = np.asarray(imp["position"], float) + np.array([0.0, 0.0, 0.4])
    for i, parts in enumerate(ctx["helis"]):
        nm = parts.get("body") or (parts.get("objects") or [None])[0]
        if not nm:
            continue
        ob = spec.object(nm)
        if ob is None:
            continue
        out[f"heli{i}"] = np.array([evaluate_object_channel(ob, f"location[{c}]", frame, spec)
                                    for c in range(3)], float)
    return out


def macro_feature_world(LL, ctx, shot, f):
    """World position of the body-relative aim point for a macro rig, plus the eye."""
    import math as _m
    route = ctx["route"]
    parts = ctx["cars"][shot["car"]]
    st = parts.get("plan") or ctx["states"][shot["car"]]
    d = st.at(int(f))
    base = route.position(d["s"], d["lateral"], 0.0)
    psi = route.heading_at(d["s"])
    def place(fn):
        lx, ly, lz = fn
        return (base[0] + lx * _m.cos(psi) - ly * _m.sin(psi),
                base[1] + lx * _m.sin(psi) + ly * _m.cos(psi), lz)
    return place(shot["eye"]), place(shot["tgt"])


def in_frame_fraction(spec, ctx, shot, keys, rig_at, subs_at, samples=6):
    """Fraction of the shot over which a subject sits in frame and close enough to read.

    A trackside camera is *supposed* to lose the car as it passes -- the cut covers that --
    so the honest test is whether the subject is framed for a usable part of the window,
    not for all of it.
    """
    first, last = shot["first"], shot["last"]
    res = list(spec.render.resolution)
    name = f"cam_{shot['name']}"
    hits, ranges = 0, []
    for k in range(samples):
        f = int(round(first + (last - first) * (k / max(1, samples - 1))))
        c = rig_at(name, f, res)
        if c is None:
            return 0.0, []
        loc, rot, rig = c
        subs = subs_at(f)
        for key in keys:
            if key not in subs:
                continue
            xy, depth, vis = project_points([subs[key]], matrix_world=rig.matrix, rig=rig)
            u, v = np.asarray(xy, float).reshape(-1, 2)[0]
            d = float(np.asarray(depth).reshape(-1)[0])
            ok = bool(vis[0]) and -0.02 < u < 1.02 and -0.02 < v < 1.02
            if ok:
                hits += 1
                ranges.append(d)
    return hits / (samples * max(1, len(keys))), (min(ranges) if ranges else 1e9)


def main() -> int:
    spec, ctx = LL.build(LL.NFRAMES, 1.0)
    route = ctx["route"]
    px, py, pz, _ = build_road_lookup(route)
    res = list(spec.render.resolution)
    problems = []
    print(f"{'shot':22s} {'kind':10s} {'frames':>10s} {'clr':>6s}  subject framing")
    for shot in ctx["shots"]:
        nm = shot["name"]
        if shot["kind"] == "macro":
            # a close-up does not frame the car's centre; it frames a bolt-on feature, so
            # the useful tests are that the aim point sits in shot and that the eye is
            # standing outside the bodywork rather than inside a mesh.
            m = LL.V.CAR_MODELS[LL.ORDER[shot["car"]]]
            eye_w, tgt_w = macro_feature_world(LL, ctx, shot, (shot["first"] + shot["last"]) // 2)
            c = camera_at(spec, f"cam_{nm}", (shot["first"] + shot["last"]) // 2, res)
            ok = tgt_w is not None and c is not None
            inside = (abs(shot["eye"][0]) <= m.length * 0.5 and abs(shot["eye"][1]) <= m.width * 0.5
                      and shot["eye"][2] <= m.height)
            dist = float(np.linalg.norm(np.asarray(eye_w) - np.asarray(tgt_w)))
            uv, dep, vis = project_points([tgt_w], matrix_world=c[2].matrix, rig=c[2])
            u, v = np.asarray(uv, float).reshape(-1, 2)[0]
            framed = bool(vis[0]) and 0.10 < u < 0.90 and 0.10 < v < 0.90
            print(f"{nm:22s} {'macro':10s} {shot['first']:4d}-{shot['last']:4d} "
                  f"eye_clear={'IN BODY' if inside else 'ok     '} d={dist:4.1f}m "
                  f"feature uv=({u:.2f},{v:.2f}) {'OK' if framed and not inside and 0.5 < dist < 6 else 'MISS'}")
            if inside:
                problems.append(f"{nm}: macro eye is inside the bodywork")
            if not framed:
                problems.append(f"{nm}: the aim point is not in frame")
            if not (0.5 < dist < 6.0):
                problems.append(f"{nm}: macro working distance {dist:.1f} m")
            continue
        if shot.get("car") is not None:
            keys = [f"car{shot['car']}"]
        elif nm.startswith("X"):
            keys = ["car2"]
        elif nm[0] in "TBF" and nm != "B1_tele_pass":
            keys = ["car0", "car1"]
        else:
            keys = ["car0", "car1", "car2", "car3", "car4", "car5"]
        frac, near = in_frame_fraction(spec, ctx, shot, keys,
                                       lambda name, f, rr: camera_at(spec, name, f, rr),
                                       lambda f: subjects_at(spec, ctx, f))
        # eye clearance, sampled at the shot's middle
        fmid = (shot["first"] + shot["last"]) // 2
        c = camera_at(spec, f"cam_{nm}", fmid, res)
        clr = float("nan")
        if c is not None:
            zr, _ = road_height(px, py, pz, c[0][:2])
            clr = c[0][2] - zr
        kind = shot.get("kind_override", shot["kind"])
        # a crane-up title shot is designed to lose the cars into the skyline
        need = 0.02 if kind == "crane" else (0.25 if kind in ("drone", "chase", "roadlevel") else 0.34)
        flag = "OK " if frac >= need else ("WARN" if frac >= need - 0.12 else "MISS")
        print(f"{nm:22s} {kind:10s} {shot['first']:4d}-{shot['last']:4d} "
              f"clr={clr:6.2f} framed={frac:4.2f} near={near:6.0f}m  {flag}")
        if frac < need - 0.12:
            problems.append(f"{nm}: subject framed for only {frac*100:.0f}% of the shot")
        elif frac < need:
            problems.append(f"{nm}: subject framed for only {frac*100:.0f}% of the shot (short)")
        if kind not in ("roadlevel", "chase", "crane", "macro") and clr < 0.8:
            problems.append(f"{nm}: eye only {clr:.2f} m above the road")
        if near > 380:
            problems.append(f"{nm}: nearest framing range {near:.0f} m -- too far to read")
    # occlusion: a trackside rig that has a tower between it and the subject is useless
    bverts = []
    # only buildings occlude; the tunnel and deck are the set the camera stands in
    for nm in ("towers_glass", "towers_stone", "towers_dark", "grid_glass", "grid_stone",
               "grid_dark", "grid_roofs"):
        ob = spec.object(nm)
        if ob is not None and ob.mesh is not None and len(ob.mesh.verts):
            bverts.append(np.asarray(ob.mesh.verts, float)[:, :2])
    bverts = np.vstack(bverts) if bverts else np.zeros((0, 2))
    print()
    print("occlusion check (eye -> target against building geometry)")
    for shot in ctx["shots"]:
        fmid = (shot["first"] + shot["last"]) // 2
        c = camera_at(spec, f"cam_{shot['name']}", fmid, res)
        if c is None or not len(bverts):
            continue
        loc, rot, rig = c
        subs = subjects_at(spec, ctx, fmid)
        tgt = None
        for k in (f"car{shot.get('car')}" if shot.get("car") is not None else "car0", "car1", "impact"):
            if k in subs:
                tgt = subs[k]
                break
        if tgt is None:
            continue
        e2 = np.asarray(tgt[:2], float)
        worst = 1e9
        for u in np.linspace(0.08, 0.96, 12):
            q2 = loc[:2] + (e2 - loc[:2]) * u
            worst = min(worst, float(np.min(np.linalg.norm(bverts - q2, axis=1))))
        print(f"  {shot['name']:22s} closest building geometry to the sight line: {worst:6.1f} m")
        if worst < 6.0:
            problems.append(f"{shot['name']}: sight line passes {worst:.1f} m from a building")
    print()
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for p in problems:
            print("  -", p)
    else:
        print("no geometric problems found")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
