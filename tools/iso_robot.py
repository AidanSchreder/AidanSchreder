"""
Isometric line-art robot for the profile header, built from signed distance
fields so the parts flow into each other like metaballs.

Every rigid part of the robot is a Body: primitives (rounded boxes, rounded
cylinders, tapered capsules) merged with a smooth minimum, minus smooth
cut-outs (the wheel wells). Bodies never blend with each other; where two
bodies touch is a joint, and joints get a seam line.

The scene is ray-marched (numpy, orthographic, the same isometric projection
as the rest of the SVG) and traced back to vector paths with marching
squares:

  * fills   three flat tones from the surface normal (top, left, right)
  * lines   seams between bodies, edges between the flat faces of boxy parts,
            rims of cylinder caps, and occlusion edges (depth jumps); never
            along a fillet, which is smooth
  * shadow  cast onto the floor plate
"""

import math

import cv2
import numpy as np

C30 = math.cos(math.pi / 6)
D = -np.ones(3) / math.sqrt(3)                  # view ray direction (into the scene)
LIGHT = np.array([0.2, 0.45, 1.0]) / np.linalg.norm([0.2, 0.45, 1.0])
SUN = np.array([0.08, 0.16, 1.0]) / np.linalg.norm([0.08, 0.16, 1.0])   # casts the floor shadow
TONES = (0.72, 0.32)                            # n.light thresholds for tone 0 / 1 / 2


# --------------------------------------------------------------------------- #
# Primitives (p is an (N, 3) array)
# --------------------------------------------------------------------------- #

def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


class RBox:
    """Rounded axis-aligned box: centre c, half extents h, edge radius r. With
    crease=False its rounded edges are treated as smooth (no outline)."""

    def __init__(self, c, h, r, crease=True):
        self.c, self.h, self.r = np.array(c, float), np.array(h, float), r
        self.crease = crease
        self.bc, self.br = self.c, float(np.linalg.norm(self.h))

    def d(self, p):
        q = np.abs(p - self.c) - (self.h - self.r)
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - self.r

    def face(self, n):
        if not self.crease:
            return np.zeros(len(n), int)
        return 1 + np.argmax(n, axis=1)          # +x, +y, +z faces each get an outline


class Cyl:
    """Rounded cylinder from a to b, radius r, edge radius rr."""

    def __init__(self, a, b, r, rr=0.04):
        a, b = np.array(a, float), np.array(b, float)
        self.c = (a + b) / 2
        self.hh = np.linalg.norm(b - a) / 2
        self.u = (b - a) / (2 * self.hh)
        self.r, self.rr = r, rr
        self.bc, self.br = self.c, math.hypot(self.hh, r)

    def d(self, p):
        q = p - self.c
        y = q @ self.u
        x = np.linalg.norm(q - np.outer(y, self.u), axis=1)
        dx, dy = x - (self.r - self.rr), np.abs(y) - (self.hh - self.rr)
        return (np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
                + np.minimum(np.maximum(dx, dy), 0) - self.rr)

    def face(self, n):
        return np.where(np.abs(n @ self.u) > 0.8, 1, 0)   # outline the flat caps only


class Cone:
    """Tapered capsule (round cone) from a (radius ra) to b (radius rb)."""

    def __init__(self, a, b, ra, rb):
        self.a, self.b = np.array(a, float), np.array(b, float)
        self.ra, self.rb = ra, rb
        self.bc = (self.a + self.b) / 2
        self.br = np.linalg.norm(self.b - self.a) / 2 + max(ra, rb)

    def d(self, p):
        ba = self.b - self.a
        l2 = ba @ ba
        rr = self.ra - self.rb
        a2 = l2 - rr * rr
        il2 = 1.0 / l2
        pa = p - self.a
        y = pa @ ba
        z = y - l2
        x2 = ((pa * l2 - np.outer(y, ba)) ** 2).sum(1)
        y2, z2 = y * y * l2, z * z * l2
        k = np.sign(rr) * rr * rr * x2
        d1 = np.sqrt(x2 + z2) * il2 - self.rb
        d2 = np.sqrt(x2 + y2) * il2 - self.ra
        d3 = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - self.ra
        return np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))

    def face(self, n):
        return np.zeros(len(n), int)


class Ellipsoid:
    """Axis-aligned ellipsoid, centre c, radii r (Quilez's bound)."""

    def __init__(self, c, r):
        self.c, self.r = np.array(c, float), np.array(r, float)
        self.bc, self.br = self.c, float(self.r.max())

    def d(self, p):
        q = p - self.c
        k0 = np.linalg.norm(q / self.r, axis=1)
        k1 = np.linalg.norm(q / self.r ** 2, axis=1)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-9)

    def face(self, n):
        return np.zeros(len(n), int)


class Body:
    """Primitives merged with a smooth minimum (radius k), minus smooth cuts."""

    def __init__(self, name, prims, k=0.0, cuts=(), cut_k=0.0):
        self.name, self.prims, self.k, self.cuts, self.cut_k = name, prims, k, cuts, cut_k
        c = np.mean([p.bc for p in prims], axis=0)
        self.bc = c
        self.br = max(np.linalg.norm(p.bc - c) + p.br for p in prims) + k

    def d(self, p):
        d = self.prims[0].d(p)
        for pr in self.prims[1:]:
            d = smin(d, pr.d(p), self.k)
        for cut in self.cuts:
            d = -smin(-d, cut.d(p), self.cut_k)
        return d

    def classify(self, p, n):
        """Outline class per point: one code per primitive face (a curved side is one
        face), a code per cut-out, and 0 inside a fillet between primitives. A fillet
        has no crease, so no line is drawn into or out of it."""
        ds = np.stack([pr.d(p) for pr in self.prims])
        near = np.argmin(ds, axis=0)
        code = np.zeros(len(p), int)
        for i, pr in enumerate(self.prims):
            m = near == i
            if m.any():
                code[m] = (i + 1) * 8 + pr.face(n[m])
        if len(self.prims) > 1 and self.k > 0:
            srt = np.sort(ds, axis=0)
            code[srt[1] - srt[0] < 0.7 * self.k] = 0     # where the blend visibly bends
        solid = ds[0]
        for d in ds[1:]:
            solid = smin(solid, d, self.k)
        for j, cut in enumerate(self.cuts):
            m = -cut.d(p) > solid                      # on the cut's surface, not the solid's
            if m.any():
                code[m] = (len(self.prims) + j + 1) * 8 + cut.face(n[m])
        return code


class Scene:
    def __init__(self, bodies):
        self.bodies = bodies

    def dist(self, p, exact_within=0.5):
        best = np.full(len(p), np.inf)
        for b in self.bodies:
            bound = np.linalg.norm(p - b.bc, axis=1) - b.br   # lower bound on b.d(p)
            near = bound < exact_within
            db = bound
            if near.any():
                db = bound.copy()
                db[near] = b.d(p[near])
            best = np.minimum(best, db)
        return best

    def nearest(self, p):
        ds = np.full((len(self.bodies), len(p)), np.inf)
        for i, b in enumerate(self.bodies):
            near = np.linalg.norm(p - b.bc, axis=1) - b.br < 0.05
            if near.any():
                ds[i, near] = b.d(p[near])
        return np.argmin(ds, axis=0)


# --------------------------------------------------------------------------- #
# Ray marching
# --------------------------------------------------------------------------- #

def march(scene, Q, direction, t0, t1, eps, iters=260):
    t = t0.copy()
    hit = np.zeros(len(Q), bool)
    idx = np.nonzero(t0 < t1)[0]
    for _ in range(iters):
        if idx.size == 0:
            break
        d = scene.dist(Q[idx] + t[idx, None] * direction)
        h = d < eps
        hit[idx[h]] = True
        t[idx] += np.where(h, 0, d * 0.9)
        idx = idx[~h & (t[idx] < t1[idx])]
    return hit, t


def slab(Q, direction, lo, hi):
    """Entry/exit distances of rays Q + t*direction through the box [lo, hi]."""
    inv = 1.0 / direction
    a = (lo - Q) * inv
    b = (hi - Q) * inv
    return np.maximum(np.minimum(a, b).max(1), 0), np.maximum(a, b).min(1)


def normals(body, p, e=1e-3):
    ks = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], float)
    n = sum(k * body.d(p + e * k)[:, None] for k in ks)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# Marching squares
# --------------------------------------------------------------------------- #

# edge pairs per case; corners a=top-left b=top-right c=bottom-right d=bottom-left
_SEGS = {1: ["LB"], 2: ["BR"], 3: ["LR"], 4: ["TR"], 6: ["TB"], 7: ["LT"], 8: ["LT"],
         9: ["TB"], 11: ["TR"], 12: ["LR"], 13: ["BR"], 14: ["LB"]}


def iso_loops(F, level=0.5):
    """Closed iso-lines of field F (pixel units, x = column, y = row)."""
    F = np.pad(F.astype(np.float64), 1)
    H, W = F.shape
    a, b, c, d = F[:-1, :-1], F[:-1, 1:], F[1:, 1:], F[1:, :-1]
    case = (a > level) * 8 + (b > level) * 4 + (c > level) * 2 + (d > level)
    centre = (a + b + c + d) / 4 > level
    I, J = np.indices(case.shape)

    def edge(kind, m):
        i, j = I[m], J[m]
        if kind == "T":
            return i * W + j, np.stack([j + (level - a[m]) / (b[m] - a[m]), i + 0.0], 1)
        if kind == "B":
            return (i + 1) * W + j, np.stack([j + (level - d[m]) / (c[m] - d[m]), i + 1.0], 1)
        if kind == "L":
            return H * W + i * W + j, np.stack([j + 0.0, i + (level - a[m]) / (d[m] - a[m])], 1)
        return H * W + i * W + j + 1, np.stack([j + 1.0, i + (level - b[m]) / (c[m] - b[m])], 1)

    segs = []
    for cs, pairs in _SEGS.items():
        m = case == cs
        if m.any():
            for e1, e2 in pairs:
                segs.append(edge(e1, m) + edge(e2, m))
    for cs, hi_pairs, lo_pairs in ((5, ["LT", "BR"], ["TR", "LB"]), (10, ["TR", "LB"], ["LT", "BR"])):
        for pairs, cm in ((hi_pairs, centre), (lo_pairs, ~centre)):
            m = (case == cs) & cm
            if m.any():
                for e1, e2 in pairs:
                    segs.append(edge(e1, m) + edge(e2, m))
    if not segs:
        return []
    k1 = np.concatenate([s[0] for s in segs])
    p1 = np.concatenate([s[1] for s in segs])
    k2 = np.concatenate([s[2] for s in segs])
    p2 = np.concatenate([s[3] for s in segs])
    pos, nbr = {}, {}
    for a_, b_, pa, pb in zip(k1.tolist(), k2.tolist(), p1, p2):
        pos[a_], pos[b_] = pa, pb
        nbr.setdefault(a_, []).append(b_)
        nbr.setdefault(b_, []).append(a_)
    loops, seen = [], set()
    for start in nbr:
        if start in seen:
            continue
        loop, prev, cur = [], None, start
        while cur not in seen:
            seen.add(cur)
            loop.append(pos[cur])
            nxt = [k for k in nbr[cur] if k != prev and k not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
        if len(loop) > 3:
            loops.append(np.array(loop) - 1.0)    # undo the padding
    return loops


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #

class Render:
    """Ray-marched scene inside the screen rectangle (x0, y0, w, h), rs px per SVG px.
    With a floor plate ((x0, x1), (y0, y1)) the shadow on it is traced too; with
    surface=False only the shadow is."""

    def __init__(self, scene, iso, rect, plate=None, rs=3, surface=True):
        self.iso, self.rs = iso, rs
        x0, y0, w, h = rect
        self.x0, self.y0 = x0, y0
        nx, ny = int(w * rs), int(h * rs)
        sx = x0 + (np.arange(nx) + 0.5) / rs
        sy = y0 + (np.arange(ny) + 0.5) / rs
        SX, SY = np.meshgrid(sx, sy)
        a = ((SX - iso.ox) / (C30 * iso.u)).ravel()         # x - y
        bb = ((SY - iso.oy) / iso.u).ravel()                # (x + y) / 2 - z
        s0 = 40.0                                           # start plane x + y + z = s0
        z = (s0 - 2 * bb) / 3
        xy = 2 * (bb + z)
        Q = np.stack([(xy + a) / 2, (xy - a) / 2, z], 1)
        self.shape = (ny, nx)

        lo = np.min([b.bc - b.br for b in scene.bodies], axis=0)
        hi = np.max([b.bc + b.br for b in scene.bodies], axis=0)
        t0, t1 = slab(Q, D, lo, hi)
        eps = 0.25 / (iso.u * rs)
        if surface:
            hit, t = march(scene, Q, D, t0, t1, eps)
        else:
            hit, t = np.zeros(len(Q), bool), np.zeros(len(Q))
        P = Q[hit] + t[hit, None] * D

        body = np.full(len(Q), -1)
        body[hit] = scene.nearest(P)
        code = np.zeros(len(Q), int)
        nrm = np.zeros((len(Q), 3))
        for i, bd in enumerate(scene.bodies):
            m = body == i
            if m.any():
                pts = Q[m] + t[m, None] * D
                nn = normals(bd, pts)
                nrm[m] = nn
                code[m] = bd.classify(pts, nn)
        ndl = nrm @ LIGHT
        tone = np.where(ndl >= TONES[0], 0, np.where(ndl >= TONES[1], 1, 2))

        # floor: a shadow ray towards the light from every plate cell, including the ones
        # this scene covers, so the shadow is whole when a moving layer uncovers it
        shadow = np.zeros(len(Q), bool)
        cand = np.zeros(len(Q), bool)
        if plate is not None:
            tf = Q[:, 2] * math.sqrt(3)
            F = Q + tf[:, None] * D
            (px0, px1), (py0, py1) = plate
            on_plate = (F[:, 0] > px0) & (F[:, 1] > py0) & (F[:, 0] < px1) & (F[:, 1] < py1)
            s_t0, s_t1 = slab(F + SUN * 0.02, SUN, lo, hi)
            cand = on_plate & (s_t0 < s_t1)
        if cand.any():
            sh, _ = march(scene, F[cand] + SUN * 0.02, SUN, s_t0[cand], s_t1[cand], eps * 2, iters=140)
            shadow[np.nonzero(cand)[0][sh]] = True

        R = lambda v: v.reshape(self.shape)
        self.hit, self.body, self.code, self.tone = R(hit), R(body), R(code), R(tone)
        self.depth = R(np.where(hit, t, np.inf))
        self.shadow = R(shadow)
        self.names = [b.name for b in scene.bodies]

    # -- pixel coordinates -> SVG ------------------------------------------- #

    def _d(self, loops, ox, oy, tol):
        parts = []
        for lp in loops:
            pts = cv2.approxPolyDP(lp.astype(np.float32).reshape(-1, 1, 2), tol, True).reshape(-1, 2)
            if len(pts) < 3:
                continue
            xs = self.x0 + (pts[:, 0] + ox + 0.5) / self.rs
            ys = self.y0 + (pts[:, 1] + oy + 0.5) / self.rs
            parts.append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys)) + "Z")
        return "".join(parts)

    def region(self, mask, sigma=0.9, tol=0.35, min_area=0, conn=8):
        """Vector outline of a boolean pixel mask (even-odd filled)."""
        if not mask.any():
            return ""
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=conn)
        out = []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < min_area:
                continue
            m = 3
            ys, xs = slice(max(y - m, 0), y + h + m), slice(max(x - m, 0), x + w + m)
            sub = (lab[ys, xs] == k).astype(np.float32)
            F = cv2.GaussianBlur(sub, (0, 0), sigma) if sigma else sub
            out.append(self._d(iso_loops(F), xs.start, ys.start, tol))
        return "".join(out)

    def lines(self, depth_jump=6.0, smooth=12, tol=0.3):
        """Every boundary drawn exactly once: the cracks between pixels whose part,
        face or depth differ are chained into polylines, then smoothed."""
        key = np.where(self.hit, self.body * 10000 + self.code, -1)
        dep = np.where(self.hit, self.depth, 0.0)
        step = depth_jump / (self.iso.u * self.rs)
        hit, body, code = self.hit, self.body, self.code

        def crack(a, b):
            both = hit[a] & hit[b]
            jump = both & (np.abs(dep[a] - dep[b]) > step)
            # inside one body, the edge of a fillet is smooth: no line
            fillet = both & (body[a] == body[b]) & ((code[a] == 0) | (code[b] == 0))
            return ((key[a] != key[b]) & ~fillet) | jump

        al = slice(None)
        v = crack((al, slice(1, None)), (al, slice(None, -1)))
        h = crack((slice(1, None), al), (slice(None, -1), al))
        W1 = self.shape[1] + 1
        rv, cv = np.nonzero(v)          # crack between columns c and c+1 of row r
        rh, chh = np.nonzero(h)         # crack between rows r and r+1 of column c
        A = np.concatenate([rv * W1 + cv + 1, (rh + 1) * W1 + chh]).tolist()
        B = np.concatenate([(rv + 1) * W1 + cv + 1, (rh + 1) * W1 + chh + 1]).tolist()
        adj = {}
        for e, (a, b) in enumerate(zip(A, B)):
            adj.setdefault(a, []).append((b, e))
            adj.setdefault(b, []).append((a, e))
        used = [False] * len(A)

        def follow(node, e, nxt):
            chain = [node]
            used[e] = True
            cur = nxt
            while True:
                chain.append(cur)
                if len(adj[cur]) != 2:
                    return chain, False
                free = [(m, f) for m, f in adj[cur] if not used[f]]
                if not free:
                    return chain, chain[0] == cur
                used[free[0][1]] = True
                cur = free[0][0]

        chains = []
        for node, nbrs in adj.items():                     # open chains between junctions
            if len(nbrs) != 2:
                for nxt, e in nbrs:
                    if not used[e]:
                        chains.append(follow(node, e, nxt))
        for e, a in enumerate(A):                          # closed loops
            if not used[e]:
                chains.append(follow(a, e, B[e]))

        parts = []
        for chain, closed in chains:
            dangling = not closed and (len(adj[chain[0]]) == 1 or len(adj[chain[-1]]) == 1)
            if (closed and len(chain) < 14) or (dangling and len(chain) < 8):
                continue                                   # specks from noisy classification
            pts = np.array([(c % W1, c // W1) for c in chain], float)
            if closed:
                pts = pts[:-1]
            for _ in range(smooth):                        # binomial smoothing, ends pinned
                if closed:
                    pts = (np.roll(pts, 1, 0) + 2 * pts + np.roll(pts, -1, 0)) / 4
                elif len(pts) > 2:
                    pts[1:-1] = (pts[:-2] + 2 * pts[1:-1] + pts[2:]) / 4
            pts = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), tol, closed).reshape(-1, 2)
            xs, ys = self.x0 + pts[:, 0] / self.rs, self.y0 + pts[:, 1] / self.rs
            parts.append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys)) + ("Z" if closed else ""))
        return "".join(parts)

    def tones(self):
        return [self.region(self.hit & (self.tone >= k), sigma=1.0, tol=0.4, min_area=12) for k in (0, 1, 2)]

    def overlaps(self, box):
        """Extent (x0, y0, x1, y1) of the robot pixels inside an SVG rectangle, or None."""
        x0, y0, x1, y1 = box
        c0, c1 = int((x0 - self.x0) * self.rs), int((x1 - self.x0) * self.rs)
        r0, r1 = int((y0 - self.y0) * self.rs), int((y1 - self.y0) * self.rs)
        c0, r0 = max(c0, 0), max(r0, 0)
        ys, xs = np.nonzero(self.hit[r0:max(r1, 0), c0:max(c1, 0)])
        if not len(xs):
            return None
        return (round(self.x0 + (c0 + xs.min()) / self.rs), round(self.y0 + (r0 + ys.min()) / self.rs),
                round(self.x0 + (c0 + xs.max()) / self.rs), round(self.y0 + (r0 + ys.max()) / self.rs))

    def bbox(self):
        ys, xs = np.nonzero(self.hit)
        return (self.x0 + xs.min() / self.rs, self.y0 + ys.min() / self.rs,
                self.x0 + (xs.max() + 1) / self.rs, self.y0 + (ys.max() + 1) / self.rs)


# --------------------------------------------------------------------------- #
# The robot: a mobile manipulator lifting a part off the floor and setting it down
# --------------------------------------------------------------------------- #

M = (2.85, 3.15)                    # arm base (x, y)
S = (M[0], 2.25)                    # shoulder (x, z)
L_UPPER, L_FORE = 2.65, 2.5         # shoulder-elbow and elbow-wrist lengths
TOOL_X = 5.0                        # the tool hangs straight down at this x
WRIST_UP = 1.61                     # wrist axis height above the part's base
Yu, Yf = 3.92, 3.22                 # y of the upper arm / forearm (UR-style offsets)
LIFT = 0.5                          # how far the part is raised
# rigid groups, back to front: on screen each one only ever covers the ones before it
GROUPS = ("base", "tool", "fore", "upper")


def arm_joints(lift):
    """Shoulder, elbow and wrist (x, z) with the part's base `lift` above the floor:
    elbow-up inverse kinematics in the arm's vertical plane."""
    wx, wz = TOOL_X, WRIST_UP + lift
    dx, dz = wx - S[0], wz - S[1]
    d = math.hypot(dx, dz)
    b = math.acos((L_UPPER ** 2 + d * d - L_FORE ** 2) / (2 * L_UPPER * d))
    a = math.atan2(dz, dx) + b
    return S, (S[0] + L_UPPER * math.cos(a), S[1] + L_UPPER * math.sin(a)), (wx, wz)


def mobile_manipulator(lift=0.0):
    """The robot's bodies by rigid group, {group: Scene}. World units, z up,
    viewer at +x +y +z; the floor plate is around [0, 7] x [1, 6]."""
    g = {k: [] for k in GROUPS}

    def add(group, *a, **k):
        g[group].append(Body(*a, **k))

    # an organic hull: a softly rounded slab with a low dome, the arm's mounting boss
    # and the wheels' axle pods flowing out of it; the wheels sit just outboard
    wheels_x = (1.4, 3.3)
    pods = [Cyl((x, y0, 0.4), (x, y1, 0.4), 0.17, 0.03)
            for x in wheels_x for (y0, y1) in ((2.3, 2.7), (4.0, 4.4))]
    add("base", "hull", [RBox((2.35, 3.35, 0.72), (1.38, 0.85, 0.42), 0.2, crease=False),
                         Ellipsoid((2.3, 3.35, 0.97), (1.2, 0.72, 0.3)),
                         Cyl((*M, 1.0), (*M, 1.5), 0.44, 0.04)] + pods, k=0.18)
    add("base", "tires", [Cyl((x, y0, 0.4), (x, y1, 0.4), 0.4, 0.08)
                          for x in wheels_x for (y0, y1) in ((2.12, 2.46), (4.24, 4.58))])
    add("base", "hubs", [Cyl((x, 4.53, 0.4), (x, 4.61, 0.4), 0.19, 0.03) for x in wheels_x])
    add("base", "lidar_base", [Cyl((1.5, 3.7, 1.05), (1.5, 3.7, 1.33), 0.22, 0.03)])
    add("base", "lidar_head", [Cyl((1.5, 3.7, 1.33), (1.5, 3.7, 1.51), 0.18, 0.06)])

    # arm: turret -> shoulder -> upper arm -> elbow -> forearm -> wrist. Each joint is two
    # coaxial housings meeting at a seam; each housing runs past its tube on both sides,
    # so the tube's fillet stays on the housing's curved side and the caps keep a rim
    _, E, Wr = arm_joints(lift)
    hu, hf = 0.34, 0.31                                      # housing half lengths
    add("base", "link1", [Cyl((*M, 1.5), (*M, 2.02), 0.4, 0.05),
                          Cyl((S[0], M[1] - 0.37, S[1]), (S[0], Yu - hu - 0.02, S[1]), 0.34, 0.05)],
        k=0.3)
    add("upper", "link2", [Cyl((S[0], Yu - hu, S[1]), (S[0], Yu + hu, S[1]), 0.4, 0.05),
                           Cone((S[0], Yu, S[1]), (E[0], Yu, E[1]), 0.23, 0.2),
                           Cyl((E[0], Yu - hu, E[1]), (E[0], Yu + hu, E[1]), 0.34, 0.05)], k=0.14)
    add("fore", "link3", [Cyl((E[0], Yf - hf, E[1]), (E[0], Yf + hf, E[1]), 0.31, 0.05),
                          Cone((E[0], Yf, E[1]), (Wr[0], Yf, Wr[1]), 0.21, 0.19),
                          Cyl((Wr[0], Yf - 0.29, Wr[1]), (Wr[0], Yf + 0.29, Wr[1]), 0.27, 0.04)],
        k=0.12)

    # tool, hanging plumb from the wrist: link, force/torque sensor, parallel gripper
    # closed on a cylindrical part
    X, zb = TOOL_X, lift
    z_ft = zb + 0.4 + 0.22 + 0.26                            # part, finger overlap, gripper
    add("tool", "link4", [Cyl((X, Yf, z_ft + 0.14), (X, Yf, Wr[1] - 0.12), 0.23, 0.04)])
    add("tool", "ft", [Cyl((X, Yf, z_ft), (X, Yf, z_ft + 0.14), 0.29, 0.03)])
    add("tool", "gripper", [RBox((X, Yf, z_ft - 0.13), (0.46, 0.18, 0.13), 0.05)])
    add("tool", "fingers", [RBox((X + s * 0.27, Yf, z_ft - 0.26 - 0.24), (0.055, 0.12, 0.24), 0.025)
                            for s in (-1, 1)])
    add("tool", "part", [Cyl((X, Yf, zb), (X, Yf, zb + 0.4), 0.21, 0.03)])
    return {k: Scene(v) for k, v in g.items()}


def motion(group, lift0, lift1):
    """The rigid motion (a function on (N, 3) points) carrying `group` from its pose
    at lift0 to its pose at lift1."""
    _, E0, W0 = arm_joints(lift0)
    _, E1, W1 = arm_joints(lift1)

    def ang(a, b):
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def planar(c0, turn, c1):                                # rotate about c0, move c0 to c1
        ca, sa = math.cos(turn), math.sin(turn)

        def f(p):
            p = np.atleast_2d(np.asarray(p, float))
            x, z = p[:, 0] - c0[0], p[:, 2] - c0[1]
            return np.stack([c1[0] + ca * x - sa * z, p[:, 1], c1[1] + sa * x + ca * z], 1)
        return f

    if group == "upper":
        return planar(S, ang(S, E1) - ang(S, E0), S)
    if group == "fore":
        return planar(E0, ang(E1, W1) - ang(E0, W0), E1)
    if group == "tool":
        return planar((0, 0), 0.0, (0, lift1 - lift0))
    return planar((0, 0), 0.0, (0, 0))
