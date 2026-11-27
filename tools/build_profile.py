#!/usr/bin/env python3
"""
Builds the header graphic for the GitHub profile README.

    python -E tools/build_profile.py

Writes assets/profile-dark.svg and assets/profile-light.svg from the CONTENT
section below. Every string is measured with the real font metrics and the
build stops if one would overflow its column, so edit the copy here and
rebuild rather than hand-editing the SVGs.

Layout: a six-column grid (141 px columns, drawn as hairlines) on GitHub's
846 px README column. The name is staggered across columns 1 and 2, the
numbered list sits in columns 1-3, and an isometric robot stands on a gridded
floor in columns 4-6.

Fonts:
  * Prodes Stencil (commercial) is never embedded: the name is converted to
    vector outlines.
  * Inter and Geist Mono are SIL OFL fonts. They are subset to the characters
    used and embedded, because GitHub serves the SVG with a CSP that blocks
    external fonts. Inter comes from the Windows per-user font folder, Geist
    Mono from the website repo's node_modules (next ships it).
"""

import base64
import io
import math
import os
import pathlib
import re
import sys

from fontTools import subset
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

import numpy as np

from iso_robot import LIFT, Yf, Yu, Render, Scene, mobile_manipulator, motion

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB_REPO = pathlib.Path(r"E:\Engineering\Personal Website (aidanschreder.com)\aidan-website-2")
PRODES = WEB_REPO / "app" / "_fonts" / "ProdesStencil-Regular.ttf"
USER_FONTS = pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"
GEIST_MONO = WEB_REPO / "node_modules" / "next" / "dist" / "next-devtools" / "server" / "font" / "geist-mono-latin.woff2"

# --------------------------------------------------------------------------- #
# CONTENT
# --------------------------------------------------------------------------- #

NAME = ("AIDAN", "SCHREDER")

# Hero sub-paragraph (top right): ink lead, grey continuation
LEDE = ("Robotics Research Intern, Physical AI at Rockwell Automation.",
        "Previously NRC Canada, Magical and FRC Team 854.")

STEPS = [
    ("01", "Design", "Captain of FRC Team 854, leading a ~20-member build. "
                     "SolidWorks CubeSat payload mount."),
    ("02", "Sense", "Haptic teleop with a 6-DoF force/torque sensor: 64% less peak force. "
                    "Co-first author, ICRA 2026."),
    ("03", "Learn", "Imitation learning: Diffusion Policy, ACT and SmolVLA, trained and run "
                    "on UR10e and SO-101 arms."),
]

THEMES = {
    # t0/t1/t2: the robot's three flat tones (lit top, left faces, right faces)
    # dark: GitHub's own dark-theme tokens, so the card disappears into the README box:
    # bgColor-default, fgColor-default, fgColor-muted, borderColor-muted (#3d444db3
    # flattened onto the background), the neutral steps of control/button fills for
    # the tones, and bgColor-inset for the shadow
    "dark": dict(bg="#0D1117", ink="#F0F6FC", mute="#9198A1", line="#2F353D",
                 t0="#2A313C", t1="#212830", t2="#151B23", shadow="#010409", grid=".2"),
    "light": dict(bg="#F1F0EC", ink="#111111", mute="#6B6A66", line="#DCDBD6",
                  t0="#FFFFFF", t1="#F3F2EE", t2="#E1E0DB", shadow="#E3E2DD", grid=".18"),
}

# --------------------------------------------------------------------------- #
# Grid
# --------------------------------------------------------------------------- #

W, H = 846, 508
COLS = 6
COL = W / COLS
PAD = 16                      # text inset from a column line
NAME_SIZE = 80                # Prodes Stencil, px
STEP_H = 90                   # height of one numbered row


def col(i):
    return i * COL + PAD


# --------------------------------------------------------------------------- #
# Fonts
# --------------------------------------------------------------------------- #


class Kerning:
    """GPOS 'kern' pair adjustments (formats 1 and 2, extension lookups included)."""

    def __init__(self, font):
        self.cache, self.tables = {}, []
        if "GPOS" not in font:
            return
        gpos = font["GPOS"].table
        seen = set()
        for fr in gpos.FeatureList.FeatureRecord:
            if fr.FeatureTag != "kern":
                continue
            for i in fr.Feature.LookupListIndex:
                if i in seen:
                    continue
                seen.add(i)
                lk = gpos.LookupList.Lookup[i]
                for st in lk.SubTable:
                    kind = lk.LookupType
                    if kind == 9:
                        kind, st = st.ExtensionLookupType, st.ExtSubTable
                    if kind == 2:
                        self.tables.append((st, {g: k for k, g in enumerate(st.Coverage.glyphs)}))

    def __call__(self, a, b):
        if (a, b) not in self.cache:
            self.cache[(a, b)] = self._lookup(a, b)
        return self.cache[(a, b)]

    def _lookup(self, a, b):
        for st, cov in self.tables:
            if a not in cov:
                continue
            if st.Format == 1:
                for pvr in st.PairSet[cov[a]].PairValueRecord:
                    if pvr.SecondGlyph == b:
                        return getattr(pvr.Value1, "XAdvance", 0) or 0
            else:
                c1 = st.ClassDef1.classDefs.get(a, 0)
                c2 = st.ClassDef2.classDefs.get(b, 0)
                rec = st.Class1Record[c1].Class2Record[c2].Value1
                v = (getattr(rec, "XAdvance", 0) or 0) if rec else 0
                if v:
                    return v
        return 0


class Face:
    """One embedded font file under its own CSS family name."""

    def __init__(self, css, path, weight, fallback):
        if not path.exists():
            sys.exit(f"Missing font: {path}")
        self.css, self.path, self.weight, self.fallback = css, path, weight, fallback
        self.font = TTFont(path)
        self.cmap = self.font.getBestCmap()
        self.upm = self.font["head"].unitsPerEm
        self.kern = Kerning(self.font)
        self.used = set()

    def glyph(self, ch):
        g = self.cmap.get(ord(ch))
        if g is None:
            sys.exit(f"{self.css}: no glyph for {ch!r} (U+{ord(ch):04X})")
        return g

    def width(self, s, size, track=0.0):
        gs = [self.glyph(c) for c in s]
        units = sum(self.font["hmtx"][g][0] for g in gs)
        units += sum(self.kern(a, b) for a, b in zip(gs, gs[1:]))
        return units / self.upm * size + track * size * max(len(s) - 1, 0)

    def css_face(self):
        opts = subset.Options()
        opts.flavor, opts.hinting, opts.desubroutinize = "woff2", False, True
        opts.name_IDs = ["*"]  # keep the OFL copyright and licence strings
        opts.layout_features = ["kern"]
        sub = subset.Subsetter(opts)
        sub.populate(unicodes=sorted(ord(c) for c in self.used))
        font = TTFont(self.path, recalcTimestamp=False)  # stable bytes: no git churn on rebuild
        sub.subset(font)
        buf = io.BytesIO()
        font.flavor = "woff2"
        font.save(buf)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return (f"@font-face{{font-family:{self.css};font-weight:{self.weight};"
                f"src:url(data:font/woff2;base64,{b64}) format('woff2')}}")


FACES = {
    "mono": Face("GM", GEIST_MONO, 400, "ui-monospace,monospace"),
    "light": Face("IT", USER_FONTS / "Inter_18pt-Light.ttf", 300, "Helvetica,Arial,sans-serif"),
    "text": Face("IR", USER_FONTS / "Inter_18pt-Regular.ttf", 400, "Helvetica,Arial,sans-serif"),
    "disp": Face("ID", USER_FONTS / "Inter_24pt-Light.ttf", 300, "Helvetica,Arial,sans-serif"),
}


def outline_text(text, x, baseline, size, track_em=0.0):
    """Prodes Stencil outlines for `text`; returns (path data, advance width)."""
    f = TTFont(PRODES)
    gs, cmap, upm = f.getGlyphSet(), f.getBestCmap(), f["head"].unitsPerEm
    kern = Kerning(f)
    s = size / upm
    pen = SVGPathPen(gs, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
    names = [cmap[ord(c)] for c in text]
    cx = x
    for i, g in enumerate(names):
        gs[g].draw(TransformPen(pen, (s, 0, 0, -s, cx, baseline)))
        cx += gs[g].width * s
        if i + 1 < len(names):
            cx += kern(g, names[i + 1]) * s + track_em * size
    return pen.getCommands(), cx - x


# --------------------------------------------------------------------------- #
# SVG helpers
# --------------------------------------------------------------------------- #

out = []


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def n(v):
    return f"{v:.1f}".rstrip("0").rstrip(".") if abs(v) >= 10 else f"{v:.2f}".rstrip("0").rstrip(".")


def pt(p):
    return f"{n(p[0])} {n(p[1])}"


def text(x, y, s, face, size, cls="k", track=0.0, fit=None, anchor="start"):
    f = FACES[face]
    f.used.update(s)
    w = f.width(s, size, track)
    if fit is not None and w > fit + 0.01:
        sys.exit(f"Overflow by {w - fit:.1f}px: {s!r} (max {fit:.0f}px). Shorten it in CONTENT.")
    ls = f' letter-spacing="{n(track * size)}"' if track else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    out.append(f'<text x="{n(x)}" y="{n(y)}" class="{f.css} {cls}" font-size="{n(size)}"{ls}{a}>'
               f'{esc(s)}</text>')
    return w


def wrap(words, face, size, width, track=0.0):
    f = FACES[face]
    lines, cur = [], []
    for w in words:
        trial = " ".join(cur + [w])
        if cur and f.width(trial, size, track) > width:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    for ln in lines:
        if f.width(ln, size, track) > width:
            sys.exit(f"Word too long for {width}px: {ln!r}")
    return lines


def group(cls, delay, body):
    """Wrap whatever body() draws in an animated <g>; returns body()'s result."""
    out.append(f'<g class="{cls}" style="animation-delay:{delay:.2f}s">')
    result = body()
    out.append("</g>")
    return result


# --------------------------------------------------------------------------- #
# Isometric drawing (the vector parts: floor plate, dots, crate grid)
# --------------------------------------------------------------------------- #

C30 = math.cos(math.pi / 6)


class Iso:
    """World (x, y, z) -> SVG. The viewer looks from +x +y +z; z is up."""

    def __init__(self, ox, oy, u):
        self.ox, self.oy, self.u = ox, oy, u

    def v(self, d):
        x, y, z = d
        return ((x - y) * C30 * self.u, (x + y) * 0.5 * self.u - z * self.u)

    def p(self, q):
        dx, dy = self.v(q)
        return (self.ox + dx, self.oy + dy)

    def d(self, pts, close=True):
        return "M" + "L".join(pt(self.p(q)) for q in pts) + ("Z" if close else "")


# --------------------------------------------------------------------------- #
# The robot (modelled and ray-marched in iso_robot.py)
# --------------------------------------------------------------------------- #

PLATE = ((0.2, 6.7), (1.2, 5.7))   # floor plate: x and y extents in world units
GRID = 0.5                         # floor grid pitch (the plate is a whole number of cells)
UNIT = 40                          # px per world unit

# Animation: the arm lifts the part off the floor and sets it back down; only the
# tool moves, straight up and down, and the joints follow by inverse kinematics.
# Each arm link is drawn at ARM_POSES poses. Between them, the drawing of the
# nearest pose is carried by the screen image of the link's rigid motion: an affine
# map, exact on the link's mid-plane and off by under half a pixel at its far side
# at this spacing. The tool only translates, so one drawing of it is exact. The
# moving parts' shadow is drawn at SHADOW_POSES poses and swapped.
CYCLE = 14.0                       # seconds for one lift and set-down
ARM_POSES = 5
SHADOW_POSES = 9
ANIM = []                          # @keyframes rules (the same for both themes)


def lift_at(u):
    """Height of the part's base over one cycle, u in [0, 1]: rest, lift, hold, set down."""
    def ease(s):
        return 0.5 - 0.5 * math.cos(math.pi * s)
    if u < 0.15:
        return 0.0
    if u < 0.5:
        return LIFT * ease((u - 0.15) / 0.35)
    if u < 0.65:
        return LIFT
    return LIFT * (1 - ease((u - 0.65) / 0.35))


def nearest_pose(levels, n=4000):
    """Index of the nearest pose level at each of n + 1 instants of the cycle."""
    return [min(range(len(levels)), key=lambda k: abs(lift_at(i / n) - levels[k])) for i in range(n + 1)]


def pct(u):
    return (f"{u * 100:.2f}".rstrip("0").rstrip(".") or "0") + "%"


def shown(name, k, owner):
    """Opacity keyframes (played step-end): pose k is visible while it is the nearest."""
    n = len(owner) - 1
    frames = [f"0%{{opacity:{int(owner[0] == k)}}}"]
    frames += [f"{pct(i / n)}{{opacity:{int(owner[i] == k)}}}"
               for i in range(1, n + 1) if (owner[i] == k) != (owner[i - 1] == k)]
    frames.append(f"100%{{opacity:{int(owner[n] == k)}}}")
    ANIM.append(f"@keyframes {name}{{{''.join(frames)}}}")


def moved(name, matrix_at, owner=None, k=None):
    """Transform keyframes every 1% of the cycle; with a pose k, only around the
    stretches in which that pose is visible."""
    us = sorted({i / 100 for i in range(101)} | {0.15, 0.5, 0.65})
    frames = []
    for j, u in enumerate(us):
        if owner is not None:
            n = len(owner) - 1
            lo, hi = us[max(j - 1, 0)], us[min(j + 1, len(us) - 1)]
            if not any(owner[i] == k for i in range(round(lo * n), round(hi * n) + 1)):
                continue
        a, b, c, d, e, f = matrix_at(lift_at(u))
        frames.append(f"{pct(u)}{{transform:matrix({a:.4f},{b:.4f},{c:.4f},{d:.4f},{e:.2f},{f:.2f})}}")
    ANIM.append(f"@keyframes {name}{{{''.join(frames)}}}")


def robot(keep_out):
    (px0, px1), (py0, py1) = PLATE
    # plate centred under columns 4-6, its bottom corner 14 px above the card's edge
    cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
    iso = Iso(4.5 * COL - (cx - cy) * C30 * UNIT, H - 14 - (px1 + py1) * 0.5 * UNIT, UNIT)
    corners = [(px0, py0, 0), (px1, py0, 0), (px1, py1, 0), (px0, py1, 0)]
    plate_xy = [iso.p(q) for q in corners]

    def bounds(scenes, with_plate=False):
        pts = [iso.p(b.bc + b.br * np.array(s)) for sc in scenes for b in sc.bodies
               for s in ((-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1),
                         (-1, -1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, 1))]
        if with_plate:
            pts += plate_xy
        xs, ys = zip(*pts)
        return (min(xs) - 2, min(ys) - 2, max(xs) - min(xs) + 4, max(ys) - min(ys) + 4)

    def check(r, what, dy=0.0):
        for name, (x0, y0, x1, y1) in keep_out.items():
            hit = r.overlaps((x0, y0 + dy, x1, y1 + dy))
            if hit:
                sys.exit(f"The robot's {what} overlaps the {name} at {hit}; "
                         "move PLATE/UNIT or the pose in iso_robot.py")

    def affine(f, y_ref):
        """Screen-space affine map taking the image of each point q on the plane
        y = y_ref to the image of f(q), as CSS matrix(a, b, c, d, e, f)."""
        src = np.array([[0, y_ref, 0], [1, y_ref, 0], [0, y_ref, 1]], float)
        s = np.array([iso.p(q) for q in src])
        d = np.array([iso.p(q) for q in f(src)])
        X = np.linalg.solve(np.c_[s, np.ones(3)], d)
        return X[0, 0], X[0, 1], X[1, 0], X[1, 1], X[2, 0], X[2, 1]

    def drawing(r):
        return [f'<path d="{d}" class="t{k}"/>' for k, d in enumerate(r.tones())] + \
               [f'<path d="{r.lines()}" class="ln"/>']

    def anim(*parts):
        return "animation:" + ",".join(f"{name} {CYCLE:g}s {timing} infinite" for name, timing in parts)

    rest = mobile_manipulator(0.0)
    base = Render(rest["base"], iso, bounds([rest["base"]], True), PLATE, rs=3)
    check(base, "base")
    tool = Render(rest["tool"], iso, bounds([rest["tool"]]), rs=3)
    check(tool, "tool")
    check(tool, "tool", dy=LIFT * UNIT)

    # arm links: a drawing per pose, carried between poses
    levels = [LIFT * k / (ARM_POSES - 1) for k in range(ARM_POSES)]
    owner = nearest_pose(levels)
    links = {"fore": [], "upper": []}
    for k, lv in enumerate(levels):
        pose = mobile_manipulator(lv)
        for g, y_ref in (("fore", Yf), ("upper", Yu)):
            r = Render(pose[g], iso, bounds([pose[g]]), rs=3)
            check(r, f"{g} arm")
            name = f"{g[0]}{k}"
            moved(f"m{name}", lambda l, g=g, lv=lv, y_ref=y_ref: affine(motion(g, lv, l), y_ref), owner, k)
            shown(f"v{name}", k, owner)
            links[g].append((drawing(r), anim((f"m{name}", "linear"), (f"v{name}", "step-end")),
                             int(owner[0] == k)))
    moved("mt", lambda l: affine(motion("tool", 0.0, l), Yf))

    # shadow of the moving parts, swapped between poses
    s_levels = [LIFT * j / (SHADOW_POSES - 1) for j in range(SHADOW_POSES)]
    s_owner = nearest_pose(s_levels)
    shadows = []
    for j, lv in enumerate(s_levels):
        pose = mobile_manipulator(lv)
        moving = Scene(pose["tool"].bodies + pose["fore"].bodies + pose["upper"].bodies)
        r = Render(moving, iso, bounds([], True), PLATE, rs=2, surface=False)
        shown(f"s{j}", j, s_owner)
        shadows.append((r.region(r.shadow, sigma=1.0, tol=0.5, min_area=20), int(s_owner[0] == j)))

    def floor():
        # the plate is filled, so the column hairlines behind it stop at its edge
        out.append(f'<path d="{iso.d(corners)}" class="pl"/>')
        d = base.region(base.shadow, sigma=1.4, tol=0.5, min_area=40)
        if d:
            out.append(f'<path d="{d}" class="sh"/>')
        for j, (d, vis) in enumerate(shadows):
            if d:
                out.append(f'<path d="{d}" class="sh mv" style="{anim((f"s{j}", "step-end"))};opacity:{vis}"/>')
        nx, ny = round((px1 - px0) / GRID), round((py1 - py0) / GRID)
        grid = ("".join(iso.d([(px0 + i * GRID, py0, 0), (px0 + i * GRID, py1, 0)], False) for i in range(1, nx)) +
                "".join(iso.d([(px0, py0 + j * GRID, 0), (px1, py0 + j * GRID, 0)], False) for j in range(1, ny)))
        out.append(f'<path d="{grid}" class="g"/>')

    group("rv", 0.25, floor)

    def body():
        # back to front; on screen each group only ever covers the ones drawn before it
        out.extend(drawing(base))
        out.append(f'<g class="mv" style="{anim(("mt", "linear"))}">' + "".join(drawing(tool)) + "</g>")
        for g in ("fore", "upper"):
            for parts, style, vis in links[g]:
                out.append(f'<g class="mv" style="{style};opacity:{vis}">' + "".join(parts) + "</g>")

    group("rv", 0.45, body)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

def flow(words, face, size, x, y, width, lh, track=0.0):
    """Set (word, cls) pairs left to right, wrapping at width; same-class runs share a <text>.
    Returns the last baseline."""
    f = FACES[face]
    space = f.width(" ", size)
    lines, cur, cw = [], [], 0.0
    for word, cls in words:
        ww = f.width(word, size, track)
        if cur and cw + space + ww > width:
            lines.append(cur)
            cur, cw = [], 0.0
        cw += ww + (space if cur else 0)
        cur.append((word, cls, ww))
    lines.append(cur)
    for li, ln in enumerate(lines):
        by, cx = y + li * lh, x
        run, run_x, run_cls = [], x, ln[0][1]
        for word, cls, ww in ln:
            if cls != run_cls:
                text(run_x, by, " ".join(run), face, size, run_cls, track)
                run, run_x, run_cls = [], cx, cls
            run.append(word)
            cx += ww + space
        text(run_x, by, " ".join(run), face, size, run_cls, track)
    return y + (len(lines) - 1) * lh


def page():
    out.append(f'<rect width="{W}" height="{H}" rx="14" class="fb"/>')
    # column hairlines, full height (Path), except the one that would cut through the
    # step descriptions
    out.append('<path class="hl" d="' + "".join(f"M{n(i * COL)} 0V{H}" for i in range(1, COLS) if i != 2) + '"/>')

    # name, staggered over columns 1 and 2 (Path's "Truly / Autonomous Welding")
    size = NAME_SIZE
    cap_top = 40
    b1 = cap_top + 0.68 * size
    b2 = b1 + 0.93 * size
    d1, w1 = outline_text(NAME[0], col(0) - 3, b1, size)
    d2, w2 = outline_text(NAME[1], col(1) - 3, b2, size)
    group("rv", 0.05, lambda: out.append(f'<path d="{d1}" class="k"/>'))
    group("rv", 0.15, lambda: out.append(f'<path d="{d2}" class="k"/>'))

    # hero sub-paragraph, top right (Path's hero intro)
    lede_x = col(4)

    def lede():
        words = [(w, "k") for w in LEDE[0].split()] + [(w, "m") for w in LEDE[1].split()]
        return flow(words, "light", 13.5, lede_x, cap_top + 11, W - PAD - lede_x, 19.5, track=0.005)

    lede_end = group("rv", 0.25, lede)

    # numbered steps: numeral pill + title in column 1, body in columns 2-3
    y = b2 + 40
    for k, (num, title, body) in enumerate(STEPS):
        def step(y=y, num=num, title=title, body=body):
            out.append(f'<path d="M0 {n(y)}H{n(3 * COL)}" class="hl"/>')
            nw = FACES["mono"].width(num, 10, 0.04) + 14
            out.append(f'<rect x="{n(col(0))}" y="{n(y + 16)}" width="{n(nw)}" height="17" rx="8.5" class="nf so"/>')
            text(col(0) + 7, y + 28.3, num, "mono", 10, "k", track=0.04)
            text(col(0), y + 54, title, "text", 16, "k", track=-0.01, fit=COL - 2 * PAD)
            lines = wrap(body.split(), "light", 13, 2 * COL - 2 * PAD, track=0.005)
            if len(lines) > 3:
                sys.exit(f"Step {num} body needs {len(lines)} lines; max 3")
            for i, ln in enumerate(lines):
                text(col(1), y + 28.5 + i * 18, ln, "light", 13, "m", track=0.005)

        group("rv", 0.3 + 0.08 * k, step)
        y += STEP_H
    out.append(f'<path d="M0 {n(y)}H{n(3 * COL)}" class="hl"/>')
    if y > H - 16:
        sys.exit(f"Steps run to y={y:.0f}; raise H (now {H})")

    robot({"name": (col(1) - 3, b2 - 0.68 * size - 4, col(1) - 3 + w2 + 6, b2 + 8),
           "intro": (lede_x - 6, 0, W, lede_end + 10),
           "steps": (0, b2 + 40, 3 * COL, H)})


CSS = """
.fb{{fill:{bg}}}.k{{fill:{ink}}}.m{{fill:{mute}}}.nf{{fill:none}}
.pl{{fill:{bg};stroke:{line};stroke-width:1}}
.t0{{fill:{t0};fill-rule:evenodd}}.t1{{fill:{t1};fill-rule:evenodd}}.t2{{fill:{t2};fill-rule:evenodd}}
.sh{{fill:{shadow};fill-rule:evenodd}}
.hl{{fill:none;stroke:{line};stroke-width:1}}
.so{{stroke:{ink};stroke-width:1}}
.ln{{fill:none;stroke:{ink};stroke-width:1.1;stroke-linejoin:round}}
.g{{fill:none;stroke:{ink};stroke-opacity:{grid};stroke-width:.8}}
.rv{{animation:rv .9s cubic-bezier(.16,1,.3,1) both}}
@keyframes rv{{from{{opacity:0;transform:translateY(12px)}}}}
@media (prefers-reduced-motion:reduce){{.rv,.mv{{animation:none!important}}}}
"""


def main():
    out.clear()
    ANIM.clear()
    for f in FACES.values():
        f.used.clear()
    page()
    body = "\n".join(out)
    fonts = "\n".join(f.css_face() for f in FACES.values() if f.used)
    fam = "".join(f".{f.css}{{font-family:{f.css},{f.fallback};font-weight:{f.weight}}}" for f in FACES.values())
    title = "Aidan Schreder"
    desc = describe()
    (ROOT / "assets").mkdir(exist_ok=True)
    for theme, colors in THEMES.items():
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
               f'role="img" aria-labelledby="t d"><title id="t">{title}</title><desc id="d">{esc(desc)}</desc>'
               f"<style>{fonts}\n{fam}{CSS.format(**colors)}{''.join(ANIM)}</style>\n{body}\n</svg>\n")
        p = ROOT / "assets" / f"profile-{theme}.svg"
        p.write_text(svg, encoding="utf-8", newline="\n")
        print(f"{p.relative_to(ROOT)}  {len(svg.encode()) / 1024:.1f} KB")
    sync_readme(desc)


def describe():
    """Plain-text version of the graphic: the SVG <desc> and the README alt text."""
    steps = " ".join(f"{num} {title}: {body}" for num, title, body in STEPS)
    return (f"{' '.join(NAME).title()}. {LEDE[0]} {LEDE[1]} {steps} "
            "Illustrated by an isometric mobile robot: a wheeled base carrying a six-axis arm "
            "that slowly lifts a part off the floor and sets it back down.")


def sync_readme(alt):
    """Keep the README's alt text in step with the graphic."""
    readme = ROOT / "README.md"
    if not readme.exists():
        return
    md = readme.read_text(encoding="utf-8")
    new, k = re.subn(r'(<img src="[^"]*profile-light\.svg"[^>]*\balt=")[^"]*(")',
                     lambda m: m.group(1) + alt.replace('"', "&quot;") + m.group(2), md)
    if k != 1:
        sys.exit("README.md: expected exactly one <img> of profile-light.svg with an alt attribute")
    if new != md:
        readme.write_text(new, encoding="utf-8", newline="\n")
        print("README.md alt text updated")


if __name__ == "__main__":
    main()
