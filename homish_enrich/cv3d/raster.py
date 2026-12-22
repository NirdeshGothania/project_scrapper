"""
Deterministic CPU renderer for the 3D floor plan (numpy + OpenCV + Pillow; no GPU, no OpenGL context,
no Blender) - the same input gives byte-identical images on any machine, like the 2D engine.

Pipeline (orthographic "axonometric" camera, the usual 3D floor-plan view):
  1. z-buffer rasterisation of every opaque triangle (back faces culled) at `supersample` x resolution,
     keeping per pixel the depth and the triangle id (a deferred G-buffer)
  2. shadow map: the same rasteriser from the sun (orthographic), 4-tap PCF lookup per pixel
  3. ambient occlusion from the depth buffer, plane-aware: each triangle's exact depth gradient predicts
     where a neighbour on the same plane would be, so flat floors seen at a slant get no false darkening
     and only real geometry (wall bases, furniture feet, corners) occludes
  4. shading in linear light: hemispheric ambient x AO + Lambert sun x shadow; floor finishes (planks /
     tiles / deck) evaluated per pixel from the world position (patterns.py)
  5. outlines: depth discontinuities (depth Laplacian) and creases between different flat surfaces
  6. glass: front-most glass layer blended over the opaque image
  7. downsample (area filter, in linear light) -> sRGB; room labels typeset on top where visible
"""

from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .build import Model
from .materials import linear_to_srgb8, material, srgb_to_linear
from .patterns import PATTERNS, frame_uv


@dataclass
class View:
    name: str
    azimuth: float = -30.0          # degrees: 0 = camera in front (plan bottom), negative = from the left
    elevation: float = 52.0         # degrees above the horizon (89.5 = straight down)


@dataclass
class RenderOptions:
    long_edge: int = 1600
    supersample: int = 2
    shadows: bool = True
    ambient_occlusion: bool = True
    outlines: bool = True
    labels: bool = True
    shadow_map: int = 2048
    margin: float = 0.06
    light: tuple = (0.32, 1.0, 0.42)       # direction TO the sun (world X right, Y up, Z front)
    ground_shadow: float = 0.3             # strength of cast shadows on the ground around the unit
    ambient: float = 0.58
    sun: float = 0.5
    fonts: tuple[str, str] | None = None   # (bold, regular) TTF paths
    vignette: float = 0.07                 # ground darkening towards the frame edges (0 = flat)
    badge: str = ""                        # corner tag ("3D VIEW"); empty = none
    badge_note: str = ""                   # grey note beside the tag


# ---------------------------------------------------------------------------------------------- geometry
def _basis(direction) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    ref = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.999 else np.array([0.0, 0.0, -1.0])
    r = np.cross(d, ref)
    r /= np.linalg.norm(r)
    u = np.cross(r, d)
    return r, u, d


def view_basis(view: View):
    az, el = math.radians(view.azimuth), math.radians(min(view.elevation, 89.5))
    cam = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    return _basis(-cam)


@dataclass
class _Tris:
    P: np.ndarray            # (T, 3, 3) world
    N: np.ndarray            # (T, 3) face normals
    color: np.ndarray        # (T, 3) sRGB 0-255
    alpha: np.ndarray        # (T,)
    double: np.ndarray       # (T,) bool
    sid: np.ndarray          # (T,) surface id (global)
    pattern: np.ndarray      # (T,) index into patterns list, -1 none
    ground: np.ndarray       # (T,) bool
    patterns: list           # [(kind, pattern dict)]
    blocking: np.ndarray     # (T,) bool: walls / openings (hide a room label behind them)
    node: np.ndarray         # (T,) index of the node in the model


def _collect(model: Model) -> _Tris:
    P, N, C, A, D, S, PT, G, B, NI = [], [], [], [], [], [], [], [], [], []
    patterns: list = []
    for ni, node in enumerate(model.nodes):
        pidx = -1
        if node.pattern and node.pattern.get("kind") in PATTERNS:
            patterns.append((node.pattern["kind"], node.pattern))
            pidx = len(patterns) - 1
        for p in node.prims:
            T = p.positions.reshape(-1, 3, 3).astype(np.float64)
            if not len(T):
                continue
            fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            m = material(p.material)
            n = len(T)
            P.append(T)
            N.append(fn)
            C.append(np.tile(np.asarray(m.color, np.float32), (n, 1)))
            A.append(np.full(n, m.alpha, np.float32))
            D.append(np.full(n, m.double_sided))
            S.append(p.surfaces.astype(np.int64) + (ni + 1) * 1_000_000)
            PT.append(np.full(n, pidx if (pidx >= 0 and m.pattern == node.pattern["kind"]) else -1, np.int32))
            G.append(np.full(n, node.group == "ground"))
            B.append(np.full(n, node.group in ("walls", "openings")))
            NI.append(np.full(n, ni, np.int32))
    return _Tris(np.concatenate(P), np.concatenate(N), np.concatenate(C), np.concatenate(A), np.concatenate(D),
                 np.concatenate(S), np.concatenate(PT), np.concatenate(G), patterns, np.concatenate(B),
                 np.concatenate(NI))


def _ground_node(model: Model):
    from .mesh import MeshBuilder
    lo, hi = model.bounds()
    c = (lo + hi) / 2
    r = float(max(hi - lo)) * 4 + 5.0
    b = MeshBuilder()
    b.face("ground", [(c[0] - r, lo[1] - 0.002, c[2] - r), (c[0] + r, lo[1] - 0.002, c[2] - r),
                      (c[0] + r, lo[1] - 0.002, c[2] + r), (c[0] - r, lo[1] - 0.002, c[2] + r)], (0, 1, 0))
    return b.node("ground", "ground")


# ---------------------------------------------------------------------------------------------- rasteriser
def rasterize(X, Y, Z, W: int, H: int, ids=None, zbuf=None, ibuf=None):
    """z-buffer triangles given in pixel coordinates (X, Y: (T, 3)) with view depth Z (T, 3); smaller Z wins.
    Pixel (i, j) is covered when its centre (i + 0.5, j + 0.5) is inside. Returns (zbuf, ibuf, zx, zy):
    zx / zy = each triangle's depth gradient per pixel (exact, the triangle is planar)."""
    if zbuf is None:
        zbuf = np.full((H, W), np.inf, np.float32)
    if ibuf is None and ids is not None:
        ibuf = np.full((H, W), -1, np.int32)
    x0, x1, x2 = X[:, 0], X[:, 1], X[:, 2]
    y0, y1, y2 = Y[:, 0], Y[:, 1], Y[:, 2]
    A = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    ok = np.abs(A) > 1e-9
    inv = np.where(ok, 1.0 / np.where(ok, A, 1.0), 0.0)
    # barycentrics relative to vertex 0 (small numbers -> float32 is exact enough): w0 = 1 + ..., w1, w2
    e0x, e0y = ((y1 - y2) * inv).astype(np.float32), ((x2 - x1) * inv).astype(np.float32)
    e1x, e1y = ((y2 - y0) * inv).astype(np.float32), ((x0 - x2) * inv).astype(np.float32)
    e2x, e2y = ((y0 - y1) * inv).astype(np.float32), ((x1 - x0) * inv).astype(np.float32)
    z0, z1, z2 = Z[:, 0], Z[:, 1], Z[:, 2]
    zx = (e1x * (z1 - z0) + e2x * (z2 - z0)).astype(np.float32)
    zy = (e1y * (z1 - z0) + e2y * (z2 - z0)).astype(np.float32)
    xa = np.clip(np.ceil(X.min(1) - 0.5), 0, W).astype(np.int64)
    xb = np.clip(np.floor(X.max(1) - 0.5), -1, W - 1).astype(np.int64)
    ya = np.clip(np.ceil(Y.min(1) - 0.5), 0, H).astype(np.int64)
    yb = np.clip(np.floor(Y.max(1) - 0.5), -1, H - 1).astype(np.int64)
    todo = np.nonzero(ok & (xb >= xa) & (yb >= ya))[0]
    cx = np.arange(W, dtype=np.float64) + 0.5
    cy = (np.arange(H, dtype=np.float64) + 0.5)[:, None]
    eps = np.float32(-1e-6)
    for t in todo:
        a, b, c, d = xa[t], xb[t] + 1, ya[t], yb[t] + 1
        xs = (cx[a:b] - x0[t]).astype(np.float32)
        ys = (cy[c:d] - y0[t]).astype(np.float32)
        w1 = e1x[t] * xs + e1y[t] * ys
        w2 = e2x[t] * xs + e2y[t] * ys
        m = (w1 >= eps) & (w2 >= eps) & (w1 + w2 <= 1 - eps)
        if not m.any():
            continue
        z = np.float32(z0[t]) + zx[t] * xs + zy[t] * ys
        zs = zbuf[c:d, a:b]
        m &= z < zs
        zs[m] = z[m]
        if ibuf is not None:
            ibuf[c:d, a:b][m] = ids[t]
    return zbuf, ibuf, zx, zy


def _shift(a: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    """out[y, x] = a[y + dy, x + dx] (fill outside)."""
    H, W = a.shape[:2]
    out = np.full_like(a, fill)
    ys0, ys1 = max(0, -dy), min(H, H - dy)
    xs0, xs1 = max(0, -dx), min(W, W - dx)
    if ys1 > ys0 and xs1 > xs0:
        out[ys0:ys1, xs0:xs1] = a[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
    return out


# ---------------------------------------------------------------------------------------------- passes
def _ambient_occlusion(z, gx, gy, scale: float) -> np.ndarray:
    """Plane-aware screen-space AO (see module doc). z: depth (m), gx / gy: depth gradient (m / px)."""
    r = float(np.clip(0.4 * scale, 3, 56))
    occ = np.zeros_like(z)
    n = 0
    fz = np.where(np.isfinite(z), z, 1e6).astype(np.float32)
    for k in range(12):
        ang = 2 * math.pi * k / 12 + (0.26 if k % 2 else 0.0)
        rr = r * (0.45 if k % 2 else 1.0)
        dx, dy = int(round(rr * math.cos(ang))), int(round(rr * math.sin(ang)))
        if dx == 0 and dy == 0:
            continue
        nb = _shift(fz, dx, dy, 1e6)
        diff = (fz + gx * dx + gy * dy) - nb                       # > 0: the neighbour sticks out of the plane
        occ += np.clip(diff / 0.15, 0, 1) * (diff < 1.0)
        n += 1
    ao = 1.0 - 0.8 * occ / max(n, 1)
    ao = cv2.GaussianBlur(ao, (0, 0), max(1.0, r / 5))
    return np.clip(ao, 0.3, 1.0).astype(np.float32)


def _edges(z, valid, s, c, scale: float) -> np.ndarray:
    """Outline mask: depth discontinuities (the depth of a plane is linear on screen, so its Laplacian is
    zero except at silhouettes) and creases where two different flat surfaces with different normals meet.
    s: surface id per pixel, c: normal class per pixel."""
    fz = np.where(np.isfinite(z), z, 1e6).astype(np.float32)
    pad = np.pad(fz, 1, mode="edge")
    lap = np.abs(4 * fz - pad[1:-1, :-2] - pad[1:-1, 2:] - pad[:-2, 1:-1] - pad[2:, 1:-1])
    E = lap > max(0.025, 2.5 / scale)
    for dx, dy in ((1, 0), (0, 1)):
        E |= (s != _shift(s, dx, dy, -1)) & (c != _shift(c, dx, dy, -1)) & _shift(valid, dx, dy, False)
    return E.astype(np.float32)


_LUT = srgb_to_linear(np.arange(256))          # sRGB 8-bit -> linear


def _normal_class(N: np.ndarray) -> np.ndarray:
    q = np.round(N * 20).astype(np.int64) + 64
    return q[:, 0] * 16384 + q[:, 1] * 128 + q[:, 2]


# ---------------------------------------------------------------------------------------------- main
def render(model: Model, view: View, ro: RenderOptions | None = None) -> tuple[bytes, int, int, dict]:
    ro = ro or RenderOptions()
    t0 = time.time()
    nodes = list(model.nodes) + [_ground_node(model)]
    tr = _collect(Model(nodes, model.labels))
    right, up, vdir = view_basis(view)
    # frame the model's actual silhouette (its bounding box corners would leave empty bands in an axo view)
    pts = tr.P[~tr.ground].reshape(-1, 3)
    sx, sy = pts @ right, pts @ up
    ss = max(1, int(ro.supersample))
    L = ro.long_edge * ss
    ext_x, ext_y = sx.max() - sx.min(), sy.max() - sy.min()
    usable = L * (1 - 2 * ro.margin)
    scale = usable / max(ext_x, ext_y, 1e-6)                         # px per metre (supersampled)
    W = max(8, int(round(ext_x * scale + 2 * ro.margin * L)) // ss * ss)
    H = max(8, int(round(ext_y * scale + 2 * ro.margin * L)) // ss * ss)
    ox = sx.min() - ro.margin * L / scale
    oy = sy.max() + ro.margin * L / scale

    P = tr.P.reshape(-1, 3)
    PX = ((P @ right - ox) * scale).reshape(-1, 3)
    PY = ((oy - P @ up) * scale).reshape(-1, 3)
    PZ = (P @ vdir).reshape(-1, 3)
    facing = (tr.N @ vdir) < 1e-6
    opaque = (tr.alpha >= 1.0) & (facing | tr.double)
    ids_all = np.arange(len(tr.P), dtype=np.int32)
    gx_t = np.zeros(len(tr.P), np.float32)
    gy_t = np.zeros(len(tr.P), np.float32)
    # the ground plane fills the frame: its depth is set in closed form instead of rasterising two huge
    # triangles (P = sx*right + sy*up + t*vdir with P.y = ground level, solved for t)
    gidx = np.nonzero(tr.ground)[0]
    g_y = float(tr.P[gidx[0], 0, 1])
    r1, u1, v1 = float(right[1]), float(up[1]), float(vdir[1])
    cols_s = (np.arange(W, dtype=np.float64) + 0.5) / scale + ox
    rows_s = oy - (np.arange(H, dtype=np.float64) + 0.5) / scale
    zbuf = ((g_y - cols_s[None, :] * r1 - rows_s[:, None] * u1) / v1).astype(np.float32)
    ibuf = np.full((H, W), gidx[0], np.int32)
    gx_t[gidx], gy_t[gidx] = -r1 / (scale * v1), u1 / (scale * v1)
    oi = np.nonzero(opaque & ~tr.ground)[0]
    zbuf, ibuf, zx_o, zy_o = rasterize(PX[oi], PY[oi], PZ[oi], W, H, ids=ids_all[oi], zbuf=zbuf, ibuf=ibuf)
    gx_t[oi], gy_t[oi] = zx_o, zy_o
    valid = ibuf >= 0
    ib = np.where(valid, ibuf, 0)

    # ---------------------------------------------------------------- shadow map
    Ld = np.asarray(ro.light, float)
    Ld /= np.linalg.norm(Ld)
    sm = None
    if ro.shadows:
        lr, lu, ld = _basis(-Ld)
        caster = np.nonzero((tr.alpha >= 1.0) & ~tr.ground)[0]
        Pc = tr.P[caster].reshape(-1, 3)
        lx, ly = Pc @ lr, Pc @ lu
        R = int(ro.shadow_map)
        pad = 0.02 * max(lx.max() - lx.min(), ly.max() - ly.min())
        lminx, lmaxy = lx.min() - pad, ly.max() + pad
        ls = (R - 1) / max(lx.max() - lx.min() + 2 * pad, ly.max() - ly.min() + 2 * pad)
        sz, _, _, _ = rasterize(((lx - lminx) * ls).reshape(-1, 3), ((lmaxy - ly) * ls).reshape(-1, 3),
                                (Pc @ ld).reshape(-1, 3), R, R)
        sm = (sz, lr, lu, ld, lminx, lmaxy, ls, R)

    # ---------------------------------------------------------------- AO + outlines (full frame, 1 channel)
    ao = None
    if ro.ambient_occlusion:                  # low-frequency: computed at half resolution, then upsampled
        ao = _ambient_occlusion(zbuf[::2, ::2], gx_t[ib[::2, ::2]] * 2, gy_t[ib[::2, ::2]] * 2, scale / 2)
        ao = cv2.resize(ao, (W, H), interpolation=cv2.INTER_LINEAR)
    edges = None
    if ro.outlines:
        s = np.where(valid, tr.sid[ib], -1)
        c = np.where(valid, _normal_class(tr.N)[ib], -1)
        edges = _edges(zbuf, valid, s, c, scale)
        g = tr.ground[ib] & valid                                     # no lines inside the ground plane
        edges[g & _shift(g, 1, 0, True) & _shift(g, 0, 1, True)] = 0

    # ---------------------------------------------------------------- shading (bands)
    out = np.zeros((H, W, 3), np.float32)
    # per-triangle terms, gathered per pixel by triangle id
    lin_t = _LUT[tr.color.astype(np.uint8)]                                     # (T, 3) linear albedo
    ndl_t = np.clip(tr.N @ Ld, 0, 1).astype(np.float32)
    amb_t = (ro.ambient * (0.78 + 0.22 * tr.N[:, 1])).astype(np.float32)
    patt_t = np.where(tr.N[:, 1] > 0.5, tr.pattern, -1).astype(np.int32)
    # a pixel's world point is linear in (column, row, depth): P = O + c*cv + r*rv + z*vdir
    O = ox * right + oy * up
    cv_, rv_ = right / scale, -up / scale

    def lin_coef(vec):
        vec = np.asarray(vec, float)
        return float(O @ vec), float(cv_ @ vec), float(rv_ @ vec), float(vdir @ vec)
    px_m = 1.0 / scale
    band = 512
    colc = (np.arange(W, dtype=np.float32) + 0.5)[None, :]
    for r0 in range(0, H, band):
        r1 = min(H, r0 + band)
        idb = ib[r0:r1]
        zb = zbuf[r0:r1]
        rowc = (np.arange(r0, r1, dtype=np.float32) + 0.5)[:, None]
        lin = lin_t[idb]
        pt = patt_t[idb]
        for k, (kind, pat) in enumerate(tr.patterns):
            m = pt == k
            if m.any():
                rr, cc = np.nonzero(m)
                zz = zb[m].astype(np.float64)
                Xw = sum(c * v for c, v in zip(lin_coef((1, 0, 0)), (1.0, cc + 0.5, rr + r0 + 0.5, zz)))
                Zw = sum(c * v for c, v in zip(lin_coef((0, 0, 1)), (1.0, cc + 0.5, rr + r0 + 0.5, zz)))
                u, v = frame_uv(Xw, Zw, pat)
                lin[m] *= (PATTERNS[kind](u, v, px=px_m) ** 2.2)[:, None]       # brightness factor -> linear
        ndl = ndl_t[idb]
        light = amb_t[idb] * (ao[r0:r1] if ao is not None else 1.0)
        if sm is not None:
            sz, lr, lu, ld, lminx, lmaxy, ls, R = sm
            a = lin_coef(lr)
            qx = ((a[0] - lminx) + a[1] * colc + a[2] * rowc + a[3] * zb) * ls
            a = lin_coef(lu)
            qy = ((lmaxy - a[0]) - a[1] * colc - a[2] * rowc - a[3] * zb) * ls
            a = lin_coef(ld)
            qd = a[0] + a[1] * colc + a[2] * rowc + a[3] * zb + (2.5 / ls + 0.01)    # with depth bias
            acc = np.zeros_like(ndl)
            for o_ in ((-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)):
                ix = np.clip(qx + o_[0], 0, R - 1).astype(np.int32)
                iy = np.clip(qy + o_[1], 0, R - 1).astype(np.int32)
                acc += qd <= sz[iy, ix]
            lit = acc * 0.25
            gnd = tr.ground[idb]
            # looking straight down, a cast shadow on the ground reads as a grey patch, not as height
            gs = ro.ground_shadow * (0.45 if view.elevation > 80 else 1.0)
            lit[gnd] = 1.0 - gs * (1.0 - lit[gnd])
            light = light + ro.sun * ndl * lit
        else:
            light = light + ro.sun * ndl
        gnd = tr.ground[idb]
        if ro.vignette and gnd.any():          # the ground fades gently towards the frame edges
            ux = (colc - W / 2) / (W / 2)
            uy = (rowc - H / 2) / (H / 2)
            fade = (1.0 - ro.vignette * np.clip(ux * ux * 0.6 + uy * uy * 0.6, 0, 1.2)).astype(np.float32)
            light = np.where(gnd, light * fade, light)
        out[r0:r1] = lin * light[..., None]

    if edges is not None:
        out *= (1.0 - 0.5 * edges)[..., None]

    # ---------------------------------------------------------------- glass
    gi = np.nonzero(tr.alpha < 1.0)[0]
    if len(gi):
        gz, gb, _, _ = rasterize(PX[gi], PY[gi], PZ[gi], W, H, ids=gi.astype(np.int32))
        m = (gb >= 0) & (gz < zbuf)
        if m.any():
            g = gb[m]
            a = tr.alpha[g][:, None]
            gl = srgb_to_linear(tr.color[g]) * (ro.ambient + ro.sun * 0.7)
            out[m] = out[m] * (1 - a) + gl * a + 0.03

    # ---------------------------------------------------------------- resolve
    if ss > 1:
        out = cv2.resize(out, (W // ss, H // ss), interpolation=cv2.INTER_AREA)
    img = linear_to_srgb8(out)
    from PIL import Image
    pil = Image.fromarray(img)
    if ro.labels and model.labels and ro.fonts:
        _draw_labels(pil, model, zbuf, ib, tr, right, up, vdir, ox, oy, scale, ss, ro)
    if ro.badge and ro.fonts:
        from .labels import draw_badge
        draw_badge(pil, ro.badge, ro.badge_note, ro.fonts)
    buf = io.BytesIO()
    pil.save(buf, "PNG", compress_level=6)
    info = {"view": view.name, "azimuth": view.azimuth, "elevation": view.elevation, "width": pil.width,
            "height": pil.height, "triangles": int(len(tr.P)), "seconds": round(time.time() - t0, 2)}
    return buf.getvalue(), pil.width, pil.height, info


def _draw_labels(pil, model: Model, zbuf, ib, tr: _Tris, right, up, vdir, ox, oy, scale, ss, ro: RenderOptions):
    """Room label cards (labels.py). A label whose spot on the floor is hidden behind a wall moves to the
    nearest visible part of its own room; furniture does not hide a label (the card floats over it)."""
    from .labels import Placed, draw_cards, pretty_dim, pretty_name, visible_spot
    floor_node = {n.extras.get("room_id"): i for i, n in enumerate(model.nodes) if n.group == "floors"}
    # per-pixel node index at output resolution (the supersampled buffers, strided)
    nd = tr.node[ib[ss // 2::ss, ss // 2::ss]]
    blocking = tr.blocking[ib[ss // 2::ss, ss // 2::ss]]
    Hs, Ws = nd.shape
    clear = max(pil.width, pil.height) * 0.03
    masks: dict = {}
    items = []

    def room_mask(ni):
        """The room's floor outline on screen minus every wall / opening pixel: where its card may sit
        (furniture inside the room is fine, the card floats over it)."""
        m = np.zeros((Hs, Ws), np.uint8)
        for prim in model.nodes[ni].prims:
            T = prim.positions.reshape(-1, 3, 3)
            T = T[T[:, :, 1].min(1) > -0.01]                          # the top faces
            if len(T):
                q = np.stack([(T @ right - ox) * scale / ss, (oy - T @ up) * scale / ss], -1)
                cv2.fillPoly(m, [np.round(t * 8).astype(np.int32) for t in q], 1, shift=3)
        return (m > 0) & ~blocking

    for lab in model.labels:
        p = np.asarray(lab.anchor)
        x, y = (p @ right - ox) * scale / ss, (oy - p @ up) * scale / ss
        if not (0 <= x < Ws and 0 <= y < Hs):
            continue
        ni = floor_node.get(lab.room_id)
        if ni is not None:
            if ni not in masks:
                masks[ni] = room_mask(ni)
            x, y = visible_spot(x, y, masks[ni], clear)
        name, dim = pretty_name(lab.name), pretty_dim(lab.dim)
        if not name:                          # a size with no room name (ducts, shafts): clutter in 3D
            continue
        items.append(Placed(name, dim, lab.kind, x, y))
    # big rooms first: they get their wanted spot, small ones are nudged around them
    order = {"living": 0, "bedroom": 1, "kitchen": 2, "dining": 2}
    items.sort(key=lambda it: (order.get(it.kind, 3), it.y, it.x))
    draw_cards(pil, items, ro.fonts)
