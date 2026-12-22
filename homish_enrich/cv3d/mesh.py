"""
Triangle meshes for the 3D floor plan.

World frame = the glTF frame: metres, X to the right (plan x), Y up, Z towards the viewer (plan y, image
rows). Seen from above (+Y) it is the 2D plan, not mirrored, so plan pixels map to the world with
X = x * S, Z = y * S (S = metres per plan pixel).

MeshBuilder collects triangles per material for one object. Every face is oriented by an explicit
outward normal (triangles whose winding disagrees are flipped), so the output is always consistently
wound for back-face culling and glTF viewers. Transforms (MeshBuilder.frame) must be proper (rotation,
translation, positive uniform scale) - they keep that orientation.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

FT = 0.3048                                    # metres per foot


@dataclass
class Prim:
    material: str
    positions: np.ndarray                      # (N, 3) float32
    normals: np.ndarray                        # (N, 3) float32, unit
    indices: np.ndarray                        # (M, 3) uint32
    surfaces: np.ndarray                       # (M,) int32: triangles of one flat face / one curved surface


@dataclass
class Node:
    name: str
    group: str                                 # walls | openings | floors | slab | furniture | ground
    prims: list[Prim]
    extras: dict = field(default_factory=dict)
    pattern: dict | None = None                # floor finish: {"kind", "angle", "origin": [X, Z]}

    @property
    def triangles(self) -> int:
        return int(sum(len(p.indices) for p in self.prims))

    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        pts = [p.positions for p in self.prims if len(p.positions)]
        if not pts:
            return None
        a = np.concatenate(pts)
        return a.min(0), a.max(0)


# ---------------------------------------------------------------------------------------------- 2D helpers
def signed_area(pts) -> float:
    p = np.asarray(pts, float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clean(pts, eps=1e-9):
    out = []
    for p in pts:
        p = (float(p[0]), float(p[1]))
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > eps:
            out.append(p)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps:
        out.pop()
    # drop collinear points
    i, changed = 0, True
    while changed and len(out) > 3:
        changed = False
        n = len(out)
        for i in range(n):
            a, b, c = out[i - 1], out[i], out[(i + 1) % n]
            if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) <= eps * 10:
                out.pop(i)
                changed = True
                break
    return out


def ear_clip(pts) -> list[tuple]:
    """Triangulate a simple polygon (no holes). Returns triangles as 3 (x, y) tuples, CCW."""
    p = _clean(pts)
    if len(p) < 3:
        return []
    if signed_area(p) < 0:
        p = p[::-1]
    idx = list(range(len(p)))
    tris = []

    def inside(pt, a, b, c):
        d1 = (pt[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (pt[1] - b[1])
        d2 = (pt[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (pt[1] - c[1])
        d3 = (pt[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (pt[1] - a[1])
        neg = (d1 < -1e-12) or (d2 < -1e-12) or (d3 < -1e-12)
        pos = (d1 > 1e-12) or (d2 > 1e-12) or (d3 > 1e-12)
        return not (neg and pos)

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        n = len(idx)
        clipped = False
        for k in range(n):
            ia, ib, ic = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = p[ia], p[ib], p[ic]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12:
                continue                                       # reflex corner
            if any(inside(p[j], a, b, c) for j in idx if j not in (ia, ib, ic)):
                continue
            tris.append((a, b, c))
            idx.pop(k)
            clipped = True
            break
        if not clipped:                                        # numerically stuck: fan the rest
            for k in range(1, len(idx) - 1):
                tris.append((p[idx[0]], p[idx[k]], p[idx[k + 1]]))
            return tris
    if len(idx) == 3:
        tris.append((p[idx[0]], p[idx[1]], p[idx[2]]))
    return tris


def triangulate(pts) -> list[tuple]:
    """Polygon -> triangles. Shapely's constrained Delaunay (shapely >= 2.1) when available, which keeps the
    original vertices and handles any simple polygon; otherwise ear clipping."""
    p = _clean(pts)
    if len(p) < 3:
        return []
    if len(p) > 4:
        try:
            import shapely
            from shapely.geometry import Polygon
            if hasattr(shapely, "constrained_delaunay_triangles"):
                poly = Polygon(p)
                if poly.is_valid and poly.area > 0:
                    out = []
                    for g in shapely.constrained_delaunay_triangles(poly).geoms:
                        c = list(g.exterior.coords)[:3]
                        out.append(tuple((float(x), float(y)) for x, y in c))
                    if out:
                        return out
        except Exception:                                      # noqa: BLE001 - fall back to ear clipping
            pass
    return ear_clip(p)


# ---------------------------------------------------------------------------------------------- builder
class MeshBuilder:
    def __init__(self):
        self._p: dict[str, list] = {}
        self._n: dict[str, list] = {}
        self._s: dict[str, list] = {}
        self._surface = 0
        self.M = np.eye(4)

    # ------------------------------------------------------------------ transforms
    @contextmanager
    def frame(self, M: np.ndarray):
        old = self.M
        self.M = old @ M
        try:
            yield self
        finally:
            self.M = old

    def _xp(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        return P @ self.M[:3, :3].T + self.M[:3, 3]

    def _xn(self, N):
        N = np.asarray(N, float).reshape(-1, 3) @ self.M[:3, :3].T
        return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    def new_surface(self) -> int:
        self._surface += 1
        return self._surface

    # ------------------------------------------------------------------ low level
    def tris(self, mat: str, P, N=None, want=None, surface: int | None = None):
        """Add triangles. P (T, 3, 3) local positions; N (T, 3, 3) vertex normals (default: flat);
        want (T, 3) or (3,) outward direction: triangles wound the other way are flipped."""
        P = np.asarray(P, float).reshape(-1, 3, 3)
        if not len(P):
            return
        face = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        fl = np.linalg.norm(face, axis=1)
        keep = fl > 1e-14
        P, face, fl = P[keep], face[keep], fl[keep]
        if N is not None:
            N = np.asarray(N, float).reshape(-1, 3, 3)[keep]
        if not len(P):
            return
        face = face / fl[:, None]
        if want is not None:
            want = np.asarray(want, float)
            if want.ndim == 2:
                want = want[keep]
            w = np.broadcast_to(want, face.shape)
            flip = np.einsum("ij,ij->i", face, w) < 0
            if flip.any():
                P[flip] = P[flip][:, [0, 2, 1]]
                face[flip] *= -1
                if N is not None:
                    N[flip] = N[flip][:, [0, 2, 1]]
        if N is None:
            N = np.repeat(face[:, None, :], 3, axis=1)
        Pw = self._xp(P.reshape(-1, 3)).reshape(-1, 3, 3)
        Nw = self._xn(N.reshape(-1, 3)).reshape(-1, 3, 3)
        sid = self.new_surface() if surface is None else surface
        self._p.setdefault(mat, []).append(Pw)
        self._n.setdefault(mat, []).append(Nw)
        self._s.setdefault(mat, []).append(np.full(len(Pw), sid, np.int32))

    def face(self, mat: str, pts, normal):
        """A planar convex polygon (3D points) with its outward normal."""
        pts = np.asarray(pts, float)
        T = [(pts[0], pts[i], pts[i + 1]) for i in range(1, len(pts) - 1)]
        self.tris(mat, T, want=normal)

    # ------------------------------------------------------------------ solids
    def box(self, x0, x1, y0, y1, z0, z1, mat: str, top: str | None = None, bottom: bool = False,
            sides: str | None = None):
        """Axis-aligned box (local frame). top / sides: other materials for those faces."""
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        z0, z1 = sorted((z0, z1))
        if x1 - x0 < 1e-9 or y1 - y0 < 1e-9 or z1 - z0 < 1e-9:
            return
        s = sides or mat
        self.face(top or mat, [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0))
        if bottom:
            self.face(mat, [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0))
        self.face(s, [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1))
        self.face(s, [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, -1))
        self.face(s, [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], (1, 0, 0))
        self.face(s, [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0))

    def prism(self, poly_xz, y0, y1, mat: str, top: str | None = None, bottom: bool = False,
              sides: str | None = None):
        """Vertical extrusion of a simple polygon given in (x, z)."""
        p = _clean(poly_xz)
        if len(p) < 3 or y1 - y0 < 1e-9:
            return
        if signed_area(p) < 0:                         # CCW in (x, z) taken as (x, y)
            p = p[::-1]
        tris = triangulate(p)
        if tris:
            T = [[(a[0], y1, a[1]), (b[0], y1, b[1]), (c[0], y1, c[1])] for a, b, c in tris]
            self.tris(top or mat, T, want=(0, 1, 0))
            if bottom:
                T = [[(a[0], y0, a[1]), (b[0], y0, b[1]), (c[0], y0, c[1])] for a, b, c in tris]
                self.tris(mat, T, want=(0, -1, 0))
        n = len(p)
        for i in range(n):
            a, b = p[i], p[(i + 1) % n]
            dx, dz = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dz)
            if L < 1e-12:
                continue
            # CCW in (x, z): the outward normal of an edge (dx, dz) is (dz, -dx) in the (x, z) plane
            out = (dz / L, 0.0, -dx / L)
            self.face(sides or mat, [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], out)

    def cylinder(self, cx, cz, rx, rz, y0, y1, mat: str, n: int = 20, top: str | None = None,
                 bottom: bool = False):
        """Vertical (elliptic) cylinder with smooth sides."""
        if y1 - y0 < 1e-9 or rx <= 0 or rz <= 0:
            return
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ca, sa = np.cos(a), np.sin(a)
        X, Z = cx + rx * ca, cz + rz * sa
        nx, nz = ca / rx, sa / rz
        nl = np.hypot(nx, nz)
        nx, nz = nx / nl, nz / nl
        T, N, W = [], [], []
        for i in range(n):
            j = (i + 1) % n
            q = [(X[i], y0, Z[i]), (X[j], y0, Z[j]), (X[j], y1, Z[j]), (X[i], y1, Z[i])]
            qn = [(nx[i], 0, nz[i]), (nx[j], 0, nz[j]), (nx[j], 0, nz[j]), (nx[i], 0, nz[i])]
            mid = ((nx[i] + nx[j]) / 2, 0, (nz[i] + nz[j]) / 2)
            T += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
            N += [[qn[0], qn[1], qn[2]], [qn[0], qn[2], qn[3]]]
            W += [mid, mid]
        self.tris(mat, T, N, want=np.array(W))
        cap = [(X[i], Z[i]) for i in range(n)]
        self.tris(top or mat, [[(cx, y1, cz), (cap[i][0], y1, cap[i][1]), (cap[(i + 1) % n][0], y1, cap[(i + 1) % n][1])]
                               for i in range(n)], want=(0, 1, 0))
        if bottom:
            self.tris(mat, [[(cx, y0, cz), (cap[i][0], y0, cap[i][1]), (cap[(i + 1) % n][0], y0, cap[(i + 1) % n][1])]
                            for i in range(n)], want=(0, -1, 0))

    def cylinder_axis(self, p0, p1, r, mat: str, n: int = 16, cap: str | None = None):
        """Cylinder between two points (any direction), smooth sides, both ends capped."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = p1 - p0
        L = np.linalg.norm(ax)
        if L < 1e-9 or r <= 0:
            return
        ax /= L
        ref = np.array([0, 1, 0]) if abs(ax[1]) < 0.9 else np.array([1, 0, 0])
        u = np.cross(ax, ref)
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rad = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
        A, B = p0 + r * rad, p1 + r * rad
        T, N, W = [], [], []
        for i in range(n):
            j = (i + 1) % n
            T += [[A[i], A[j], B[j]], [A[i], B[j], B[i]]]
            N += [[rad[i], rad[j], rad[j]], [rad[i], rad[j], rad[i]]]
            m = (rad[i] + rad[j]) / 2
            W += [m, m]
        self.tris(mat, T, N, want=np.array(W))
        self.tris(cap or mat, [[p1, B[i], B[(i + 1) % n]] for i in range(n)], want=ax)
        self.tris(cap or mat, [[p0, A[i], A[(i + 1) % n]] for i in range(n)], want=-ax)

    def sphere(self, c, rx, ry, rz, mat: str, n: int = 14, m: int = 8, y_min: float | None = None):
        """(Ellipsoidal) sphere with smooth normals; y_min cuts the bottom off flat (a cushion, a bush)."""
        c = np.asarray(c, float)
        th = np.linspace(0, np.pi, m + 1)
        ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
        S = np.stack([np.sin(th)[:, None] * np.cos(ph)[None, :], np.cos(th)[:, None] * np.ones_like(ph)[None, :],
                      np.sin(th)[:, None] * np.sin(ph)[None, :]], -1)                   # (m+1, n, 3) unit
        P = c + S * np.array([rx, ry, rz])
        if y_min is not None:
            P[..., 1] = np.maximum(P[..., 1], y_min)
        Nn = S / np.array([rx, ry, rz])
        Nn /= np.linalg.norm(Nn, axis=-1, keepdims=True)
        T, N, W = [], [], []
        for i in range(m):
            for j in range(n):
                k = (j + 1) % n
                q = [P[i, j], P[i, k], P[i + 1, k], P[i + 1, j]]
                qn = [Nn[i, j], Nn[i, k], Nn[i + 1, k], Nn[i + 1, j]]
                w = (qn[0] + qn[1] + qn[2] + qn[3]) / 4
                T += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                N += [[qn[0], qn[1], qn[2]], [qn[0], qn[2], qn[3]]]
                W += [w, w]
        self.tris(mat, T, N, want=np.array(W))

    # ------------------------------------------------------------------ output
    def node(self, name: str, group: str, extras: dict | None = None, pattern: dict | None = None) -> Node:
        prims = []
        for mat in self._p:
            P = np.concatenate(self._p[mat]).astype(np.float32)          # (T, 3, 3)
            N = np.concatenate(self._n[mat]).astype(np.float32)
            S = np.concatenate(self._s[mat]).astype(np.int32)
            T = len(P)
            prims.append(Prim(mat, P.reshape(-1, 3), N.reshape(-1, 3),
                              np.arange(T * 3, dtype=np.uint32).reshape(-1, 3), S))
        return Node(name, group, prims, extras or {}, pattern)

    @property
    def empty(self) -> bool:
        return not self._p


# ---------------------------------------------------------------------------------------------- matrices
def translate(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = (x, y, z)
    return M


def scale(s: float) -> np.ndarray:
    M = np.eye(4)
    M[0, 0] = M[1, 1] = M[2, 2] = s
    return M


def plan_rotation(a00, a01, a10, a11, tx=0.0, tz=0.0) -> np.ndarray:
    """A 2D map of the plan (x, z) -> (a00 x + a01 z + tx, a10 x + a11 z + tz), Y untouched."""
    M = np.eye(4)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = a00, a01, a10, a11
    M[0, 3], M[2, 3] = tx, tz
    return M


# icon rotation (icons.place): 0 wall above, 90 right, 180 below, 270 left - local (u, v) -> plan (x, y)
ROT = {0: (1, 0, 0, 1), 90: (0, -1, 1, 0), 180: (-1, 0, 0, -1), 270: (0, 1, -1, 0)}
