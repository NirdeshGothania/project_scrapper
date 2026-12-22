"""
glTF 2.0 binary (.glb) writer for the 3D floor plan - no dependency beyond numpy + Pillow.

The file opens in any glTF viewer: three.js / <model-viewer> on the web, Blender, Windows 3D Viewer,
Babylon.js, Unity / Unreal importers. Layout:

  scene "floor_plan" -> root node (extras: units, px_per_ft, room schedule, engine)
      walls / lintels_sills / windows / railings / doors / floor_<room> / slab / <icon>_<n>
  one mesh per node, one primitive per material (POSITION, NORMAL, TEXCOORD_0 on textured floors, uint32
  indices); PBR metallic-roughness materials (base colour as linear factors); glass alphaMode BLEND;
  floor finishes as baked repeating PNG textures (patterns.texture) with UVs set out from the room corner.
Node names and extras let a web viewer hide the walls, highlight a room or list furniture.
"""

from __future__ import annotations

import io
import json
import struct
from typing import Any

import numpy as np

from .materials import material, srgb_to_linear
from .mesh import Node
from .patterns import PERIOD, frame_uv, texture

GLB_MAGIC = 0x46546C67                 # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def view(self, raw: bytes, target: int | None = None) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        v: dict[str, Any] = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target:
            v["target"] = target
        self.data.extend(raw)
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr: np.ndarray, kind: str, comp: int, target: int | None, minmax: bool = False) -> int:
        a = np.ascontiguousarray(arr)
        acc: dict[str, Any] = {"bufferView": self.view(a.tobytes(), target), "componentType": comp,
                               "count": int(a.shape[0]), "type": kind}
        if minmax:
            acc["min"] = [float(x) for x in a.min(0)]
            acc["max"] = [float(x) for x in a.max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def to_glb(nodes: list[Node], extras: dict | None = None, texture_size: int = 512) -> bytes:
    buf = _Buf()
    mats: list[dict] = []
    mat_index: dict[tuple, int] = {}
    images: list[dict] = []
    textures: list[dict] = []
    tex_index: dict[str, int] = {}

    def tex_for(mat_name: str, kind: str) -> int:
        key = f"{mat_name}:{kind}"
        if key not in tex_index:
            from PIL import Image
            img = Image.fromarray(texture(kind, material(mat_name).color, texture_size))
            out = io.BytesIO()
            img.save(out, "PNG", optimize=True)
            images.append({"bufferView": buf.view(out.getvalue()), "mimeType": "image/png", "name": key})
            textures.append({"source": len(images) - 1, "sampler": 0})
            tex_index[key] = len(textures) - 1
        return tex_index[key]

    def mat_for(name: str, textured_kind: str | None) -> int:
        key = (name, textured_kind)
        if key in mat_index:
            return mat_index[key]
        m = material(name)
        lin = [float(x) for x in srgb_to_linear(m.color)]
        pbr: dict[str, Any] = {"baseColorFactor": lin + [float(m.alpha)], "metallicFactor": float(m.metallic),
                               "roughnessFactor": float(m.roughness)}
        if textured_kind:
            pbr["baseColorTexture"] = {"index": tex_for(name, textured_kind)}
            pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        g: dict[str, Any] = {"name": name, "pbrMetallicRoughness": pbr}
        if m.alpha < 1.0:
            g["alphaMode"] = "BLEND"
        if m.double_sided:
            g["doubleSided"] = True
        mats.append(g)
        mat_index[key] = len(mats) - 1
        return mat_index[key]

    meshes, gnodes = [], []
    for node in nodes:
        prims = []
        for p in node.prims:
            if not len(p.indices):
                continue
            pos = p.positions.astype(np.float32)
            attrs = {"POSITION": buf.accessor(pos, "VEC3", 5126, 34962, minmax=True),
                     "NORMAL": buf.accessor(p.normals.astype(np.float32), "VEC3", 5126, 34962)}
            kind = None
            if node.pattern and node.pattern.get("kind") and material(p.material).pattern == node.pattern["kind"]:
                kind = node.pattern["kind"]
                u, v = frame_uv(pos[:, 0], pos[:, 2], node.pattern)
                pu, pv = PERIOD[kind]
                uv = np.stack([u / pu, v / pv], 1).astype(np.float32)
                attrs["TEXCOORD_0"] = buf.accessor(uv, "VEC2", 5126, 34962)
            prims.append({"attributes": attrs,
                          "indices": buf.accessor(p.indices.reshape(-1).astype(np.uint32), "SCALAR", 5125, 34963),
                          "material": mat_for(p.material, kind), "mode": 4})
        if not prims:
            continue
        meshes.append({"name": node.name, "primitives": prims})
        gn: dict[str, Any] = {"name": node.name, "mesh": len(meshes) - 1}
        ex = dict(node.extras or {})
        ex["group"] = node.group
        gn["extras"] = ex
        gnodes.append(gn)
    root = {"name": "floor_plan", "children": list(range(1, len(gnodes) + 1)), "extras": extras or {}}
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "homish cv3d (deterministic floor-plan extrusion)"},
        "scene": 0, "scenes": [{"name": "floor_plan", "nodes": [0]}],
        "nodes": [root] + gnodes, "meshes": meshes, "materials": mats,
        "accessors": buf.accessors, "bufferViews": buf.views,
        "buffers": [{"byteLength": 0}],
    }
    if textures:
        gltf["images"], gltf["textures"] = images, textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    while len(buf.data) % 4:
        buf.data.append(0)
    gltf["buffers"][0]["byteLength"] = len(buf.data)
    js = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False, default=_plain).encode("utf-8")
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(buf.data)
    return (struct.pack("<III", GLB_MAGIC, 2, total) + struct.pack("<II", len(js), CHUNK_JSON) + js
            + struct.pack("<II", len(buf.data), CHUNK_BIN) + bytes(buf.data))


def _plain(o):
    if hasattr(o, "item") and getattr(o, "ndim", 0) == 0:
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(type(o).__name__)


def read_glb(data: bytes) -> tuple[dict, bytes]:
    """(json, bin) of a GLB - for tests and checks."""
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or total != len(data):
        raise ValueError("not a glTF 2.0 binary")
    jl, jt = struct.unpack_from("<II", data, 12)
    if jt != CHUNK_JSON:
        raise ValueError("first chunk is not JSON")
    js = json.loads(data[20:20 + jl])
    off = 20 + jl
    bl, bt = struct.unpack_from("<II", data, off)
    if bt != CHUNK_BIN:
        raise ValueError("second chunk is not BIN")
    return js, data[off + 8:off + 8 + bl]


def validate_glb(data: bytes) -> dict[str, Any]:
    """Structural checks a viewer relies on: chunk sizes, every view inside the buffer, accessor sizes,
    index ranges, unit normals, finite positions. Returns counts; raises ValueError on a defect."""
    js, binary = read_glb(data)
    if js["buffers"][0]["byteLength"] != len(binary):
        raise ValueError("buffer length mismatch")
    sizes = {5126: 4, 5125: 4, 5123: 2, 5121: 1}
    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    arrays = []
    for v in js["bufferViews"]:
        if v["byteOffset"] + v["byteLength"] > len(binary) or v["byteOffset"] % 4:
            raise ValueError("buffer view out of range / misaligned")
    for a in js["accessors"]:
        v = js["bufferViews"][a["bufferView"]]
        n = a["count"] * comps[a["type"]] * sizes[a["componentType"]]
        if n != v["byteLength"]:
            raise ValueError("accessor / view size mismatch")
        dt = np.float32 if a["componentType"] == 5126 else np.uint32
        arrays.append(np.frombuffer(binary, dt, a["count"] * comps[a["type"]], v["byteOffset"]).reshape(
            a["count"], comps[a["type"]]))
    tris = 0
    for m in js["meshes"]:
        for p in m["primitives"]:
            pos = arrays[p["attributes"]["POSITION"]]
            nrm = arrays[p["attributes"]["NORMAL"]]
            idx = arrays[p["indices"]]
            if not np.isfinite(pos).all():
                raise ValueError("non-finite position")
            if idx.max() >= len(pos):
                raise ValueError("index out of range")
            if np.abs(np.linalg.norm(nrm, axis=1) - 1).max() > 1e-3:
                raise ValueError("normals are not unit length")
            tris += len(idx) // 3
    return {"nodes": len(js["nodes"]), "meshes": len(js["meshes"]), "materials": len(js["materials"]),
            "textures": len(js.get("textures", [])), "triangles": tris, "bytes": len(data)}
