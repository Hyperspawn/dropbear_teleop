"""Build the page's robot models from the CAD and the carapace shells: tools/quest_web/dropbear.glb and carapace.glb.

``dropbear.glb``: one node per simulated body (the names the page poses), each split into one primitive per kind of part
(printed structure, aluminium, actuator, steel, hand housing, hand fingers, hand accent), so the page can finish each kind
on its own. The wrist-roll bodies carry the fitted hands instead of the servo bank. ``carapace.glb``: the shells and their
light strips, each a node whose ``extras.body`` names the body it rides on, in that body's frame.

Sources: the CAD meshes with part names and the fitted hands (``data/robot`` of a dropbear_carapace checkout,
github.com/Hyperspawn/dropbear_carapace), and the shells of the live carapace build (its ``out/assembly``, Mk.13 APEX
when this was written). Everything is thinned to a budget a Quest 3 draws at frame rate.

    DROPBEAR_CARAPACE=<path to dropbear_carapace> python tools/build_look.py     (default: a sibling ../dropbear_carapace)
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
PANELS = Path(os.environ.get("DROPBEAR_CARAPACE", ROOT.parent / "dropbear_carapace"))
OUT = ROOT / "tools" / "quest_web"
ROBOT_KEEP = 0.15      # of the faces left after welding on a 1.5 mm grid: about 340k triangles for the whole robot
HAND_TRIS = 24_000     # per hand
SHELL_TRIS = 150_000
CREASE_DEG = 35.0

KINDS = ("print", "alu", "motor", "steel", "hand_dark", "hand_light", "hand_accent")
SHELL_KINDS = ("shell_A", "shell_B", "light")
LEGACY = re.compile(r"^(flank|calf_skin|calf_cover|handle)")  # cosmetic skins the shells replace


def kind(part: str) -> int:
    """The shell project's part classes (``dropbear_panels/tools/bl_build_base.py: classify``)."""
    p = part.lower()
    if p.startswith("aero_"):
        return {"navy": 4, "dark": 4, "light": 5, "mid": 5, "accent": 6, "steel": 3}.get(p.rsplit("_", 1)[-1], 5)
    if any(k in p for k in ("rmd", "rotor", "stator", "nema", "mg99")):
        return 2
    if any(k in p for k in ("2020", "_al_", "aluminum", "aluminium", "100m")):
        return 1
    if any(k in p for k in ("bearing", "rod", "screw", "shaft", "ujoint", "u_joint")):
        return 3
    return 0


def cluster(v: np.ndarray, f: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Weld every vertex inside one ``cell``-sized grid cube (the CAD export repeats every corner per face and leaves
    hairline gaps between faces, which stall quadric thinning), dropping the faces that collapse."""
    key = np.floor(np.asarray(v, np.float64) / cell).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    nv = np.zeros((cnt.size, 3))
    np.add.at(nv, inv, np.asarray(v, np.float64))
    nf = inv[f]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    return nv / cnt[:, None], nf[ok]


def thin(v: np.ndarray, f: np.ndarray, keep: float, cell: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weld (on a grid of ``cell`` metres, or exact duplicates), then quadric-thin to ``keep`` of the faces."""
    if cell:
        v, f = cluster(v, f, cell)
    else:
        m = trimesh.Trimesh(np.asarray(v, np.float64), np.asarray(f, np.int64), process=True)
        v, f = np.asarray(m.vertices), np.asarray(m.faces)
    if keep < 0.95 and len(f) > 400:
        v, f = fast_simplification.simplify(np.asarray(v, np.float32), np.asarray(f, np.int32), target_reduction=float(1.0 - keep), agg=7)
    return np.asarray(v, np.float32), np.asarray(f, np.uint32)


def shaded(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices split along creases sharper than CREASE_DEG, with normals: facets stay crisp, curves stay smooth."""
    m = trimesh.Trimesh(v, f, process=True)
    if len(m.faces) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    s = trimesh.graph.smooth_shade(m, angle=np.radians(CREASE_DEG))
    return (np.asarray(s.vertices, np.float32), np.asarray(s.vertex_normals, np.float32), np.asarray(s.faces, np.uint32))


class Glb:
    """A minimal glTF 2.0 binary writer with KHR_mesh_quantization: positions as 16-bit, normals as 8-bit, 16-bit indices
    where they fit. Each top-level node is a body (named, posed by the page); its mesh sits in a child node whose
    translation and scale undo the quantization, so posing the body never disturbs it."""

    def __init__(self, materials):
        self.bin = bytearray()
        self.doc = {"asset": {"version": "2.0", "generator": "dropbear_teleop/tools/build_look.py"}, "scene": 0,
                    "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
                    "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [{"name": m} for m in materials],
                    "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}]}

    def _view(self, data: bytes, target: int, stride: int | None = None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        view = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data), "target": target}
        if stride:
            view["byteStride"] = stride
        self.doc["bufferViews"].append(view)
        self.bin += data
        return len(self.doc["bufferViews"]) - 1

    def _acc(self, **a) -> int:
        self.doc["accessors"].append(a)
        return len(self.doc["accessors"]) - 1

    def add(self, name: str, prims: list, extras: dict | None = None) -> int:
        prims = [p for p in prims if len(p[2])]
        if not prims:
            return -1
        allv = np.concatenate([p[0] for p in prims]).astype(np.float64)
        center = (allv.min(0) + allv.max(0)) / 2
        half = float(max((allv.max(0) - allv.min(0)).max() / 2, 1e-6))
        out = []
        for v, n, f, mat in prims:
            q = np.zeros((len(v), 4), np.int16)
            q[:, :3] = np.round((v - center) / half * 32767).clip(-32767, 32767)
            pos = self._acc(bufferView=self._view(q.tobytes(), 34962, 8), componentType=5122, normalized=True, count=len(v),
                            type="VEC3", min=q[:, :3].min(0).tolist(), max=q[:, :3].max(0).tolist())
            attrs = {"POSITION": pos}
            if n is not None:
                nn = np.zeros((len(n), 4), np.int8)
                nn[:, :3] = np.round(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9) * 127).clip(-127, 127)
                attrs["NORMAL"] = self._acc(bufferView=self._view(nn.tobytes(), 34962, 4), componentType=5120, normalized=True,
                                            count=len(n), type="VEC3")
            small = len(v) < 65536
            idx = f.ravel().astype(np.uint16 if small else np.uint32)
            ind = self._acc(bufferView=self._view(idx.tobytes(), 34963), componentType=5123 if small else 5125,
                            count=len(idx), type="SCALAR")
            out.append({"attributes": attrs, "indices": ind, "material": mat})
        self.doc["meshes"].append({"name": name, "primitives": out})
        self.doc["nodes"].append({"name": name + ":mesh", "mesh": len(self.doc["meshes"]) - 1,
                                  "translation": center.tolist(), "scale": [half, half, half]})
        body = {"name": name, "children": [len(self.doc["nodes"]) - 1]}
        if extras:
            body["extras"] = extras
        self.doc["nodes"].append(body)
        self.doc["scenes"][0]["nodes"].append(len(self.doc["nodes"]) - 1)
        return len(self.doc["meshes"]) - 1

    def write(self, path: Path) -> None:
        self.doc["buffers"][0]["byteLength"] = len(self.bin)
        js = json.dumps(self.doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        bin_ = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        total = 12 + 8 + len(js) + 8 + len(bin_)
        path.write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                         + struct.pack("<II", len(bin_), 0x004E4942) + bin_)


def robot() -> None:
    data = PANELS / "data" / "robot"
    meshes = {}
    for fn in sorted((data / "mesh").glob("*.npz")):
        d = np.load(fn, allow_pickle=True)
        parts = [str(p) for p in d["parts"]]
        legacy = np.array([bool(LEGACY.search(p)) for p in parts])
        keep = ~legacy[d["part_id"]]
        meshes[fn.stem] = (d["verts"], d["faces"][keep], d["part_id"][keep], parts)
    total = sum(len(m[1]) for m in meshes.values())
    n_hand = {b: int(sum(kind(m[3][i]) >= 4 for i in m[2])) for b, m in meshes.items()}
    glb, tris = Glb(KINDS), 0
    for body, (V, F, PID, parts) in meshes.items():
        kinds = np.array([kind(p) for p in parts])[PID]
        prims = []
        for k in range(len(KINDS)):
            f = F[kinds == k]
            if len(f) == 0:
                continue
            used, inv = np.unique(f, return_inverse=True)
            if k >= 4:  # the hands: clean meshes with small curved detail
                v, f2 = thin(V[used], inv.reshape(-1, 3), HAND_TRIS / max(1, n_hand[body]), cell=0.0004)
            else:
                v, f2 = thin(V[used], inv.reshape(-1, 3), ROBOT_KEEP, cell=0.0015)
            if k >= 4:  # the hands are curved: smooth normals; the rest is machined and printed facets, drawn flat
                v, n, f2 = shaded(v, f2)
            else:
                v, n, f2 = np.asarray(v, np.float32), None, np.asarray(f2, np.uint32)
            prims.append((v, n, f2, k))
            tris += len(f2)
        glb.add(body, prims)
    glb.write(OUT / "dropbear.glb")
    print(f"dropbear.glb: {len(meshes)} bodies, {tris} triangles (from {total}), {(OUT / 'dropbear.glb').stat().st_size / 1e6:.1f} MB")


def carapace() -> None:
    man = json.load(open(PANELS / "out" / "manifest.json", encoding="utf-8"))["parts"]
    bodies = json.load(open(PANELS / "data" / "robot" / "bodies.json", encoding="utf-8"))
    shells = {pid: trimesh.load(PANELS / "out" / "assembly" / f"{pid}.ply", process=False) for pid in man}
    total = sum(len(m.faces) for m in shells.values())
    glb, tris = Glb(SHELL_KINDS), 0
    for pid, part in man.items():
        T = np.array(bodies[part["body"]]["T_world"])

        def local(m, budget_keep):
            v, f = thin(np.asarray(m.vertices), np.asarray(m.faces), budget_keep)
            v = (np.asarray(v, np.float64) - T[:3, 3]) @ T[:3, :3]  # world -> body frame
            return shaded(v, f)

        m = shells[pid]
        v, n, f = local(m, max(SHELL_TRIS / total, min(1.0, 1500 / len(m.faces))))
        tone = 0 if part.get("tone", "A") == "A" else 1
        glb.add(pid, [(v, n, f, tone)], {"body": part["body"], "tone": SHELL_KINDS[tone]})
        tris += len(f)
        lit = PANELS / "out" / "assembly" / f"{pid}_lit.ply"
        if lit.exists():
            ml = trimesh.load(lit, process=False)
            v, n, f = local(ml, min(1.0, 600 / max(1, len(ml.faces))))
            glb.add(pid + "_lit", [(v, n, f, 2)], {"body": part["body"], "tone": "light"})
            tris += len(f)
    glb.write(OUT / "carapace.glb")
    print(f"carapace.glb: {len(man)} shells, {tris} triangles (from {total}), {(OUT / 'carapace.glb').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    which = sys.argv[1:] or ["robot", "carapace"]
    if "robot" in which:
        robot()
    if "carapace" in which:
        carapace()
