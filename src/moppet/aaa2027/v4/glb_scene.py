"""Read a runtime GLB into posable numpy meshes (positions, faces, morph deltas, skin weights).

Positions are returned in the scene frame after linear-blend skinning with the joints at their
node rest transforms (optionally overridden per joint), so measurements see what the runtime
renders, not the source morph deltas alone. Sparse accessors are supported.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from moppet.core.mesh_io import read_glb

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_NORM = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


def _accessor(g: dict[str, Any], bin_: bytes, idx: int) -> np.ndarray:
    a = g["accessors"][idx]
    nc, dt, count = _NC[a["type"]], _CT[a["componentType"]], a["count"]
    if "bufferView" in a:
        bv = g["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        item = np.dtype(dt).itemsize * nc
        stride = bv.get("byteStride", item)
        if stride == item:
            arr = np.frombuffer(bin_, dtype=dt, count=count * nc, offset=off).reshape(count, nc)
        else:
            raw = np.frombuffer(bin_, dtype=np.uint8, count=stride * (count - 1) + item, offset=off)
            arr = np.lib.stride_tricks.as_strided(raw, shape=(count, item), strides=(stride, 1)).copy()
            arr = arr.view(dt).reshape(count, nc)
        arr = arr.astype(np.float64 if dt == np.float32 else arr.dtype, copy=True)
    else:
        arr = np.zeros((count, nc), dtype=np.float64)
    if "sparse" in a:
        sp = a["sparse"]
        ibv, vbv = g["bufferViews"][sp["indices"]["bufferView"]], g["bufferViews"][sp["values"]["bufferView"]]
        ii = np.frombuffer(bin_, dtype=_CT[sp["indices"]["componentType"]], count=sp["count"],
                           offset=ibv.get("byteOffset", 0) + sp["indices"].get("byteOffset", 0)).astype(np.int64)
        vv = np.frombuffer(bin_, dtype=dt, count=sp["count"] * nc,
                           offset=vbv.get("byteOffset", 0) + sp["values"].get("byteOffset", 0)).reshape(-1, nc)
        arr = arr.astype(np.float64)
        arr[ii] = vv
    if a.get("normalized") and a["componentType"] in _NORM:
        arr = arr.astype(np.float64) / _NORM[a["componentType"]]
    if nc == 1:
        arr = arr[:, 0]
    return arr


def gltf_to_zup(v: np.ndarray) -> np.ndarray:
    """glTF (x, y up, z front) -> project (x, -z, y): Z up, front -Y, left +X."""
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], axis=-1)


def zup_to_gltf(v: np.ndarray) -> np.ndarray:
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _local(node: dict[str, Any], rot_override: np.ndarray | None = None) -> np.ndarray:
    if "matrix" in node and rot_override is None:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    q = np.array(node.get("rotation", [0, 0, 0, 1]), dtype=np.float64)
    if rot_override is not None:
        q = rot_override
    m[:3, :3] = _quat_to_mat(q) * s
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


@dataclass
class Prim:
    mesh_name: str
    node_index: int
    material: str | None
    positions: np.ndarray  # (V,3) bind-space
    faces: np.ndarray  # (F,3)
    targets: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (V,3) position deltas
    target_attrs: list[list[str]] = field(default_factory=list)
    joints: np.ndarray | None = None
    weights: np.ndarray | None = None
    skin: int | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    uv0: np.ndarray | None = None  # (V,2) TEXCOORD_0, glTF convention (origin top-left)
    material_index: int | None = None


@dataclass
class Scene:
    path: Path
    gltf: dict[str, Any]
    prims: list[Prim]
    parents: dict[int, int]

    def find(self, substr: str) -> list[Prim]:
        return [p for p in self.prims if substr in p.mesh_name]

    def main_skin(self) -> Prim | None:
        """The face/body skin when no mesh is named "body" (e.g. an MPFB2 `base` mesh): among the
        primitives with morph targets, the one with the largest connected component (card meshes
        such as lashes or facial hair are many small islands)."""
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components

        best, best_n = None, 0
        for p in self.prims:
            if not p.targets or not len(p.faces):
                continue
            e = np.concatenate([p.faces[:, [0, 1]], p.faces[:, [1, 2]], p.faces[:, [2, 0]]])
            # weld coincident vertices first: UV seams split one surface into islands
            _, inv = np.unique(np.round(p.positions, 7), axis=0, return_inverse=True)
            inv = inv.ravel()
            m = int(inv.max()) + 1
            _, lab = connected_components(sp.coo_matrix((np.ones(len(e)), (inv[e[:, 0]], inv[e[:, 1]])), shape=(m, m)),
                                          directed=False)
            big = int(np.bincount(lab).max())
            if big > best_n:
                best, best_n = p, big
        return best

    def skin_prim(self, substr: str = "body") -> Prim:
        """The skin as one primitive: every primitive whose mesh name contains `substr`, concatenated
        (a runtime LOD export may split the body into an animated and a static mesh). With no mesh
        named "body", the main skin (main_skin).
        Targets missing on a part are zero there. All parts must share one skin."""
        parts = self.find(substr)
        if not parts and substr == "body":
            main = self.main_skin()
            parts = [main] if main is not None else []
        if len(parts) == 1:
            return parts[0]
        if not parts:
            raise KeyError(substr)
        if len({p.skin for p in parts}) != 1:
            raise ValueError("body parts use different skins")
        names = list(dict.fromkeys(n for p in parts for n in p.targets))
        off, faces, tg = 0, [], {n: [] for n in names}
        for p in parts:
            faces.append(p.faces + off)
            off += len(p.positions)
            for n in names:
                tg[n].append(p.targets.get(n, np.zeros_like(p.positions)))
        cat = lambda xs: None if any(x is None for x in xs) else np.concatenate(xs)
        return Prim(mesh_name=parts[0].mesh_name, node_index=parts[0].node_index, material=parts[0].material,
                    positions=np.concatenate([p.positions for p in parts]), faces=np.concatenate(faces),
                    targets={n: np.concatenate(v) for n, v in tg.items()}, target_attrs=parts[0].target_attrs,
                    joints=cat([p.joints for p in parts]), weights=cat([p.weights for p in parts]),
                    skin=parts[0].skin, extras=parts[0].extras, uv0=cat([p.uv0 for p in parts]),
                    material_index=parts[0].material_index)

    def node_overrides(self, joint_rot: Mapping[str | int, np.ndarray] | None) -> dict[int, np.ndarray]:
        """Resolve rotation overrides to node indices. An int key is a node index. A str key is a node
        name that must name exactly one node: a name no node has is skipped, as before, and a name that
        two or more nodes share raises ValueError, because picking one of them (formerly the last) can
        silently pose the wrong node, e.g. an unskinned duplicate of a joint. Pass the index instead.
        A node given twice (by name and by index) raises ValueError too."""
        nodes = self.gltf["nodes"]
        by_name: dict[Any, list[int]] = {}
        for i, n in enumerate(nodes):
            by_name.setdefault(n.get("name"), []).append(i)
        over: dict[int, np.ndarray] = {}
        for key, q in (joint_rot or {}).items():
            if isinstance(key, (bool, np.bool_)) or not isinstance(key, (int, np.integer, str)):
                raise TypeError(f"rotation key {key!r}: expected a node index (int) or a node name (str)")
            if isinstance(key, str):
                hits = by_name.get(key, [])
                if not hits:
                    continue
                if len(hits) > 1:
                    raise ValueError(f"node name {key!r} is ambiguous: nodes {hits} share it; key the rotation by node index")
                idx = hits[0]
            else:
                idx = int(key)
                if not 0 <= idx < len(nodes):
                    raise ValueError(f"node index {idx} out of range (scene has {len(nodes)} nodes)")
            if idx in over:
                raise ValueError(f"node {idx} ({nodes[idx].get('name')!r}) is given more than one rotation")
            over[idx] = np.asarray(q, dtype=np.float64)
        return over

    def world_matrices(self, joint_rot: Mapping[str | int, np.ndarray] | None = None) -> list[np.ndarray]:
        """World matrix of every node, with the rotation overrides of node_overrides (keys: node index,
        or a node name that names exactly one node)."""
        nodes = self.gltf["nodes"]
        over = self.node_overrides(joint_rot)
        cache: dict[int, np.ndarray] = {}

        def world(i: int) -> np.ndarray:
            if i not in cache:
                loc = _local(nodes[i], over.get(i))
                cache[i] = world(self.parents[i]) @ loc if i in self.parents else loc
            return cache[i]

        return [world(i) for i in range(len(nodes))]

    def posed(self, prim: Prim, weights: dict[str, float] | None = None,
              joint_rot: Mapping[str | int, np.ndarray] | None = None,
              _world: list[np.ndarray] | None = None, zup: bool = True) -> np.ndarray:
        """Morph then skin (glTF order). Returns positions (V,3) in metres, in the project frame
        (Z up, front -Y) unless zup=False (glTF frame: Y up, front +Z)."""
        v = prim.positions.copy()
        for name, w in (weights or {}).items():
            if w and name in prim.targets:
                v += w * prim.targets[name]
        W = _world or self.world_matrices(joint_rot)
        if prim.skin is None or prim.joints is None:
            M = W[prim.node_index]
            out = v @ M[:3, :3].T + M[:3, 3]
            return gltf_to_zup(out) if zup else out
        skin = self.gltf["skins"][prim.skin]
        ibm = _accessor(self.gltf, self._bin, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        jm = np.stack([W[j] @ ibm[k] for k, j in enumerate(skin["joints"])])  # (J,4,4)
        vh = np.concatenate([v, np.ones((len(v), 1))], axis=1)
        out = np.zeros_like(v)
        wsum = prim.weights.sum(axis=1, keepdims=True)
        wn = prim.weights / np.maximum(wsum, 1e-12)
        for k in range(prim.joints.shape[1]):
            M = jm[prim.joints[:, k].astype(np.int64)]  # (V,4,4)
            out += wn[:, k:k + 1] * np.einsum("vij,vj->vi", M[:, :3, :], vh)
        return gltf_to_zup(out) if zup else out

    _bin: bytes = b""

    def base_color_image(self, prim: Prim) -> np.ndarray | None:
        """The primitive's baseColorTexture as an HxWx3 sRGB float image, or None."""
        if prim.material_index is None:
            return None
        info = self.gltf["materials"][prim.material_index].get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if info is None:
            return None
        img = self.gltf["images"][self.gltf["textures"][info["index"]]["source"]]
        if "bufferView" not in img:
            return None
        bv = self.gltf["bufferViews"][img["bufferView"]]
        o = bv.get("byteOffset", 0)
        from PIL import Image  # local: only texture checks need Pillow

        with Image.open(io.BytesIO(self._bin[o:o + bv["byteLength"]])) as im:
            return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0

    def joint_subtree_mask(self, prim: Prim, root_name: str) -> np.ndarray | None:
        """Per vertex: True where the dominant skin joint is `root_name` or one of its descendants."""
        names = self.dominant_joint_names(prim)
        if names is None:
            return None
        nodes = self.gltf["nodes"]
        root = next((i for i, n in enumerate(nodes) if n.get("name") == root_name), None)
        if root is None:
            return None
        sub, stack = set(), [root]
        while stack:
            i = stack.pop()
            sub.add(nodes[i].get("name", str(i)))
            stack.extend(nodes[i].get("children", []))
        return np.array([n in sub for n in names], bool)

    def dominant_joint_names(self, prim: Prim) -> list[str] | None:
        """Per vertex, the name of the joint with the largest skin weight."""
        if prim.skin is None or prim.joints is None or prim.weights is None:
            return None
        names = [self.gltf["nodes"][j].get("name", str(j)) for j in self.gltf["skins"][prim.skin]["joints"]]
        k = np.argmax(prim.weights, axis=1)
        return [names[int(prim.joints[i, k[i]])] for i in range(len(k))]


def load_scene(path: str | Path) -> Scene:
    g, bin_ = read_glb(path)
    parents: dict[int, int] = {}
    for i, n in enumerate(g.get("nodes", [])):
        for c in n.get("children", []):
            parents[c] = i
    prims: list[Prim] = []
    for ni, node in enumerate(g.get("nodes", [])):
        if "mesh" not in node:
            continue
        mesh = g["meshes"][node["mesh"]]
        names = mesh.get("extras", {}).get("targetNames", [])
        for p in mesh["primitives"]:
            at = p["attributes"]
            pos = _accessor(g, bin_, at["POSITION"])
            faces = (_accessor(g, bin_, p["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in p
                     else np.arange(len(pos)).reshape(-1, 3))
            tg: dict[str, np.ndarray] = {}
            tattrs: list[list[str]] = []
            for ti, t in enumerate(p.get("targets", [])):
                tattrs.append(sorted(t))
                if "POSITION" in t:
                    tg[names[ti] if ti < len(names) else f"target_{ti}"] = _accessor(g, bin_, t["POSITION"])
            mat = g["materials"][p["material"]].get("name") if "material" in p else None
            prims.append(Prim(
                mesh_name=mesh.get("name", f"mesh_{node['mesh']}"), node_index=ni, material=mat,
                positions=pos, faces=faces, targets=tg, target_attrs=tattrs,
                joints=_accessor(g, bin_, at["JOINTS_0"]) if "JOINTS_0" in at else None,
                weights=_accessor(g, bin_, at["WEIGHTS_0"]) if "WEIGHTS_0" in at else None,
                skin=node.get("skin"), extras={**mesh.get("extras", {}), **p.get("extras", {})},
                uv0=_accessor(g, bin_, at["TEXCOORD_0"]) if "TEXCOORD_0" in at else None,
                material_index=p.get("material"),
            ))
    sc = Scene(Path(path), g, prims, parents)
    sc._bin = bin_
    return sc
