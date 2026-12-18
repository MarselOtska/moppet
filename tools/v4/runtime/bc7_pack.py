"""Vectorized Khronos BC7 Mode-6 texture compressor and `<glb>.bc7pack` sidecar builder.

Produces WebGPU-native `bc7-rgba-unorm` / `bc7-rgba-unorm-srgb` (`THREE.RGBA_BPTC_Format`,
16 bytes per 4x4 block = 1 byte/pixel, 4x VRAM reduction vs RGBA8) with full gamma-correct
(sRGB) or unit-normalized (tangent-space normal) mipchains down to 1x1, while keeping the
original lossless PNG payloads inside the `.glb` for Blender Cycles and Python evaluators.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BC7PACK_MAGIC = b"CBBC7PK1"
BC7_WEIGHTS4 = np.array(
    [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64],
    dtype=np.int32,
)
BC7_WEIGHTS4_F = BC7_WEIGHTS4.astype(np.float32) / 64.0


def _pad_to_4x4(rgba: np.ndarray) -> np.ndarray:
    h, w, _ = rgba.shape
    bh = (h + 3) // 4
    bw = (w + 3) // 4
    ph, pw = bh * 4, bw * 4
    if ph == h and pw == w:
        return rgba
    pad = np.empty((ph, pw, 4), dtype=np.uint8)
    pad[:h, :w] = rgba
    if ph > h:
        pad[h:, :w] = rgba[h - 1 : h, :w]
    if pw > w:
        pad[:, w:] = pad[:, w - 1 : w]
    return pad


def _quantize_endpoint_pbit(ef: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize float32 [N, 4] endpoint into 7-bit RGB+A + optimal shared P-bit (0 or 1)."""
    q0 = np.clip(np.round(ef * 0.5), 0, 127).astype(np.int32)
    v0 = q0 << 1
    err0 = ((ef - v0) ** 2).sum(axis=1)
    q1 = np.clip(np.round((ef - 1.0) * 0.5), 0, 127).astype(np.int32)
    v1 = (q1 << 1) | 1
    err1 = ((ef - v1) ** 2).sum(axis=1)
    # Tie-breaker: keep pure opaque (255) and pure transparent (0) alpha exact when L2 ties
    err0 = err0 + np.where(ef[:, 3] >= 254.5, 0.25, 0.0)
    err1 = err1 + np.where(ef[:, 3] <= 0.5, 0.25, 0.0)
    use1 = err1 < err0
    q = np.where(use1[:, None], q1, q0)
    p = use1.astype(np.int32)
    v = (q << 1) | p[:, None]
    return q, p, v


def encode_bc7_mode6(rgba_u8: np.ndarray) -> bytes:
    """Encode an HxWx4 uint8 RGBA image into raw Khronos BC7 Mode-6 blocks (16 bytes / 4x4 block)."""
    arr = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected HxWx4 uint8 RGBA array, got shape {arr.shape}")
    padded = _pad_to_4x4(arr)
    ph, pw, _ = padded.shape
    bh, bw = ph // 4, pw // 4
    blocks = padded.reshape(bh, 4, bw, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4).astype(np.float32)
    n = blocks.shape[0]

    # 1. Principal axis in 4D RGBA via bbox diagonal initialization + 2 covariance power iterations
    mean = blocks.mean(axis=1, keepdims=True)
    centered = blocks - mean
    axis = blocks.max(axis=1) - blocks.min(axis=1)
    norm = np.linalg.norm(axis, axis=1, keepdims=True)
    fallback_axis = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    axis = np.where(norm > 1e-3, axis / np.maximum(norm, 1e-6), fallback_axis)
    for _ in range(2):
        proj = np.einsum("nid,nd->ni", centered, axis)
        axis = np.einsum("ni,nid->nd", proj, centered)
        norm = np.linalg.norm(axis, axis=1, keepdims=True)
        axis = np.where(norm > 1e-3, axis / np.maximum(norm, 1e-6), fallback_axis)

    t = np.einsum("nid,nd->ni", centered, axis)
    e0_f = np.clip(mean[:, 0, :] + t.min(axis=1, keepdims=True) * axis, 0.0, 255.0)
    e1_f = np.clip(mean[:, 0, :] + t.max(axis=1, keepdims=True) * axis, 0.0, 255.0)

    # 2. Initial 4-bit index assignment + 1 closed-form least-squares endpoint refinement step
    dv0 = e1_f - e0_f
    denom0 = (dv0 * dv0).sum(axis=1, keepdims=True)
    num0 = np.einsum("nid,nd->ni", blocks - e0_f[:, None, :], dv0)
    idx_init = np.clip(
        np.where(denom0 > 1e-3, np.round((num0 / np.maximum(denom0, 1e-6)) * 15.0), 0.0),
        0,
        15,
    ).astype(np.int32)
    w = BC7_WEIGHTS4_F[idx_init]
    omw = 1.0 - w
    a00 = (omw * omw).sum(axis=1)
    a01 = (omw * w).sum(axis=1)
    a11 = (w * w).sum(axis=1)
    det = a00 * a11 - a01 * a01
    good = det > 1e-3
    if np.any(good):
        b0 = np.einsum("ni,nid->nd", omw[good], blocks[good])
        b1 = np.einsum("ni,nid->nd", w[good], blocks[good])
        inv_det = 1.0 / det[good, None]
        e0_ref = np.clip((a11[good, None] * b0 - a01[good, None] * b1) * inv_det, 0.0, 255.0)
        e1_ref = np.clip((a00[good, None] * b1 - a01[good, None] * b0) * inv_det, 0.0, 255.0)
        e0_f[good] = e0_ref
        e1_f[good] = e1_ref

    # 3. Quantize endpoints to 7-bit + optimal P-bit, then re-project indices onto exact quantized endpoints
    q0, p0, v0 = _quantize_endpoint_pbit(e0_f)
    q1, p1, v1 = _quantize_endpoint_pbit(e1_f)

    dv = (v1 - v0).astype(np.float32)
    denom = (dv * dv).sum(axis=1, keepdims=True)
    num = np.einsum("nid,nd->ni", blocks - v0[:, None, :].astype(np.float32), dv)
    idx = np.clip(
        np.where(denom > 1e-3, np.round((num / np.maximum(denom, 1e-6)) * 15.0), 0.0),
        0,
        15,
    ).astype(np.uint64)

    # 4. Enforce BC7 Mode-6 anchor index MSB == 0 on texel 0:
    # swapping (e0, p0) <-> (e1, p1) and mapping idx -> 15 - idx sends [8..15] -> [7..0] (< 8).
    swap = idx[:, 0] >= np.uint64(8)
    if np.any(swap):
        q0_next = np.where(swap[:, None], q1, q0)
        q1 = np.where(swap[:, None], q0, q1)
        q0 = q0_next
        p0_next = np.where(swap, p1, p0)
        p1 = np.where(swap, p0, p1)
        p0 = p0_next
        idx = np.where(swap[:, None], np.uint64(15) - idx, idx)

    # 5. Pack 128-bit BC7 Mode-6 blocks into little-endian uint64 pairs
    # [0..6]=0x40, [7..62]=R0,R1,G0,G1,B0,B1,A0,A1 (7b each), [63]=P0, [64]=P1, [65..67]=idx0 (3b), [68..127]=idx1..15 (4b each)
    q0u = q0.astype(np.uint64)
    q1u = q1.astype(np.uint64)
    low = (
        np.uint64(0x40)
        | (q0u[:, 0] << np.uint64(7))
        | (q1u[:, 0] << np.uint64(14))
        | (q0u[:, 1] << np.uint64(21))
        | (q1u[:, 1] << np.uint64(28))
        | (q0u[:, 2] << np.uint64(35))
        | (q1u[:, 2] << np.uint64(42))
        | (q0u[:, 3] << np.uint64(49))
        | (q1u[:, 3] << np.uint64(56))
        | (p0.astype(np.uint64) << np.uint64(63))
    )
    high = p1.astype(np.uint64) | ((idx[:, 0] & np.uint64(7)) << np.uint64(1))
    for k in range(1, 16):
        high |= (idx[:, k] & np.uint64(15)) << np.uint64(4 * k)

    out = np.empty((n, 2), dtype="<u8")
    out[:, 0] = low
    out[:, 1] = high
    return out.tobytes()


def decode_bc7_mode6(buf: bytes, width: int, height: int) -> np.ndarray:
    """Reference Khronos BC7 Mode-6 decoder returning HxWx4 uint8 RGBA."""
    bh = (height + 3) // 4
    bw = (width + 3) // 4
    expected = bh * bw * 16
    if len(buf) != expected:
        raise ValueError(f"Expected {expected} bytes for {width}x{height} BC7, got {len(buf)}")
    words = np.frombuffer(buf, dtype="<u8").reshape(-1, 2)
    low = words[:, 0]
    high = words[:, 1]
    if not np.all((low & np.uint64(0x7F)) == np.uint64(0x40)):
        raise ValueError("Input buffer contains non-Mode-6 BC7 blocks")
    r0 = (low >> np.uint64(7)) & np.uint64(0x7F)
    r1 = (low >> np.uint64(14)) & np.uint64(0x7F)
    g0 = (low >> np.uint64(21)) & np.uint64(0x7F)
    g1 = (low >> np.uint64(28)) & np.uint64(0x7F)
    b0 = (low >> np.uint64(35)) & np.uint64(0x7F)
    b1 = (low >> np.uint64(42)) & np.uint64(0x7F)
    a0 = (low >> np.uint64(49)) & np.uint64(0x7F)
    a1 = (low >> np.uint64(56)) & np.uint64(0x7F)
    p0 = (low >> np.uint64(63)) & np.uint64(1)
    p1 = high & np.uint64(1)
    e0 = ((np.stack([r0, g0, b0, a0], axis=1) << np.uint64(1)) | p0[:, None]).astype(np.int32)
    e1 = ((np.stack([r1, g1, b1, a1], axis=1) << np.uint64(1)) | p1[:, None]).astype(np.int32)
    idx = np.empty((words.shape[0], 16), dtype=np.int32)
    idx[:, 0] = ((high >> np.uint64(1)) & np.uint64(7)).astype(np.int32)
    for k in range(1, 16):
        idx[:, k] = ((high >> np.uint64(4 * k)) & np.uint64(15)).astype(np.int32)
    wt = BC7_WEIGHTS4[idx][:, :, None]
    pix = (((64 - wt) * e0[:, None, :] + wt * e1[:, None, :] + 32) >> 6).astype(np.uint8)
    img = pix.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return np.ascontiguousarray(img[:height, :width])


def _srgb_to_linear(u8: np.ndarray) -> np.ndarray:
    c = u8.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)


def _downsample_2x(rgba_u8: np.ndarray, *, is_srgb: bool, is_normal: bool) -> np.ndarray:
    h, w, _ = rgba_u8.shape
    nh = max(1, h // 2)
    nw = max(1, w // 2)
    if is_normal:
        n = rgba_u8[..., :3].astype(np.float32) * (2.0 / 255.0) - 1.0
        a = rgba_u8[..., 3:4].astype(np.float32)
        if h >= 2 and w >= 2:
            n_crop = n[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, 3).mean(axis=(1, 3))
            a_crop = a[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, 1).mean(axis=(1, 3))
        else:
            n_crop = n.mean(axis=(0, 1), keepdims=True).repeat(nh, axis=0).repeat(nw, axis=1)
            a_crop = a.mean(axis=(0, 1), keepdims=True).repeat(nh, axis=0).repeat(nw, axis=1)
        length = np.linalg.norm(n_crop, axis=-1, keepdims=True)
        n_unit = np.where(length > 1e-6, n_crop / np.maximum(length, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        out = np.empty((nh, nw, 4), dtype=np.uint8)
        out[..., :3] = np.clip(np.round((n_unit * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        out[..., 3:4] = np.clip(np.round(a_crop), 0, 255).astype(np.uint8)
        return out

    if is_srgb:
        rgb = _srgb_to_linear(rgba_u8[..., :3])
        a = rgba_u8[..., 3:4].astype(np.float32) / 255.0
        if h >= 2 and w >= 2:
            rgb_d = rgb[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, 3).mean(axis=(1, 3))
            a_d = a[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, 1).mean(axis=(1, 3))
        else:
            rgb_d = rgb.mean(axis=(0, 1), keepdims=True).repeat(nh, axis=0).repeat(nw, axis=1)
            a_d = a.mean(axis=(0, 1), keepdims=True).repeat(nh, axis=0).repeat(nw, axis=1)
        out = np.empty((nh, nw, 4), dtype=np.uint8)
        out[..., :3] = _linear_to_srgb_u8(rgb_d)
        out[..., 3:4] = np.clip(np.round(a_d * 255.0), 0, 255).astype(np.uint8)
        return out

    # Linear non-normal data (roughness, pbr_packed, wrinkle_mask)
    im = Image.fromarray(rgba_u8, mode="RGBA").resize((nw, nh), Image.Resampling.BOX)
    return np.asarray(im, dtype=np.uint8)


def generate_bc7_mipchain(rgba_u8: np.ndarray, *, is_srgb: bool = False, is_normal: bool = False) -> list[tuple[int, int, bytes]]:
    """Generate full BC7 Mode-6 mipchain from level 0 down to 1x1."""
    cur = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
    mips: list[tuple[int, int, bytes]] = []
    while True:
        h, w, _ = cur.shape
        mips.append((w, h, encode_bc7_mode6(cur)))
        if w == 1 and h == 1:
            break
        cur = _downsample_2x(cur, is_srgb=is_srgb, is_normal=is_normal)
    return mips


def _classify_glb_images(gltf: dict[str, Any]) -> tuple[set[int], set[int]]:
    """Return (srgb_image_indices, normal_image_indices) inferred from glTF materials & names."""
    textures = gltf.get("textures", [])
    srgb_imgs: set[int] = set()
    normal_imgs: set[int] = set()

    def _tex_to_img(tex_info: Any) -> int | None:
        if isinstance(tex_info, dict) and isinstance(tex_info.get("index"), int):
            ti = tex_info["index"]
            if 0 <= ti < len(textures):
                src = textures[ti].get("source")
                return int(src) if isinstance(src, int) else None
        return None

    for mat in gltf.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness") or {}
        bi = _tex_to_img(pbr.get("baseColorTexture"))
        if bi is not None:
            srgb_imgs.add(bi)
        ei = _tex_to_img(mat.get("emissiveTexture"))
        if ei is not None:
            srgb_imgs.add(ei)
        ni = _tex_to_img(mat.get("normalTexture"))
        if ni is not None:
            normal_imgs.add(ni)
        aux = (mat.get("extras") or {}).get("moppet", {}).get("aux_texture_indices") or {}
        for k in ("micro_normal", "wrinkle_normal"):
            ti = aux.get(k)
            if isinstance(ti, int) and 0 <= ti < len(textures) and isinstance(textures[ti].get("source"), int):
                normal_imgs.add(int(textures[ti]["source"]))

    for idx, img in enumerate(gltf.get("images", [])):
        nl = str(img.get("name", "")).lower()
        if any(tok in nl for tok in ("normal", "height")):
            normal_imgs.add(idx)
            srgb_imgs.discard(idx)
        elif any(tok in nl for tok in ("albedo", "brow", "lash", "stubble", "hair")) and "rough" not in nl and "mask" not in nl:
            srgb_imgs.add(idx)

    # Normal maps are strictly linear
    srgb_imgs -= normal_imgs
    return srgb_imgs, normal_imgs


def build_glb_bc7_pack(glb_path: str | Path, out_pack_path: str | Path | None = None) -> dict[str, Any]:
    """Encode all embedded GLB images to BC7 Mode-6 mipchains and write `<glb>.bc7pack`."""
    glb_p = Path(glb_path)
    out_p = Path(out_pack_path) if out_pack_path is not None else Path(f"{glb_p}.bc7pack")
    raw = glb_p.read_bytes()
    magic, _ver, _total = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Not a valid GLB file: {glb_p}")
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    if jtype != 0x4E4F534A:
        raise ValueError(f"Missing JSON chunk in GLB: {glb_p}")
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    b_off = 20 + jlen
    blen, _btype = struct.unpack_from("<II", raw, b_off)
    blob = raw[b_off + 8 : b_off + 8 + blen]

    srgb_imgs, normal_imgs = _classify_glb_images(gltf)
    bvs = gltf.get("bufferViews", [])
    images = gltf.get("images", [])

    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    cur_off = 0
    total_rgba_mips_bytes = 0

    for idx, img in enumerate(images):
        bv_idx = img.get("bufferView")
        if bv_idx is None:
            continue
        bv = bvs[bv_idx]
        img_bytes = blob[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
        im = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
        rgba = np.asarray(im, dtype=np.uint8)
        h, w, _ = rgba.shape
        is_srgb = idx in srgb_imgs
        is_normal = idx in normal_imgs
        mips = generate_bc7_mipchain(rgba, is_srgb=is_srgb, is_normal=is_normal)

        mip_meta: list[dict[str, int]] = []
        for mw, mh, mbuf in mips:
            # 16-byte alignment for every mip slice
            pad = (-cur_off) & 15
            if pad:
                chunks.append(b"\x00" * pad)
                cur_off += pad
            mip_meta.append({"width": mw, "height": mh, "byte_offset": cur_off, "byte_length": len(mbuf)})
            chunks.append(mbuf)
            cur_off += len(mbuf)
            total_rgba_mips_bytes += mw * mh * 4

        entries.append(
            {
                "image_index": idx,
                "name": img.get("name", f"image_{idx}"),
                "width": w,
                "height": h,
                "is_srgb": is_srgb,
                "is_normal": is_normal,
                "format": "bc7-rgba-unorm-srgb" if is_srgb else "bc7-rgba-unorm",
                "source_sha256": hashlib.sha256(img_bytes).hexdigest(),
                "mips": mip_meta,
            }
        )

    manifest = {
        "schema": "moppet.v4.bc7pack/1",
        "source_glb": glb_p.name,
        "source_glb_sha256": hashlib.sha256(raw).hexdigest(),
        "image_count": len(entries),
        "total_bc7_bytes": cur_off,
        "total_rgba8_mips_bytes": total_rgba_mips_bytes,
        "images": entries,
    }
    json_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    # Pad JSON chunk so binary payload starts on a 16-byte boundary
    header_plus_json = 12 + len(json_bytes)
    json_pad = (-header_plus_json) & 15
    json_padded = json_bytes + (b" " * json_pad)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(BC7PACK_MAGIC)
        f.write(struct.pack("<I", len(json_padded)))
        f.write(json_padded)
        for ch in chunks:
            f.write(ch)

    return {
        "pack_path": str(out_p),
        "image_count": len(entries),
        "bc7_mib": round(cur_off / (1024.0 * 1024.0), 3),
        "rgba8_mips_mib": round(total_rgba_mips_bytes / (1024.0 * 1024.0), 3),
        "saved_mib": round((total_rgba_mips_bytes - cur_off) / (1024.0 * 1024.0), 3),
    }


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        print(json.dumps(build_glb_bc7_pack(arg), indent=2))
