"""Unit tests for Khronos BC7 Mode-6 encoder/decoder and `.bc7pack` sidecar builder."""

from __future__ import annotations

import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "v4" / "runtime"))
import bc7_pack


def test_bc7_mode6_roundtrip_psnr_and_anchor_invariant() -> None:
    rng = np.random.default_rng(123)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, 128, dtype=np.float32), np.linspace(0.0, 1.0, 128, dtype=np.float32), indexing="ij")
    img = np.zeros((128, 128, 4), dtype=np.uint8)
    img[..., 0] = np.clip(180 + 40 * yy + rng.normal(0, 3.0, (128, 128)), 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(138 + 30 * xx + rng.normal(0, 2.5, (128, 128)), 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(118 + 25 * yy + rng.normal(0, 2.5, (128, 128)), 0, 255).astype(np.uint8)
    img[..., 3] = 255

    encoded = bc7_pack.encode_bc7_mode6(img)
    assert len(encoded) == (128 // 4) * (128 // 4) * 16
    decoded = bc7_pack.decode_bc7_mode6(encoded, 128, 128)
    assert decoded.shape == img.shape

    mse = float(np.mean((img.astype(np.float32) - decoded.astype(np.float32)) ** 2))
    psnr = 10.0 * np.log10((255.0**2) / max(mse, 1e-9))
    assert psnr >= 42.0, f"Expected BC7 Mode-6 PSNR >= 42 dB, got {psnr:.2f} dB"

    # Also test a worst-case descending block where texel 0 is brightest (triggers anchor swap!)
    ramp = np.zeros((8, 8, 4), dtype=np.uint8)
    ramp[..., 0] = np.linspace(250, 10, 64, dtype=np.uint8).reshape(8, 8)
    ramp[..., 1] = np.linspace(220, 40, 64, dtype=np.uint8).reshape(8, 8)
    ramp[..., 2] = np.linspace(200, 60, 64, dtype=np.uint8).reshape(8, 8)
    ramp[..., 3] = 255
    dec_ramp = bc7_pack.decode_bc7_mode6(bc7_pack.encode_bc7_mode6(ramp), 8, 8)
    assert float(np.mean(np.abs(ramp.astype(np.float32) - dec_ramp.astype(np.float32)))) < 2.5


def test_bc7_mode6_zero_alpha_border_and_mip_tail() -> None:
    img = np.zeros((32, 16, 4), dtype=np.uint8)
    img[8:24, 4:12, :3] = [140, 95, 70]
    img[8:24, 4:12, 3] = 255
    dec = bc7_pack.decode_bc7_mode6(bc7_pack.encode_bc7_mode6(img), 16, 32)
    assert int(dec[:4, :, 3].max()) == 0, "Zero-alpha border blocks must remain strictly transparent"
    assert int(dec[12:20, 6:10, 3].min()) == 255

    mips = bc7_pack.generate_bc7_mipchain(img, is_srgb=True, is_normal=False)
    assert mips[0][:2] == (16, 32)
    assert mips[-1][:2] == (1, 1)
    assert len(mips[-1][2]) == 16  # 1x1 mip occupies exactly one 16-byte 4x4 BC7 block


def test_build_glb_bc7_pack_writes_valid_container(tmp_path: Path) -> None:
    # Build minimal valid GLB containing 2 PNGs (albedo sRGB + normal linear)
    alb = Image.fromarray(np.full((32, 32, 4), [190, 145, 125, 255], dtype=np.uint8), mode="RGBA")
    nrm = Image.fromarray(np.full((32, 32, 3), [128, 128, 255], dtype=np.uint8), mode="RGB")
    buf_a, buf_n = io.BytesIO(), io.BytesIO()
    alb.save(buf_a, format="PNG")
    nrm.save(buf_n, format="PNG")
    ba, bn = buf_a.getvalue(), buf_n.getvalue()
    pad_a = (-len(ba)) & 3
    blob = ba + (b"\x00" * pad_a) + bn
    blob += b"\x00" * ((-len(blob)) & 3)
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(ba)},
            {"buffer": 0, "byteOffset": len(ba) + pad_a, "byteLength": len(bn)},
        ],
        "images": [
            {"name": "skin_albedo", "mimeType": "image/png", "bufferView": 0},
            {"name": "skin_normal", "mimeType": "image/png", "bufferView": 1},
        ],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [
            {
                "name": "skin",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                "normalTexture": {"index": 1},
            }
        ],
    }
    jb = json.dumps(gltf).encode("utf-8")
    jb += b" " * ((-len(jb)) & 3)
    glb_path = tmp_path / "mini.glb"
    total = 12 + 8 + len(jb) + 8 + len(blob)
    glb_path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(blob), 0x004E4942)
        + blob
    )

    res = bc7_pack.build_glb_bc7_pack(glb_path)
    pack_p = Path(res["pack_path"])
    assert pack_p.exists()
    raw = pack_p.read_bytes()
    assert raw[:8] == bc7_pack.BC7PACK_MAGIC
    jlen = struct.unpack_from("<I", raw, 8)[0]
    manifest = json.loads(raw[12 : 12 + jlen].decode("utf-8"))
    assert manifest["image_count"] == 2
    assert manifest["images"][0]["format"] == "bc7-rgba-unorm-srgb"
    assert manifest["images"][1]["format"] == "bc7-rgba-unorm"
    assert len(manifest["images"][0]["mips"]) == 6  # 32, 16, 8, 4, 2, 1
    assert res["bc7_mib"] < res["rgba8_mips_mib"]
