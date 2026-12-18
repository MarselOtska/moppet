"""Diphone co-articulated 15-viseme & ARKit-52 audio/transcript lip-sync generator.

Clean-room Subsystem 9b + 15b implementation:
- Canonical 15-viseme inventory (`CANONICAL_VISEMES_15`) mapped cleanly to ARKit-52 jaw,
  mouth, lip, and tongue blendshapes (`VISEME_TO_ARKIT`).
- Smooth anticipatory/carryover diphone co-articulation transition rules
  (`DIPHONE_COARTICULATION_PAIRS`) so speech glides fluidly without robotic viseme snaps.
- Deterministic English grapheme->phoneme->viseme aligner + raw WAV / NumPy energy+ZCR
  envelope analyzer + optional locally-cached `wav2vec2`/`whisper` hook (never forces downloads).
- Periodic natural eyelid blinks (`eyeBlinkLeft`, `eyeBlinkRight`) + JSON & glTF 2.0
  morph-weight animation track export.
"""

from __future__ import annotations

import json
import logging
import math
import re
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CANONICAL_VISEMES_15: tuple[str, ...] = (
    "sil",
    "PP",
    "FF",
    "TH",
    "DD",
    "kk",
    "CH",
    "SS",
    "nn",
    "RR",
    "aa",
    "E",
    "ih",
    "oh",
    "ou",
)

# Exact mapping from each of the 15 canonical visemes to ARKit-52 mouth/jaw/tongue curves.
VISEME_TO_ARKIT: dict[str, dict[str, float]] = {
    "sil": {},
    "PP": {
        "mouthPressLeft": 0.65,
        "mouthPressRight": 0.65,
        "mouthRollUpper": 0.35,
        "mouthRollLower": 0.35,
    },
    "FF": {
        "jawOpen": 0.10,
        "mouthRollLower": 0.65,
        "mouthUpperUpLeft": 0.32,
        "mouthUpperUpRight": 0.32,
        "mouthFunnel": 0.15,
    },
    "TH": {
        "jawOpen": 0.22,
        "tongueOut": 0.42,
        "mouthLowerDownLeft": 0.25,
        "mouthLowerDownRight": 0.25,
        "mouthStretchLeft": 0.18,
        "mouthStretchRight": 0.18,
    },
    "DD": {
        "jawOpen": 0.28,
        "mouthUpperUpLeft": 0.22,
        "mouthUpperUpRight": 0.22,
        "mouthLowerDownLeft": 0.24,
        "mouthLowerDownRight": 0.24,
        "mouthSmileLeft": 0.15,
        "mouthSmileRight": 0.15,
    },
    "kk": {
        "jawOpen": 0.34,
        "mouthLowerDownLeft": 0.28,
        "mouthLowerDownRight": 0.28,
        "mouthStretchLeft": 0.20,
        "mouthStretchRight": 0.20,
    },
    "CH": {
        "jawOpen": 0.24,
        "mouthFunnel": 0.62,
        "mouthPucker": 0.35,
        "mouthShrugUpper": 0.25,
    },
    "SS": {
        "jawOpen": 0.14,
        "mouthStretchLeft": 0.48,
        "mouthStretchRight": 0.48,
        "mouthSmileLeft": 0.26,
        "mouthSmileRight": 0.26,
        "mouthUpperUpLeft": 0.20,
        "mouthUpperUpRight": 0.20,
    },
    "nn": {
        "jawOpen": 0.20,
        "mouthClose": 0.20,
        "mouthShrugLower": 0.20,
        "mouthSmileLeft": 0.12,
        "mouthSmileRight": 0.12,
    },
    "RR": {
        "jawOpen": 0.26,
        "mouthFunnel": 0.48,
        "mouthPucker": 0.40,
        "mouthRollUpper": 0.15,
    },
    "aa": {
        "jawOpen": 0.78,
        "mouthLowerDownLeft": 0.52,
        "mouthLowerDownRight": 0.52,
        "mouthUpperUpLeft": 0.22,
        "mouthUpperUpRight": 0.22,
        "mouthFunnel": 0.18,
    },
    "E": {
        "jawOpen": 0.44,
        "mouthSmileLeft": 0.55,
        "mouthSmileRight": 0.55,
        "mouthStretchLeft": 0.42,
        "mouthStretchRight": 0.42,
    },
    "ih": {
        "jawOpen": 0.28,
        "mouthSmileLeft": 0.62,
        "mouthSmileRight": 0.62,
        "mouthStretchLeft": 0.36,
        "mouthStretchRight": 0.36,
    },
    "oh": {
        "jawOpen": 0.58,
        "mouthFunnel": 0.72,
        "mouthPucker": 0.45,
    },
    "ou": {
        "jawOpen": 0.30,
        "mouthPucker": 0.85,
        "mouthFunnel": 0.58,
    },
}

# Co-articulation diphone transition rules: anticipation & carryover overlap durations (seconds)
# and clip strength scaling so bilabial/rounded/open transitions blend smoothly across frames.
DIPHONE_COARTICULATION_PAIRS: dict[tuple[str, str], dict[str, float]] = {
    ("PP", "aa"): {"anticipation_s": 0.045, "carryover_s": 0.055, "clip_strength": 1.00},
    ("aa", "PP"): {"anticipation_s": 0.050, "carryover_s": 0.040, "clip_strength": 0.95},
    ("PP", "ou"): {"anticipation_s": 0.060, "carryover_s": 0.050, "clip_strength": 0.95},
    ("PP", "oh"): {"anticipation_s": 0.055, "carryover_s": 0.050, "clip_strength": 0.95},
    ("FF", "aa"): {"anticipation_s": 0.045, "carryover_s": 0.050, "clip_strength": 0.92},
    ("FF", "E"): {"anticipation_s": 0.045, "carryover_s": 0.045, "clip_strength": 0.90},
    ("TH", "ih"): {"anticipation_s": 0.050, "carryover_s": 0.050, "clip_strength": 0.92},
    ("DD", "aa"): {"anticipation_s": 0.040, "carryover_s": 0.045, "clip_strength": 0.95},
    ("kk", "oh"): {"anticipation_s": 0.055, "carryover_s": 0.050, "clip_strength": 0.95},
    ("CH", "ou"): {"anticipation_s": 0.060, "carryover_s": 0.055, "clip_strength": 0.98},
    ("SS", "oh"): {"anticipation_s": 0.055, "carryover_s": 0.050, "clip_strength": 0.92},
    ("SS", "ih"): {"anticipation_s": 0.045, "carryover_s": 0.045, "clip_strength": 0.90},
    ("RR", "aa"): {"anticipation_s": 0.055, "carryover_s": 0.055, "clip_strength": 0.95},
    ("aa", "oh"): {"anticipation_s": 0.065, "carryover_s": 0.065, "clip_strength": 0.96},
    ("oh", "ou"): {"anticipation_s": 0.070, "carryover_s": 0.065, "clip_strength": 0.98},
    ("ih", "aa"): {"anticipation_s": 0.060, "carryover_s": 0.060, "clip_strength": 0.95},
    ("E", "ih"): {"anticipation_s": 0.055, "carryover_s": 0.055, "clip_strength": 0.92},
    ("nn", "E"): {"anticipation_s": 0.045, "carryover_s": 0.050, "clip_strength": 0.90},
    ("sil", "aa"): {"anticipation_s": 0.060, "carryover_s": 0.040, "clip_strength": 0.95},
    ("aa", "sil"): {"anticipation_s": 0.040, "carryover_s": 0.070, "clip_strength": 0.90},
}

_DEFAULT_DIPHONE_RULE = {"anticipation_s": 0.045, "carryover_s": 0.045, "clip_strength": 0.92}

_VOWEL_VISEMES = {"aa", "E", "ih", "oh", "ou"}


@dataclass
class VisemeSegment:
    """Timed viseme interval along the speech timeline."""

    viseme: str
    start_s: float
    end_s: float
    strength: float = 1.0


@dataclass
class LipSyncTrack:
    """Co-articulated 15-viseme + ARKit-52 facial animation track."""

    fps: float
    duration_s: float
    n_frames: int
    times_s: np.ndarray  # (T,) float32
    viseme_names: tuple[str, ...]
    viseme_weights: np.ndarray  # (T, 15) float32
    arkit_curves: dict[str, np.ndarray]  # curve_name -> (T,) float32
    segments: list[VisemeSegment] = field(default_factory=list)
    backend: str = "deterministic_g2p"

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "backend": self.backend,
            "fps": float(self.fps),
            "duration_s": float(self.duration_s),
            "n_frames": int(self.n_frames),
            "times_s": [round(float(t), 5) for t in self.times_s.tolist()],
            "viseme_names": list(self.viseme_names),
            "viseme_weights": [[round(float(v), 5) for v in row] for row in self.viseme_weights.tolist()],
            "arkit_curves": {
                k: [round(float(v), 5) for v in arr.tolist()]
                for k, arr in sorted(self.arkit_curves.items())
            },
            "segments": [
                {
                    "viseme": s.viseme,
                    "start_s": round(float(s.start_s), 5),
                    "end_s": round(float(s.end_s), 5),
                    "strength": round(float(s.strength), 4),
                }
                for s in self.segments
            ],
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json_dict(), indent=2), encoding="utf-8")
        return p

    def to_gltf_animation(
        self,
        *,
        name: str = "lipsync",
        target_node_index: int = 0,
        morph_order: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Export a glTF 2.0-compatible animation descriptor with morph-target weight keyframes."""
        order = list(morph_order) if morph_order is not None else sorted(self.arkit_curves.keys())
        n_m = len(order)
        weights_flat = np.zeros((self.n_frames, n_m), dtype=np.float32)
        for m_i, mname in enumerate(order):
            if mname in self.arkit_curves:
                weights_flat[:, m_i] = self.arkit_curves[mname]
        return {
            "name": name,
            "fps": float(self.fps),
            "duration_s": float(self.duration_s),
            "morph_order": order,
            "channels": [
                {
                    "sampler": 0,
                    "target": {"node": int(target_node_index), "path": "weights"},
                }
            ],
            "samplers": [
                {
                    "interpolation": "LINEAR",
                    "input_times_s": [round(float(t), 5) for t in self.times_s.tolist()],
                    "output_weights_flat": [round(float(x), 5) for x in weights_flat.ravel().tolist()],
                }
            ],
        }


def _read_wav_mono_f32(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Read standard PCM WAV file into mono float32 array in `[-1, 1]` using stdlib `wave`."""
    with wave.open(str(audio_path), "rb") as wf:
        n_ch = wf.getnchannels()
        samp_w = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0:
        return np.zeros((0,), dtype=np.float32), int(sr)

    if samp_w == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif samp_w == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif samp_w == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif samp_w == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {samp_w} bytes")

    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return np.clip(data, -1.0, 1.0).astype(np.float32), int(sr)


def _word_to_visemes(word: str) -> list[str]:
    """Deterministic English grapheme->phoneme->viseme converter."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return []
    out: list[str] = []
    i = 0
    n = len(w)
    digraphs = {
        "th": "TH",
        "ch": "CH",
        "sh": "CH",
        "ph": "FF",
        "wh": "ou",
        "ng": "nn",
        "ck": "kk",
        "qu": "kk",
        "oo": "ou",
        "ou": "ou",
        "ow": "oh",
        "oa": "oh",
        "ee": "ih",
        "ea": "ih",
        "ai": "E",
        "ay": "E",
        "oi": "oh",
        "oy": "oh",
        "au": "aa",
        "aw": "aa",
    }
    singles = {
        "p": "PP",
        "b": "PP",
        "m": "PP",
        "f": "FF",
        "v": "FF",
        "t": "DD",
        "d": "DD",
        "k": "kk",
        "g": "kk",
        "c": "kk",
        "q": "kk",
        "x": "SS",
        "s": "SS",
        "z": "SS",
        "j": "CH",
        "n": "nn",
        "l": "nn",
        "r": "RR",
        "w": "ou",
        "y": "ih",
        "h": "aa",
        "a": "aa",
        "e": "E",
        "i": "ih",
        "o": "oh",
        "u": "ou",
    }
    while i < n:
        # Silent trailing 'e' on multi-letter words (e.g. "make", "smile")
        if i == n - 1 and w[i] == "e" and n >= 3 and w[i - 1] not in "aeiou":
            break
        if i + 1 < n and w[i : i + 2] in digraphs:
            vis = digraphs[w[i : i + 2]]
            i += 2
        else:
            vis = singles.get(w[i], "aa")
            i += 1
        if not out or out[-1] != vis:
            out.append(vis)
    return out


def text_to_viseme_segments(
    transcript: str,
    *,
    duration_s: float | None = None,
) -> list[VisemeSegment]:
    """Convert English transcript text into timed `VisemeSegment`s."""
    tokens = re.findall(r"[A-Za-z']+|[.,!?;:\-]+", transcript or "")
    vis_seq: list[tuple[str, float]] = []  # (viseme, relative_weight)
    vis_seq.append(("sil", 0.6))
    for tok in tokens:
        if re.match(r"^[.,!?;:\-]+$", tok):
            vis_seq.append(("sil", 1.8 if tok in ".!?" else 1.1))
        else:
            v_list = _word_to_visemes(tok)
            for v in v_list:
                rel_dur = 1.45 if v in _VOWEL_VISEMES else 0.85
                vis_seq.append((v, rel_dur))
            vis_seq.append(("sil", 0.35))
    if vis_seq[-1][0] != "sil":
        vis_seq.append(("sil", 0.6))

    total_rel = sum(w for _, w in vis_seq)
    if duration_s is None or duration_s <= 0.0:
        # Natural speaking rate (~0.085 s per weighted phoneme unit)
        dur = max(0.5, total_rel * 0.085)
    else:
        dur = float(duration_s)

    segments: list[VisemeSegment] = []
    t_cur = 0.0
    for vis, rw in vis_seq:
        seg_d = dur * (rw / max(total_rel, 1e-6))
        t_next = min(dur, t_cur + seg_d)
        strength = 0.0 if vis == "sil" else (1.0 if vis in _VOWEL_VISEMES else 0.88)
        segments.append(VisemeSegment(viseme=vis, start_s=t_cur, end_s=t_next, strength=strength))
        t_cur = t_next
    return segments


def _audio_envelope_segments(
    samples: np.ndarray,
    sample_rate: int,
    *,
    hop_s: float = 0.06,
) -> list[VisemeSegment]:
    """Derive viseme segments directly from raw audio RMS energy & zero-crossing rate."""
    x = np.asarray(samples, dtype=np.float32).ravel()
    sr = max(int(sample_rate), 1000)
    if len(x) == 0:
        return [VisemeSegment("sil", 0.0, 0.5, 0.0)]

    dur = len(x) / float(sr)
    hop = max(1, round(hop_s * sr))
    n_hops = max(1, math.ceil(len(x) / hop))

    rms_vals = np.zeros(n_hops, dtype=np.float32)
    zcr_vals = np.zeros(n_hops, dtype=np.float32)
    for i in range(n_hops):
        seg = x[i * hop : min(len(x), (i + 1) * hop)]
        if len(seg) == 0:
            continue
        rms_vals[i] = float(np.sqrt(np.mean(seg * seg)))
        if len(seg) > 1:
            zcr_vals[i] = float(np.mean((seg[:-1] * seg[1:]) < 0.0))

    peak_rms = max(float(np.percentile(rms_vals, 95)), 1e-4)
    norm_rms = np.clip(rms_vals / peak_rms, 0.0, 1.5)

    # Map (normalized RMS, ZCR) to natural viseme classes
    raw_segs: list[VisemeSegment] = []
    for i in range(n_hops):
        t0 = i * hop_s
        t1 = min(dur, (i + 1) * hop_s)
        e = float(norm_rms[i])
        z = float(zcr_vals[i])
        if e < 0.08:
            vis, st = "sil", 0.0
        elif e < 0.18:
            vis, st = "PP", 0.55
        elif z > 0.24:
            vis, st = "SS", min(1.0, 0.5 + 0.5 * e)
        elif z > 0.16:
            vis, st = "FF", min(1.0, 0.45 + 0.5 * e)
        elif e > 0.72:
            vis, st = "aa", min(1.0, 0.65 + 0.35 * e)
        elif z > 0.09:
            vis, st = "E", min(1.0, 0.55 + 0.4 * e)
        elif z > 0.045:
            vis, st = "oh", min(1.0, 0.55 + 0.4 * e)
        else:
            vis, st = "ou", min(1.0, 0.50 + 0.4 * e)
        raw_segs.append(VisemeSegment(viseme=vis, start_s=t0, end_s=t1, strength=st))

    # Merge adjacent identical visemes cleanly
    merged: list[VisemeSegment] = []
    for seg in raw_segs:
        if merged and merged[-1].viseme == seg.viseme:
            prev = merged[-1]
            prev.end_s = seg.end_s
            prev.strength = 0.5 * (prev.strength + seg.strength)
        else:
            merged.append(seg)
    return merged


def _modulate_segments_with_audio(
    segments: list[VisemeSegment],
    samples: np.ndarray,
    sample_rate: int,
) -> list[VisemeSegment]:
    """Modulate transcript viseme intensities using measured audio RMS energy."""
    x = np.asarray(samples, dtype=np.float32).ravel()
    if len(x) == 0:
        return segments
    sr = max(int(sample_rate), 1000)
    global_rms = max(float(np.sqrt(np.mean(x * x))), 1e-4)
    out: list[VisemeSegment] = []
    for seg in segments:
        if seg.viseme == "sil":
            out.append(seg)
            continue
        i0 = max(0, int(seg.start_s * sr))
        i1 = min(len(x), max(i0 + 1, int(seg.end_s * sr)))
        seg_rms = float(np.sqrt(np.mean(x[i0:i1] ** 2))) if i1 > i0 else 0.0
        gain = float(np.clip(0.45 + 0.55 * (seg_rms / (1.4 * global_rms)), 0.25, 1.0))
        out.append(VisemeSegment(seg.viseme, seg.start_s, seg.end_s, seg.strength * gain))
    return out


def _raised_cosine_window(
    t: np.ndarray,
    start_s: float,
    end_s: float,
    anticipation_s: float,
    carryover_s: float,
) -> np.ndarray:
    """Smooth C1 raised-cosine activation window with diphone anticipation & carryover ramps."""
    t_a = start_s - max(anticipation_s, 1e-4)
    t_b = start_s + 0.25 * max(end_s - start_s, 1e-4)
    t_c = end_s - 0.25 * max(end_s - start_s, 1e-4)
    t_d = end_s + max(carryover_s, 1e-4)

    w = np.zeros_like(t, dtype=np.float64)
    # Rise ramp
    rise = (t >= t_a) & (t < t_b)
    if np.any(rise):
        u = np.clip((t[rise] - t_a) / max(t_b - t_a, 1e-5), 0.0, 1.0)
        w[rise] = 0.5 * (1.0 - np.cos(np.pi * u))
    # Core plateau
    mid = (t >= t_b) & (t <= t_c)
    w[mid] = 1.0
    # Fall ramp
    fall = (t > t_c) & (t <= t_d)
    if np.any(fall):
        u = np.clip((t[fall] - t_c) / max(t_d - t_c, 1e-5), 0.0, 1.0)
        w[fall] = 0.5 * (1.0 + np.cos(np.pi * u))
    return w


def _synthesize_blink_curve(times_s: np.ndarray, blink_interval_s: float) -> np.ndarray:
    """Generate natural periodic asymmetric blink pulses (~180 ms total: 70 ms close, 110 ms open)."""
    curve = np.zeros_like(times_s, dtype=np.float32)
    if blink_interval_s <= 0.0 or len(times_s) == 0:
        return curve
    dur = float(times_s[-1])
    t_blink = min(0.8, 0.5 * blink_interval_s)
    close_s = 0.070
    open_s = 0.110
    while t_blink < dur:
        dt = times_s - t_blink
        closing = (dt >= -close_s) & (dt <= 0.0)
        opening = (dt > 0.0) & (dt <= open_s)
        if np.any(closing):
            u = (dt[closing] + close_s) / close_s
            curve[closing] = np.maximum(curve[closing], (0.5 * (1.0 - np.cos(np.pi * u))).astype(np.float32))
        if np.any(opening):
            u = dt[opening] / open_s
            curve[opening] = np.maximum(curve[opening], (0.5 * (1.0 + np.cos(np.pi * u))).astype(np.float32))
        t_blink += blink_interval_s
    return np.clip(curve, 0.0, 1.0)


def generate_lipsync_track(
    audio_path: str | Path | None = None,
    transcript: str | None = None,
    *,
    duration_s: float | None = None,
    fps: float = 30.0,
    blink_interval_s: float = 3.5,
    audio_samples: np.ndarray | None = None,
    sample_rate: int = 16000,
    prefer_neural_asr: bool = False,
) -> LipSyncTrack:
    """Generate a smooth diphone-co-articulated 15-viseme + ARKit-52 facial lip-sync track.

    Supports:
      - Transcript-driven deterministic English grapheme->phoneme->viseme alignment
      - Raw WAV (`audio_path`) or NumPy waveform (`audio_samples`) energy+ZCR alignment
      - Joint transcript + audio envelope intensity modulation
      - Optional locally-cached `transformers` wav2vec2/whisper ASR when `prefer_neural_asr=True`
        (strictly `local_files_only=True`, never forces network downloads)
    """
    fps_val = max(float(fps), 1.0)
    samples: np.ndarray | None = None
    sr = int(sample_rate)
    backend = "deterministic_g2p"

    if audio_samples is not None:
        samples = np.asarray(audio_samples, dtype=np.float32).ravel()
    elif audio_path is not None and Path(audio_path).is_file():
        samples, sr = _read_wav_mono_f32(audio_path)

    # Optional local-only wav2vec2/whisper transcript extraction if audio was provided without text
    eff_transcript = transcript
    if prefer_neural_asr and not eff_transcript and samples is not None and len(samples) > 0:
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore

            asr = hf_pipeline(
                "automatic-speech-recognition",
                model="facebook/wav2vec2-base-960h",
                model_kwargs={"local_files_only": True},
            )
            res = asr({"array": samples, "sampling_rate": sr})
            if isinstance(res, dict) and res.get("text"):
                eff_transcript = str(res["text"])
                backend = "wav2vec2_local"
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            logging.getLogger(__name__).debug("Local neural ASR unavailable, falling back: %s", exc)

    audio_dur = (len(samples) / float(sr)) if (samples is not None and len(samples) > 0) else None
    eff_dur = duration_s if (duration_s is not None and duration_s > 0.0) else audio_dur

    if eff_transcript and eff_transcript.strip():
        segments = text_to_viseme_segments(eff_transcript, duration_s=eff_dur)
        if samples is not None and len(samples) > 0:
            segments = _modulate_segments_with_audio(segments, samples, sr)
            if backend == "deterministic_g2p":
                backend = "g2p_plus_audio_envelope"
    elif samples is not None and len(samples) > 0:
        segments = _audio_envelope_segments(samples, sr)
        backend = "audio_energy_zcr"
    else:
        dur_fallback = float(eff_dur) if eff_dur is not None else 1.0
        segments = [VisemeSegment("sil", 0.0, dur_fallback, 0.0)]
        backend = "silence"

    final_dur = max(float(segments[-1].end_s) if segments else 0.5, float(eff_dur or 0.0), 1.0 / fps_val)
    n_frames = max(2, math.ceil(final_dur * fps_val) + 1)
    # W-442: Exact 1/fps frame timestamps (np.linspace drifts whenever final_dur * fps isn't integer!)
    times_s = (np.arange(n_frames, dtype=np.float64) / float(fps_val)).astype(np.float32)
    t64 = times_s.astype(np.float64)

    vis_to_idx = {v: i for i, v in enumerate(CANONICAL_VISEMES_15)}
    vis_weights = np.zeros((n_frames, len(CANONICAL_VISEMES_15)), dtype=np.float64)

    for idx, seg in enumerate(segments):
        vi = vis_to_idx.get(seg.viseme)
        if vi is None:
            continue
        prev_v = segments[idx - 1].viseme if idx > 0 else "sil"
        next_v = segments[idx + 1].viseme if idx + 1 < len(segments) else "sil"
        rule_in = DIPHONE_COARTICULATION_PAIRS.get((prev_v, seg.viseme), _DEFAULT_DIPHONE_RULE)
        rule_out = DIPHONE_COARTICULATION_PAIRS.get((seg.viseme, next_v), _DEFAULT_DIPHONE_RULE)

        antic = float(rule_in["anticipation_s"])
        carry = float(rule_out["carryover_s"])
        clip_s = 0.5 * (float(rule_in["clip_strength"]) + float(rule_out["clip_strength"]))

        win = _raised_cosine_window(t64, seg.start_s, seg.end_s, antic, carry)
        vis_weights[:, vi] = np.maximum(vis_weights[:, vi], win * seg.strength * clip_s)

    # Normalize overlapping active non-silence visemes gently so total speech energy stays bounded
    non_sil_sum = np.sum(vis_weights[:, 1:], axis=1)
    over = non_sil_sum > 1.0
    if np.any(over):
        vis_weights[over, 1:] /= non_sil_sum[over, None]
    vis_weights[:, 0] = np.clip(1.0 - np.sum(vis_weights[:, 1:], axis=1), 0.0, 1.0)

    # Project 15 visemes -> smooth ARKit-52 mouth/jaw/lip/tongue curves
    arkit_keys = sorted({k for mapping in VISEME_TO_ARKIT.values() for k in mapping})
    arkit_curves: dict[str, np.ndarray] = {}
    for k in arkit_keys:
        acc = np.zeros((n_frames,), dtype=np.float64)
        for v_i, v_name in enumerate(CANONICAL_VISEMES_15):
            coeff = VISEME_TO_ARKIT[v_name].get(k, 0.0)
            if coeff > 0.0:
                acc += vis_weights[:, v_i] * coeff
        arkit_curves[k] = np.clip(acc, 0.0, 1.0).astype(np.float32)

    # Ensure core jaw/mouth/blink channels are always present for downstream rigs
    for req_key in ("jawOpen", "mouthFunnel", "mouthPucker", "mouthSmileLeft", "mouthSmileRight"):
        if req_key not in arkit_curves:
            arkit_curves[req_key] = np.zeros((n_frames,), dtype=np.float32)

    # Enforce ARKit mouthClose <= jawOpen invariant on every synthesized frame
    if "mouthClose" in arkit_curves:
        arkit_curves["mouthClose"] = np.minimum(
            arkit_curves["mouthClose"],
            arkit_curves["jawOpen"],
        ).astype(np.float32)

    blink = _synthesize_blink_curve(times_s, float(blink_interval_s))
    arkit_curves["eyeBlinkLeft"] = blink.copy()
    arkit_curves["eyeBlinkRight"] = blink.copy()

    return LipSyncTrack(
        fps=fps_val,
        duration_s=final_dur,
        n_frames=n_frames,
        times_s=times_s,
        viseme_names=CANONICAL_VISEMES_15,
        viseme_weights=vis_weights.astype(np.float32),
        arkit_curves=arkit_curves,
        segments=segments,
        backend=backend,
    )
