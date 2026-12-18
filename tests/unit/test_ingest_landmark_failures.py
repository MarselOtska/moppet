"""Check native task lifetime during repeated headless reference ingestion."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from moppet.stages.ingest import _detect_landmarks_view, classify_view_kind


@pytest.mark.parametrize("outcome", ["face", "empty", "bad_image", "bad_detector"])
def test_landmarker_is_closed_on_every_exit(tmp_path: Path, monkeypatch, outcome: str) -> None:
    events = []

    class Detector:
        def __enter__(self):
            events.append("open")
            return self

        def __exit__(self, *args):
            events.append("close")

        def detect(self, image):
            if outcome == "bad_detector":
                raise RuntimeError("inference failed")
            point = SimpleNamespace(x=0.25, y=0.5)
            return SimpleNamespace(face_landmarks=[[point] * 478] if outcome == "face" else [])

    def read_image(path):
        if outcome == "bad_image":
            raise ValueError("cannot decode")
        return SimpleNamespace(width=40, height=60)

    factory = SimpleNamespace(create_from_options=lambda opts: Detector())
    options = SimpleNamespace
    vision = SimpleNamespace(FaceLandmarkerOptions=options, FaceLandmarker=factory)
    tasks = SimpleNamespace(python=SimpleNamespace(BaseOptions=options, vision=vision))
    api = SimpleNamespace(Image=SimpleNamespace(create_from_file=read_image))
    monkeypatch.setitem(sys.modules, "mediapipe", api)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", tasks.python)
    model = tmp_path / "model.task"
    model.touch()
    points, backend = _detect_landmarks_view(tmp_path / "test.png", model)
    assert events == ["open", "close"]
    if outcome == "face":
        assert backend == "mediapipe_478" and points.shape == (478, 2)
        assert tuple(points[0]) == (10.0, 30.0)
    else:
        assert backend == "none" and points is None


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("06-05-teeth-and-mouth-interior", "unknown"),
        ("06-04-mouth_interior", "unknown"),
        ("06-04-Teeth", "unknown"),
        ("06-05-oral_cavity", "unknown"),
        ("06-05-gums", "unknown"),
        ("06-04-upper-lip", "unknown"),
        ("06-05-tongue", "unknown"),
        ("06-04-hands", "unknown"),
        ("06-05-fingernails", "unknown"),
        ("06-04-left-eye", "eye_closeup"),
        ("06-05-RIGHT_EYE", "eye_closeup"),
        ("06-04", "eye_closeup"),
        ("06-05", "eye_closeup"),
        ("06-04-lef eye", "eye_closeup"),
        ("06-05-eye-closed", "expression"),
        ("04-08-left-eye-closed", "expression"),
        ("eye_closeup", "eye_closeup"),
        ("06-05-TEETH-AND-MOUTH-INTERIOR.png", "unknown"),
        ("pack-06-05-tongue", "unknown"),
        ("pack-06-04", "eye_closeup"),
        ("ref.left-eye", "eye_closeup"),
        ("rex.v2.left_eye", "eye_closeup"),
        ("sample.iris", "eye_closeup"),
        ("nested.right.eye", "eye_closeup"),
        ("ref.blink", "expression"),
        ("ref.eyes.closed", "expression"),
        ("ref.left.eye.closed", "expression"),
        ("body_front_hands_down", "body_front"),
        ("full_front_hands_on_hips", "body_front"),
        ("A-pose front hands", "front"),
        ("body_profile_lift_left_hand", "body_profile"),
        ("05-01-AH jaw dropped, mouth open, upper teeth just visible", "expression"),
        ("05-03-EE lips stretched wide, teeth close together and visible", "expression"),
        ("05-04-FV upper teeth resting on the lower lip", "expression"),
        ("05-06-mouth open teeth visible", "expression"),
        ("smile_showing_teeth", "expression"),
        ("06-04-full_front_hands", "unknown"),
        ("left_palm", "unknown"),
        ("handstand-body_front", "body_front"),
        ("eye-close-up", "eye_closeup"),
        ("04-08-blink", "expression"),
        ("06-05-left-eye", "eye_closeup"),
        ("03-01-front", "front"),
        ("04-01-mouth_shape", "expression"),
    ],
)
def test_anatomical_detail_takes_precedence_over_plate_number(stem: str, expected: str) -> None:
    assert classify_view_kind(stem) == expected


def test_dental_plate_cannot_become_a_pose_or_hair_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from PIL import Image

    from moppet.stages import ingest, matte

    refs = tmp_path / "refs"
    refs.mkdir()
    rng = np.random.default_rng(27)
    photo = rng.integers(10, 245, size=(272, 352, 3), dtype=np.uint8)
    Image.fromarray(photo).save(refs / "06-05-mouth-interior.png")

    def unexpected(*args, **kwargs):
        pytest.fail("A dental reference reached the pose or hair estimator")

    def segment(rgb, kind, landmarks):
        assert kind == "unknown" and landmarks is None
        masks = ingest._segment_heuristic(rgb, kind, landmarks)
        masks["hair"][:] = 255
        return masks

    monkeypatch.setattr(ingest, "_detect_landmarks_view", unexpected)
    monkeypatch.setattr(ingest, "compute_gabor_orientation_field", unexpected)
    monkeypatch.setattr(ingest, "_try_sam2_segment", segment)
    monkeypatch.setattr(matte, "refine_foreground", lambda *args: None)
    run = ingest.run_ingest(
        refs, tmp_path / "audit", mediapipe_model=tmp_path / "model.task", use_gpu_marigold=False,
    )
    (view,) = run.views
    assert view.kind == "unknown" and not view.has_face
    assert view.gabor_path is None and view.normal_path is None
    assert view.landmarks_path is None and view.landmark_count == 0


def test_body_poses_and_speech_captions_reach_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from PIL import Image

    from moppet.stages import ingest, matte

    refs = tmp_path / "refs"
    refs.mkdir()
    rng = np.random.default_rng(35)
    names = {"body_front_hands_down", "05-04-FV upper teeth resting on the lower lip"}
    for name in sorted(names):
        image = rng.integers(10, 245, size=(272, 352, 3), dtype=np.uint8)
        Image.fromarray(image).save(refs / f"{name}.png")
    detected = []

    def detect(path: Path, model: Path) -> tuple[None, str]:
        detected.append(path.stem)
        return None, "none"

    monkeypatch.setattr(ingest, "_detect_landmarks_view", detect)
    monkeypatch.setattr(ingest, "_try_sam2_segment", lambda *args: None)
    monkeypatch.setattr(matte, "refine_foreground", lambda *args: None)
    run = ingest.run_ingest(
        refs, tmp_path / "audit", mediapipe_model=tmp_path / "model.task", use_gpu_marigold=False,
    )
    assert sorted(detected) == sorted(names)
    assert {v.kind for v in run.views} == {"body_front", "expression"}


@pytest.fixture
def local_marigold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from moppet.stages import ingest

    # The provider is synthetic. No optional Torch or diffusers install is needed for this test.
    monkeypatch.setattr(ingest, "metadata", SimpleNamespace(version=lambda pkg: "fixture"))
    root = tmp_path / "models"
    for name in ("marigold-normals-v1-1", "marigold-iid-appearance-v1-1"):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "model_index.json").write_bytes(b"{}")
        for component in ("unet", "vae", "text_encoder"):
            (folder / component).mkdir()
            (folder / component / "test.fp16.safetensors").write_bytes(b"fixture")

    monkeypatch.setattr(ingest, "find_marigold_model", lambda name: str(root / name))
    return root


def test_changed_input_cannot_reuse_old_neural_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_marigold: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import hashlib

    import numpy as np
    from PIL import Image

    from moppet.stages import ingest, matte

    refs, dst = tmp_path / "refs", tmp_path / "project"
    refs.mkdir()
    photo = refs / "front.png"
    rng = np.random.default_rng(17)
    im = rng.integers(5, 240, size=(272, 320, 3), dtype=np.uint8)
    Image.fromarray(im).save(photo)
    calls = []

    def infer(inputs, use_gpu_marigold, gpu_policy):
        (img,) = inputs
        calls.append(hashlib.sha256(img.tobytes()).hexdigest())
        n = np.zeros_like(img, dtype=np.float32)
        n[..., 2] = 1
        return [(n, img.astype(np.float32) / 255, n[..., 0], "marigold_v1_1_cuda")]

    monkeypatch.setattr(ingest, "_detect_landmarks_view", lambda *args: (None, "none"))
    monkeypatch.setattr(ingest, "_try_sam2_segment", lambda *args: None)
    monkeypatch.setattr(matte, "refine_foreground", lambda *args: None)
    monkeypatch.setattr(ingest, "_extract_marigold_batch_or_fallback", infer)

    def replay():
        audit = ingest.run_ingest(refs, dst, mediapipe_model=tmp_path / "model.task")
        (view,) = audit.views
        return view

    first = replay()
    replay()
    assert len(calls) == 1
    # Same name and dimensions, different reference, including the same landmarks.
    Image.fromarray(im[:, ::-1]).save(photo)
    new = replay()
    assert new.source_sha256 != first.source_sha256
    assert len(calls) == 2 and calls[0] != calls[1]
    np.testing.assert_array_equal(np.load(new.iid_albedo_path), im[:, ::-1].astype(np.float32) / 255)
    # Stale metadata cannot legitimize an interrupted or corrupted array.
    with Path(new.normal_path).open("wb") as f:
        f.write(b"truncated")
    replay()
    assert len(calls) == 3
    np.save(new.iid_roughness_path, np.ones(im.shape[:2], np.float32))
    replay()
    assert len(calls) == 4
    assert ingest._load_neural_normals(first) is None
    decisions = {}
    assert ingest._load_neural_normals(new, decisions=decisions) is not None
    assert decisions == {new.name: "verified neural input"}
    assert ingest._load_neural_normals(new.model_copy(update={"width": new.width + 1})) is None
    folder = Path(new.normal_path).parent
    # A .npy file alone does not establish its backend or the originating subject.
    receipt = folder / "marigold.sha256"
    receipt.unlink()
    caplog.clear()
    assert ingest._load_neural_normals(new, decisions=decisions) is None
    assert "missing receipt" in decisions[new.name]
    assert new.name in caplog.text and "missing receipt" in caplog.text and "ingest" in caplog.text
    replacement = replay()
    assert len(calls) == 5
    meta = folder / "marigold_meta.json"
    meta.write_text("[]", encoding="utf-8")
    assert ingest._load_neural_normals(replacement) is None
    meta.unlink()
    assert ingest._load_neural_normals(replacement) is None
    replay()
    assert len(calls) == 6
    # A failed prediction must never publish a receipt for the new image.
    Image.fromarray(im[::-1, :]).save(photo)

    def invalid(*args, **kwargs):
        batch = infer(*args, **kwargs)
        batch[0][0][0, 0, 2] = np.nan
        return batch

    monkeypatch.setattr(ingest, "_extract_marigold_batch_or_fallback", invalid)
    with pytest.raises(ValueError, match="invalid marigold"):
        replay()
    monkeypatch.setattr(ingest, "_extract_marigold_batch_or_fallback", infer)
    verified = replay()
    assert len(calls) == 8
    assert ingest._load_neural_normals(verified) is not None
    # An in-place model or provider change invalidates the entire prediction, even at the same size.
    weights = local_marigold / "marigold-iid-appearance-v1-1/unet/test.fp16.safetensors"
    weights.write_bytes(b"changed")
    assert ingest._load_neural_normals(verified) is None
    replay()
    assert len(calls) == 9
    index = local_marigold / "marigold-normals-v1-1/model_index.json"
    index.write_bytes(b'{"version": 2}')
    replay()
    assert len(calls) == 10
    version = ingest.metadata.version
    monkeypatch.setattr(ingest.metadata, "version", lambda pkg: "new" if pkg == "torch" else version(pkg))
    replay()
    assert len(calls) == 11
    replay()
    assert len(calls) == 11
    weights.unlink()
    assert ingest._load_neural_normals(verified) is None
    replay()
    assert not receipt.exists()
    assert len(calls) == 12


def test_model_hash_scan_once_per_stage(
    local_marigold: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from moppet.stages import ingest

    calls = []
    real = ingest._model_digest

    def observe(name: str) -> str:
        calls.append(name)
        return real(name)

    monkeypatch.setattr(ingest, "_model_digest", observe)
    memo = {}
    assert ingest._prediction_key(False, memo)
    assert not calls
    first = ingest._prediction_key(True, memo)
    assert first and ingest._prediction_key(True, memo) == first
    assert calls == list(ingest._MARIGOLD_MODELS)
    assert ingest._prediction_key(True, {}) == first
    assert calls == list(ingest._MARIGOLD_MODELS) * 2


def test_cpu_cache_is_distinct_from_neural_fit_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from PIL import Image

    from moppet.stages import ingest, matte

    rng = np.random.default_rng(61)
    refs = tmp_path / "refs"
    refs.mkdir()
    file = refs / "front.png"
    Image.fromarray(rng.integers(0, 255, (280, 320, 3), dtype=np.uint8)).save(file)
    calls = []
    original = ingest._extract_marigold_batch_or_fallback

    def infer(images, use_gpu_marigold, gpu_policy):
        calls.append(use_gpu_marigold)
        return original(images, use_gpu_marigold=False)

    monkeypatch.setattr(ingest, "_detect_landmarks_view", lambda *args: (None, "none"))
    monkeypatch.setattr(ingest, "_try_sam2_segment", lambda *args: None)
    monkeypatch.setattr(matte, "refine_foreground", lambda *args: None)
    monkeypatch.setattr(ingest, "_extract_marigold_batch_or_fallback", infer)

    for enabled in (False, False, True):
        audit = ingest.run_ingest(
            refs, tmp_path / "audit", mediapipe_model=tmp_path / "none", use_gpu_marigold=enabled,
        )
        (view,) = audit.views
        assert ingest._load_neural_normals(view) is None
        assert any("cpu_intrinsic_fallback" in w for w in audit.warnings)
    assert calls == [False, True]
    Image.fromarray(rng.integers(0, 255, (280, 320, 3), dtype=np.uint8)).save(file)
    ingest.run_ingest(refs, tmp_path / "audit", mediapipe_model=tmp_path / "none", use_gpu_marigold=False)
    assert calls == [False, True, False]


def test_prediction_does_not_depend_on_batch_order_or_cache_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A previously cached view must not shift the diffusion stream for other views."""
    from contextlib import nullcontext

    import numpy as np

    from moppet.stages import ingest

    # Simulate a stochastic backend without requiring a GPU or pretrained weights.
    global_stream = np.random.default_rng(73)
    calls = []

    class Pipeline:
        device = "cuda"

        @classmethod
        def from_pretrained(cls, model, **kwargs):
            self = cls()
            self.model = model
            return self

        def to(self, device):
            return self

        def __call__(self, image, *, num_inference_steps, ensemble_size, generator=None):
            calls.append(self.model)
            rng = generator if generator is not None else global_stream
            values = rng.random((2, image.height, image.width, 3), dtype=np.float32)
            return SimpleNamespace(prediction=values)

    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None),
        Generator=lambda device: SimpleNamespace(manual_seed=np.random.default_rng),
        float16="fp16",
    )
    diffusers = SimpleNamespace(MarigoldNormalsPipeline=Pipeline, MarigoldIntrinsicsPipeline=Pipeline)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setattr(ingest, "GpuGuard", lambda **kwargs: nullcontext())
    monkeypatch.setattr(ingest, "find_marigold_model", lambda name: name)

    a = np.full((64, 80, 3), 90, np.uint8)
    b = np.flip(a + 1, axis=1)
    first, other, duplicate = ingest._extract_marigold_batch_or_fallback([a, b, a.copy()])
    only = ingest._extract_marigold_or_fallback(a)
    assert len(calls) == 8
    assert first[3] == other[3] == duplicate[3] == only[3] == "marigold_v1_1_cuda"
    for channel in range(3):
        np.testing.assert_array_equal(first[channel], duplicate[channel])
        np.testing.assert_array_equal(first[channel], only[channel])
        assert not np.array_equal(first[channel], other[channel])
