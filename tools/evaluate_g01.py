"""Check G01 on the frozen development images and the recorded DINOv2 measurements."""
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
import yaml
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from moppet.ingest.face_landmarks_v2 import compute_landmark_visibility, estimate_head_yaw_deg
from moppet.ingest.normalize import compute_calibrated_reprojection_error_pct_iod
from moppet.stages.ingest import classify_view_kind

ROOT = Path(__file__).resolve().parents[1]
QUALITY = ROOT / "quality" / "aaa2027"


def check_pack(detector, pack, thresholds):
    cameras = json.loads(Path(pack["cameras_gt_path"]).read_bytes())
    landmarks, visibility = {}, {}
    min_dimension = float("inf")
    for name in cameras:
        image = mp.Image.create_from_file(str(Path(pack["refs_dir"]) / (name + ".png")))
        min_dimension = min(min_dimension, image.width, image.height)
        detections = detector.detect(image).face_landmarks
        if not detections:
            continue
        points = np.array([(p.x * image.width, p.y * image.height) for p in detections[0]], np.float32)
        kind = classify_view_kind(name)
        if kind.startswith(("profile", "three_quarter")):
            dx = points[1, 0] - points[:468, 0].mean()
            if abs(dx) > 3:
                kind = kind.rsplit("_", 1)[0] + ("_right" if dx > 0 else "_left")
        yaw = estimate_head_yaw_deg(points, view_kind=kind)
        landmarks[name] = points
        visibility[name] = compute_landmark_visibility(points, yaw, view_kind=kind)
    score = compute_calibrated_reprojection_error_pct_iod(landmarks, cameras, visibility)
    passed = (score["available"] and min_dimension >= thresholds["min_resolution_px"]
              and score["median_pct_iod"] <= thresholds["calibrated_mv_landmark_reproj_median_iod_pct_max"]
              and score["p95_pct_iod"] <= thresholds["calibrated_mv_landmark_reproj_p95_iod_pct_max"])
    return {"id": pack["id"], "input_views": len(cameras), "min_dimension": min_dimension,
            "detected_views": list(landmarks), "reprojection": score, "passed": passed}


def main():
    thresholds = yaml.safe_load((QUALITY / "evaluation-profile.yaml").read_bytes())["stage_thresholds"]["G01_input_consistency"]
    packs = json.loads((QUALITY / "dataset-manifest.json").read_bytes())["splits"]["dev"]
    settings = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / "assets" / "face_landmarker.task")), num_faces=1)
    with vision.FaceLandmarker.create_from_options(settings) as detector:
        reprojection = [check_pack(detector, pack, thresholds) for pack in packs]
    recorded = json.loads((QUALITY / "metrics" / "g01_validation.json").read_bytes())
    measurements = {p["id"]: p["identity"] for p in recorded["cc0_dev_6"]}
    measurements["rex_4v"] = recorded["rex_4v"]["identity"]
    identities = {name: {"min_cosine": value.get("min_cosine"), "backend": value.get("backend"),
                         "passed": bool(value.get("available") and value.get("backend") == "facebook/dinov2-large"
                                        and value["min_cosine"] >= thresholds["identity_cosine_min"])}
                  for name, value in measurements.items()}
    result = {"passed": bool(reprojection and identities and all(r["passed"] for r in reprojection)
                             and all(r["passed"] for r in identities.values())),
              "thresholds": thresholds, "fresh_development_reprojection": reprojection,
              "recorded_identity_source": "metrics/g01_validation.json", "recorded_identity": identities}
    output = QUALITY / "reports" / "G01" / "threshold_check.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"G01 {'PASS' if result['passed'] else 'FAIL'}: {sum(r['passed'] for r in reprojection)}/{len(packs)} "
          f"development packs passed reprojection and resolution; "
          f"{sum(r['passed'] for r in identities.values())}/{len(identities)} recorded identities passed.")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
