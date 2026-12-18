"""Prove eval/thresholds.yaml matches the numbers written in docs/RESEARCH_AND_LEARNINGS.md.
Extracts every threshold from the spec text by regex, independently of the yaml, then diffs."""
import re, sys, pathlib, yaml
root = pathlib.Path(__file__).resolve().parents[1]
brief = (root / "docs" / "RESEARCH_AND_LEARNINGS.md").read_text(encoding="utf-8")
def grab(pat, n=1):
    m = re.findall(pat, brief)
    assert len(m) >= n, f"brief pattern not found: {pat}"
    return m
b = {}
b["image_long_edge_px"] = int(grab(r"normalized to (\d+) px")[0])
b["tier_a"] = dict(
    silhouette_iou_min=float(grab(r"silhouette IoU >= ([\d.]+)")[0]),
    landmark_err_px_max=float(grab(r"mean landmark error <= ([\d.]+) px")[0]),
    contour_chamfer_px_max=float(grab(r"contour chamfer distance <= ([\d.]+) px")[0]))
mv = re.search(r"with 3 or more views: mean <= ([\d.]+) mm, p95 <= ([\d.]+) mm", brief)
sv = re.search(r"with 1 view:.*?mean <= ([\d.]+) mm", brief, re.S)
b["tier_b"] = dict(min_test_meshes=int(grab(r"at least (\d+) ground-truth")[0]),
    multi_view=dict(min_views=3, mean_mm_max=float(mv[1]), p95_mm_max=float(mv[2])),
    single_view=dict(mean_mm_target=float(sv[1])))
b["tier_c"] = dict(min_images=int(grab(r"with (\d+) or more images")[0]),
    heldout_iou_min=float(grab(r"held-out view:?\s*\n?\s*silhouette IoU >= ([\d.]+)|require silhouette IoU >= ([\d.]+)\s*\n?on the held-out")[0][1] or 0))
y = yaml.safe_load((root / "eval/thresholds.yaml").read_text())
ok = True
def walk(p, a, c):
    global ok
    if isinstance(a, dict):
        for k in a: walk(p + [k], a[k], c.get(k) if isinstance(c, dict) else None)
    else:
        same = a == c
        ok &= same
        print(f"{'OK  ' if same else 'DIFF'} {'.'.join(p):40s} brief={a!r:8} yaml={c!r}")
walk([], b, y)
print("THRESHOLDS MATCH BRIEF" if ok else "THRESHOLDS DO NOT MATCH BRIEF")
sys.exit(0 if ok else 1)
