"""Compare the polished asset with the archived renders on identical cameras."""
import json
import runpy

import cv2
import numpy as np
from PIL import Image, ImageDraw

from polish_vela_groom import BACK, BASE, ENGINE, OUT, REF
from render_vela_polish import read_image


def main():
    score = runpy.run_path(str(ENGINE / "vela/04f_run_vela_v3_iter7b_gpt26_1to1.py"))["_eval_view_metrics"]
    cams = json.loads((REF / "cameras_6view.json").read_bytes())["cams"]
    before = json.loads((BASE / "vela_iter7b_gpt26_report.json").read_bytes())
    after = json.loads((OUT / "gaussian_metrics.json").read_bytes())
    after["track1_per_view"] = {}
    for name, cam in cams.items():
        size = (cam["res_w"], cam["res_h"])
        mask_dir = REF / "masks_6view" / name
        masks = [read_image(mask_dir / (field+".png"), size) for field in ("hair", "skin", "head_silhouette")]
        depth = cv2.resize(np.load(cam["bare_depth_npy"]), size, interpolation=cv2.INTER_NEAREST)
        ref = read_image(REF / "gpt26_aligned" / ("gpt26_aligned_"+name+".png"), size, True)
        rgb = read_image(OUT / ("track1_cycles_"+name+".png"), size, True)
        alpha = read_image(OUT / ("track1_cycles_mask_"+name+".png"), size)
        after["track1_per_view"][name] = score(rgb, ref, alpha, *masks, depth)

    summary = {}
    for track in range(1, 4):
        field = f"track{track}_per_view"
        def collect(run):
            views = run[field]
            return {"back_hair_iou": views[BACK]["hair_iou"], "back_skin_bleed_pct": views[BACK]["skin_bleed_pct"],
                    "mean_six_view_hair_iou": round(float(np.mean([v["hair_iou"] for v in views.values()])), 4)}
        summary[f"track{track}"] = {"before": collect(before), "after": collect(after)}

    # Fixed 768px image rectangles contain the two visible crown patches in the archive.
    rois = {"novel_plus90_left_ear": (455, 62, 605, 145), "novel_plus135_3qback_left": (345, 66, 485, 157)}
    sheet = Image.new("RGB", (960, 540), "#202020")
    draw = ImageDraw.Draw(sheet)
    crown = {}
    for row, (label, directory) in enumerate((("Iteration 7b", BASE / "02_track1_cycles"), ("Polished", OUT))):
        for col, name in enumerate((*rois, BACK)):
            path = directory / f"track1_cycles_{name}.png"
            with Image.open(path) as img:
                if name in rois:
                    rgb = np.asarray(img.convert("RGB").crop(rois[name]), dtype=int)
                    blue = (rgb[..., 2] - rgb[..., 0] > 8) & (rgb[..., 2] - rgb[..., 1] > 3)
                    crown.setdefault(name, {"roi_xyxy": rois[name]})[label] = int(blue.sum())
                    x, y, right, bottom = rois[name]
                    crop = img.crop((x-45, y-40, right+45, bottom+60))
                    caption = "+90 crown" if "plus90" in name else "+135 crown"
                else:
                    crop = img.crop((65, 255, 712, 760))
                    caption = "Back nape"
                crop.thumbnail((316, 235), Image.Resampling.LANCZOS)
                sheet.paste(crop, (col*320+(320-crop.width)//2, row*270+27))
                draw.text((col*320+8, row*270+7), f"{label}   {caption}", fill="white")
    result = {"summary": summary, "blue_crown_pixels": crown, "per_view": after}
    # Distinguish a lower hem overshoot from hair covering the ears. Both appear
    # in a whole-image overlap score, but only the former measures a nape trim.
    size = (cams[BACK]["res_w"], cams[BACK]["res_h"])
    labels = REF / "masks_6view" / BACK
    hair = read_image(labels / "hair.png", size) > .5
    skin = read_image(labels / "skin.png", size) > .5
    y = np.arange(size[1])[:, None]
    hem = np.where(hair, y, -1).max(axis=0)
    columns = np.flatnonzero(hem >= 0)
    central = columns[len(columns)//4:3*len(columns)//4]
    nape = (hem >= 0) & (y > np.maximum(hem, np.median(hem[central])-6))
    result["back_nape_pixels"] = {}
    for label, directory in (("before", BASE / "02_track1_cycles"), ("after", OUT)):
        predicted = read_image(directory / f"track1_cycles_mask_{BACK}.png", size) > .35
        overlap = predicted & skin
        result["back_nape_pixels"][label] = {
            "hair_below_hem": int((predicted & nape).sum()), "skin_overlap": int(overlap.sum()),
            "skin_overlap_below_hem": int((overlap & nape).sum())}
    overlay = read_image(OUT / f"track1_cycles_{BACK}.png", size, True)
    overlay[overlap] = [255, 0, 0]
    Image.fromarray(overlay).resize((400, 400)).save(OUT / "back_skin_overlap.png")
    nape_sheet = Image.new("RGB", (900, 325), "#202020")
    nape_draw = ImageDraw.Draw(nape_sheet)
    sources = (("Reference", REF / "gpt26_aligned" / f"gpt26_aligned_{BACK}.png"),
               ("Iteration 7b", BASE / "02_track1_cycles" / f"track1_cycles_{BACK}.png"),
               ("Polished", OUT / f"track1_cycles_{BACK}.png"))
    for col, (label, path) in enumerate(sources):
        with Image.open(path) as im:
            nape_sheet.paste(im.convert("RGB").resize((300, 300), Image.Resampling.LANCZOS), (300*col, 25))
        nape_draw.text((300*col+8, 6), label, fill="white")
    nape_sheet.save(OUT / "nape_comparison.png")
    sheet.save(OUT / "before_after.png")
    (OUT / "review.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"summary": summary, "blue_crown_pixels": crown}, indent=2))


if __name__ == "__main__":
    main()
