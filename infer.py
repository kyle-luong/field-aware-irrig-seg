"""rgb_fi inference for 4-band tiles (tf2_validation, tf_rgb_patches).

Writes per-tile uint8 GeoTIFF + colorized PNG. With --with-labels also writes
metrics.json (per-class + macro IoU/F1, ignore_index=255).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from torchmetrics.classification import MulticlassF1Score, MulticlassJaccardIndex

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data import _field_channels, _normalize  # noqa: E402
from src.lit import SegLit  # noqa: E402


# class index -> RGB color (0 non-irrig, 1 flood, 2 sprinkler, 3 drip)
PALETTE = np.array([
    [ 40,  40,  40],
    [ 60, 120, 220],
    [240, 180,  60],
    [220,  80, 200],
], dtype=np.uint8)


def list_tiles(src: str) -> list[str]:
    return [Path(f).stem for f in sorted(glob.glob(os.path.join(src, "images", "*.tif")))]


def _read_image(img_path: str) -> tuple[np.ndarray, dict]:
    # 4-band layout: [B02, B03, B04, valid_count]. Training reads RGB as
    # [B04, B03, B02] from 14-band stacks; we match by reading bands [3, 2, 1].
    with rasterio.open(img_path) as r:
        red, green, blue = (r.read(b).astype(np.float32) for b in (3, 2, 1))
        profile = r.profile.copy()
    return np.stack([red, green, blue], axis=0), profile


def _build_rgb_fi_input(rgb: np.ndarray, fmask_path: str | None) -> np.ndarray:
    if fmask_path is None:
        fc = np.zeros((3, *rgb.shape[1:]), dtype=np.float32)
    else:
        with rasterio.open(fmask_path) as r:
            inst = r.read(1).astype(np.int32)
        fc = _field_channels(inst, k=3)
    return _normalize(np.concatenate([rgb, fc], axis=0))


def _save_geotiff(pred: np.ndarray, src_profile: dict, out_path: str) -> None:
    p = src_profile.copy()
    p.update(count=1, dtype="uint8", nodata=None, compress="lzw", driver="GTiff")
    for k in ("photometric", "interleave"):
        p.pop(k, None)
    with rasterio.open(out_path, "w", **p) as w:
        w.write(pred.astype(np.uint8), 1)


def _save_png(pred: np.ndarray, out_path: str) -> None:
    Image.fromarray(PALETTE[pred]).save(out_path)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",   required=True, help="Lightning checkpoint path")
    ap.add_argument("--src",    required=True, help="dataset root with images/ and field_data/field_masks/")
    ap.add_argument("--out",    required=True, help="output dir (will hold pred_tif/, pred_png/, metrics.json)")
    ap.add_argument("--input",  default="rgb_fi", choices=["rgb_fi"])
    ap.add_argument("--with-labels", action="store_true",
                    help="compute IoU/F1 against <src>/labels/<tile>_label.tif (ignore_index=255)")
    ap.add_argument("--num-classes", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_root = Path(args.out)
    (out_root / "pred_tif").mkdir(parents=True, exist_ok=True)
    (out_root / "pred_png").mkdir(parents=True, exist_ok=True)

    print(f"loading {args.ckpt}", flush=True)
    model = SegLit.load_from_checkpoint(args.ckpt, map_location=args.device).to(args.device)
    model.eval()

    tiles = list_tiles(args.src)
    print(f"found {len(tiles)} tiles in {args.src}", flush=True)

    metrics = None
    if args.with_labels:
        iou = MulticlassJaccardIndex(num_classes=args.num_classes, average="none",
                                     ignore_index=255).to(args.device)
        iou_m = MulticlassJaccardIndex(num_classes=args.num_classes, average="macro",
                                       ignore_index=255).to(args.device)
        f1 = MulticlassF1Score(num_classes=args.num_classes, average="none",
                               ignore_index=255).to(args.device)
        f1_m = MulticlassF1Score(num_classes=args.num_classes, average="macro",
                                 ignore_index=255).to(args.device)
        metrics = (iou, iou_m, f1, f1_m)

    n_no_field = 0
    n_no_label = 0
    for i, tid in enumerate(tiles):
        rgb, src_profile = _read_image(os.path.join(args.src, "images", f"{tid}.tif"))
        fmask_path = os.path.join(args.src, "field_data", "field_masks", f"{tid}_fields.tif")
        if not os.path.exists(fmask_path):
            fmask_path = None
            n_no_field += 1
        x = _build_rgb_fi_input(rgb, fmask_path)
        xt = torch.from_numpy(x).unsqueeze(0).to(args.device)
        logits = model.net(xt)
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        _save_geotiff(pred, src_profile, str(out_root / "pred_tif" / f"{tid}_pred.tif"))
        _save_png(pred, str(out_root / "pred_png" / f"{tid}_pred.png"))

        if metrics is not None:
            # tf2_validation labels drop the _YYYY year suffix even though
            # images and field masks include it.
            label_tid = re.sub(r"_\d{4}$", "", tid)
            lbl_path = os.path.join(args.src, "labels", f"{label_tid}_label.tif")
            if not os.path.exists(lbl_path):
                n_no_label += 1
            else:
                with rasterio.open(lbl_path) as r:
                    y = r.read(1).astype(np.int64)
                yt = torch.from_numpy(y).unsqueeze(0).to(args.device)
                pt = torch.from_numpy(pred.astype(np.int64)).unsqueeze(0).to(args.device)
                for m in metrics:
                    m.update(pt, yt)

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(tiles)}", flush=True)

    print(f"done. tiles with no field map: {n_no_field}", flush=True)

    if metrics is not None:
        iou, iou_m, f1, f1_m = metrics
        iou_per = iou.compute().cpu().numpy().tolist()
        f1_per = f1.compute().cpu().numpy().tolist()
        out = {
            "src": args.src,
            "ckpt": args.ckpt,
            "n_tiles": len(tiles),
            "n_no_label": n_no_label,
            "test_iou_macro": float(iou_m.compute().cpu().item()),
            "test_f1_macro":  float(f1_m.compute().cpu().item()),
            "test_iou_per_class": iou_per,
            "test_f1_per_class":  f1_per,
        }
        for c in range(args.num_classes):
            out[f"test_iou_c{c}"] = float(iou_per[c])
            out[f"test_f1_c{c}"] = float(f1_per[c])
        with open(out_root / "metrics.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {out_root / 'metrics.json'}", flush=True)
        print(f"  iou_macro={out['test_iou_macro']:.4f}  f1_macro={out['test_f1_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
