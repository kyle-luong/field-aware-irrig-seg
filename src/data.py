"""Irrigation segmentation dataset.

Tile layout (14-band Sentinel-2 GeoTIFF, confirmed via KIIM/data/dataset_v2.py):
  band 1: B02 Blue
  band 2: B03 Green
  band 3: B04 Red
  band 4: B08 NIR
  band 5: B05  band 6: B06  band 7: B07  (red edge)
  band 8: B11 SWIR1   band 9: B12 SWIR2
  bands 10-14: aux masks (land/crop/irr/...) -- IGNORED to avoid label leakage.

Labels are uint8 with values {0, 1, 2, 3} (class 3 is rare):
  0 = non-irrigated, 1 = flood, 2 = sprinkler, 3 = drip.

Field-aware input modes additionally read field instance masks from
<state_dir>/field_data/field_masks/<tile_id>_fields.tif (int32; 0 = no field,
1..K = per-tile instance ids) and derive up to 3 channels: binary presence,
1-pixel boundary ring, and normalized distance transform to the nearest edge.
"""
from __future__ import annotations

import glob
import os
import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import rasterio
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset


# 1-indexed rasterio band numbers
BAND = {"B02": 1, "B03": 2, "B04": 3, "B08": 4, "B05": 5, "B06": 6, "B07": 7, "B11": 8, "B12": 9}


def _vi(name: str, b: dict) -> np.ndarray:
    eps = 1e-6
    if name == "ndvi":     return (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + eps)
    if name == "ndwi":     return (b["B03"] - b["B08"]) / (b["B03"] + b["B08"] + eps)
    if name == "evi":      return 2.5 * (b["B08"] - b["B04"]) / (b["B08"] + 6 * b["B04"] - 7.5 * b["B02"] + 1 + eps)
    if name == "savi":     return 1.5 * (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + 0.5 + eps)
    if name == "gndvi":    return (b["B08"] - b["B03"]) / (b["B08"] + b["B03"] + eps)
    if name == "msavi":    return (2 * b["B08"] + 1 - np.sqrt(np.maximum((2 * b["B08"] + 1) ** 2 - 8 * (b["B08"] - b["B04"]), 0.0))) / 2
    if name == "ndti":     return (b["B11"] - b["B12"]) / (b["B11"] + b["B12"] + eps)
    if name == "rvi":      return b["B08"] / (b["B04"] + eps)
    if name == "cigreen":  return b["B08"] / (b["B03"] + eps) - 1
    if name == "osavi":    return (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + 0.16 + eps)
    raise ValueError(f"unknown VI: {name}")


VI_DEFAULT = ["ndvi", "ndwi", "evi", "savi", "gndvi", "msavi", "ndti", "rvi", "cigreen", "osavi"]


def _read_bands(path: str, names: Sequence[str]) -> dict:
    with rasterio.open(path) as src:
        return {n: src.read(BAND[n]).astype(np.float32) for n in names}


def _rgb_at(img_dir: str, tile_id: str, season: str) -> np.ndarray:
    b = _read_bands(os.path.join(img_dir, f"{tile_id}_{season}.tif"), ["B04", "B03", "B02"])
    return np.stack([b["B04"], b["B03"], b["B02"]], 0)


def _vis_s4(img_dir: str, tile_id: str, vi_names: Sequence[str]) -> np.ndarray:
    b = _read_bands(os.path.join(img_dir, f"{tile_id}_s4.tif"),
                    ["B02", "B03", "B04", "B08", "B11", "B12"])
    return np.stack([_vi(n, b) for n in vi_names], 0).astype(np.float32)


def load_instance_map(state_dir: str, tile_id: str) -> np.ndarray:
    """Load the int32 field instance mask. 0 = no field; 1..K = per-tile field ids."""
    path = os.path.join(state_dir, "field_data", "field_masks", f"{tile_id}_fields.tif")
    with rasterio.open(path) as r:
        return r.read(1).astype(np.int32)


def _field_channels(inst: np.ndarray, k: int) -> np.ndarray:
    """k in {1,3}: binary; binary+boundary+distance. Output (k, H, W) float32."""
    binary = (inst > 0).astype(np.float32)
    if k == 1:
        return binary[None]
    # 1-px boundary: anywhere two neighboring pixels carry different instance ids.
    boundary = ((ndi.maximum_filter(inst, size=3) != ndi.minimum_filter(inst, size=3))
                & (binary > 0)).astype(np.float32)
    # Normalized distance transform (within-field distance to nearest edge).
    dist = ndi.distance_transform_edt(binary > 0)
    if dist.max() > 0:
        dist = dist / dist.max()
    return np.stack([binary, boundary, dist.astype(np.float32)], axis=0)


def build_input(state_dir: str, tile_id: str, mode: str,
                vi_names: Sequence[str] = VI_DEFAULT) -> np.ndarray:
    """Return CHW float32 tensor for a single tile. state_dir is the per-state root
    (.../Utah, .../Colorado_All) containing images/ and field_data/."""
    img = os.path.join(state_dir, "images")

    if mode == "rgb":
        return _rgb_at(img, tile_id, "s4")
    if mode == "rgb_vi":
        return np.concatenate([_rgb_at(img, tile_id, "s4"), _vis_s4(img, tile_id, vi_names)], 0)
    if mode == "rgb_time":
        return np.concatenate([_rgb_at(img, tile_id, s) for s in ("s3", "s4", "s5")], 0)
    if mode == "rgb_vi_time":
        return np.concatenate(
            [_rgb_at(img, tile_id, s) for s in ("s3", "s4", "s5")]
            + [_vis_s4(img, tile_id, vi_names)],
            0,
        )

    # field-aware variants
    if mode == "rgb_fb":
        base = _rgb_at(img, tile_id, "s4")
        fc = _field_channels(load_instance_map(state_dir, tile_id), k=1)
        return np.concatenate([base, fc], 0)
    if mode == "rgb_fi":
        base = _rgb_at(img, tile_id, "s4")
        fc = _field_channels(load_instance_map(state_dir, tile_id), k=3)
        return np.concatenate([base, fc], 0)
    if mode == "rgb_vi_time_fb":
        base = build_input(state_dir, tile_id, "rgb_vi_time", vi_names)
        fc = _field_channels(load_instance_map(state_dir, tile_id), k=1)
        return np.concatenate([base, fc], 0)
    if mode == "rgb_vi_time_fi":
        base = build_input(state_dir, tile_id, "rgb_vi_time", vi_names)
        fc = _field_channels(load_instance_map(state_dir, tile_id), k=3)
        return np.concatenate([base, fc], 0)

    raise ValueError(f"unknown input mode: {mode}")


def _normalize(x: np.ndarray) -> np.ndarray:
    # Per-tile percentile normalization, then clip to [-3, 3]. The clip is
    # essential for VI channels that involve division (RVI = NIR/RED, CIgreen =
    # NIR/GREEN - 1): when the denominator is near-zero (shadows/water), raw VI
    # values can be tens of thousands. Without clipping, a few outlier pixels
    # produce gradients large enough to blow up zero-init weights on step 1 and
    # collapse the network on step 2.
    lo = np.percentile(x, 1, axis=(1, 2), keepdims=True)
    hi = np.percentile(x, 99, axis=(1, 2), keepdims=True)
    z = (x - lo) / np.maximum(hi - lo, 1e-6)
    return np.clip(z, -3.0, 3.0).astype(np.float32)


@dataclass
class TileSpec:
    state_dir: str
    tile_id: str


class IrrigationDataset(Dataset):
    """Returns (x, y) by default; (x, y, instance_map) when return_instance=True."""

    def __init__(self, tiles: list[TileSpec], input_mode: str,
                 augment: bool = False, return_instance: bool = False):
        self.tiles = tiles
        self.mode = input_mode
        self.augment = augment
        self.return_instance = return_instance

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, i: int):
        t = self.tiles[i]
        x = _normalize(build_input(t.state_dir, t.tile_id, self.mode))
        with rasterio.open(os.path.join(t.state_dir, "labels", f"{t.tile_id}_label.tif")) as r:
            y = r.read(1).astype(np.int64)
        inst = load_instance_map(t.state_dir, t.tile_id) if self.return_instance else None

        if self.augment:
            if random.random() < 0.5:
                x = x[:, :, ::-1].copy(); y = y[:, ::-1].copy()
                if inst is not None: inst = inst[:, ::-1].copy()
            if random.random() < 0.5:
                x = x[:, ::-1, :].copy(); y = y[::-1, :].copy()
                if inst is not None: inst = inst[::-1, :].copy()
            k = random.randint(0, 3)
            if k:
                x = np.rot90(x, k, axes=(1, 2)).copy(); y = np.rot90(y, k).copy()
                if inst is not None: inst = np.rot90(inst, k).copy()

        if inst is not None:
            return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(inst)
        return torch.from_numpy(x), torch.from_numpy(y)


def list_tiles(state_dir: str, require_field: bool = False) -> list[TileSpec]:
    """Tiles where image set (all 3 seasons) + label exist. If require_field=True,
    also requires <state_dir>/field_data/field_masks/<tile>_fields.tif.
    Also drops tiles whose label is entirely class 0 (no useful supervision)."""
    label_paths = sorted(glob.glob(os.path.join(state_dir, "labels", "*_label.tif")))
    out = []
    for p in label_paths:
        tid = os.path.basename(p).replace("_label.tif", "")
        ok = all(os.path.exists(os.path.join(state_dir, "images", f"{tid}_{s}.tif")) for s in ("s3", "s4", "s5"))
        if require_field:
            ok = ok and os.path.exists(
                os.path.join(state_dir, "field_data", "field_masks", f"{tid}_fields.tif")
            )
        if not ok:
            continue
        with rasterio.open(p) as r:
            uniq = np.unique(r.read(1))
        if uniq.size == 1 and uniq[0] == 0:
            continue
        out.append(TileSpec(state_dir=state_dir, tile_id=tid))
    return out


def state_dirs(data_root: str, state: str) -> list[str]:
    if state == "Utah":
        return [os.path.join(data_root, "Utah")]
    if state == "Colorado_All":
        return [os.path.join(data_root, "Colorado_All")]
    if state == "Combined":
        return [os.path.join(data_root, "Utah"), os.path.join(data_root, "Colorado_All")]
    raise ValueError(state)


def gather_tiles(data_root: str, state: str, require_field: bool = False) -> list[TileSpec]:
    out = []
    for d in state_dirs(data_root, state):
        out.extend(list_tiles(d, require_field=require_field))
    return out


def split_train_val(tiles: list[TileSpec], val_frac: float, seed: int) -> tuple[list[TileSpec], list[TileSpec]]:
    rng = random.Random(seed)
    idx = list(range(len(tiles)))
    rng.shuffle(idx)
    n_val = int(round(len(tiles) * val_frac))
    return [tiles[i] for i in idx[n_val:]], [tiles[i] for i in idx[:n_val]]


# What needs the field instance map at training time?
FIELD_INPUT_MODES = {"rgb_fb", "rgb_fi", "rgb_vi_time_fb", "rgb_vi_time_fi"}
