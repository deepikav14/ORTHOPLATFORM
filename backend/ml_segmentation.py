"""
backend/ml_segmentation.py
──────────────────────────
Semantic segmentation on drone orthomosaics using SegFormer-b2
finetuned on LoveDA (8 aerial land-cover classes).

Outputs:
    seg_overlay.jpg     – colour overlay blended onto orthophoto (preview)
    seg_map.jpg         – pure flat-colour segmentation map
    seg_labelled.tif    – single-band GeoTIFF with class IDs per pixel
    seg_stats.json      – per-class pixel count + % area coverage
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import cv2

# ── LoveDA class names (8 classes) ───────────────────────────────────────────
LOVEDA_NAMES = {
    0: "Background",
    1: "Building",
    2: "Road",
    3: "Water",
    4: "Barren",
    5: "Forest",
    6: "Agricultural",
    7: "Unknown",
}

# ── Classes relevant for aerial/drone analysis ────────────────────────────────
AERIAL_RELEVANT = {
    1,  # Building
    2,  # Road
    3,  # Water
    4,  # Barren
    5,  # Forest
    6,  # Agricultural
}


def _get_palette_bgr() -> np.ndarray:
    """Return (8, 3) uint8 array of BGR colours for LoveDA classes."""
    palette = np.array([
        [0,   0,   0  ],  # 0 Background
        [0,   0,   255],  # 1 Building   (red in BGR)
        [128, 128, 128],  # 2 Road       (grey)
        [255, 0,   0  ],  # 3 Water      (blue in BGR)
        [19,  69,  139],  # 4 Barren     (dark brown in BGR)
        [0,   255, 0  ],  # 5 Forest     (green)
        [0,   255, 255],  # 6 Agricultural (yellow in BGR)
        [255, 255, 255],  # 7 Unknown    (white)
    ], dtype=np.uint8)
    return palette


def _read_ortho_rgb(path: str, max_dim: int = 2048) -> tuple[np.ndarray, float]:
    """Read orthophoto → uint8 BGR. Returns (bgr, scale)."""
    try:
        import rasterio
        with rasterio.open(path) as src:
            data = src.read()
            h, w = data.shape[1], data.shape[2]
            scale = min(1.0, max_dim / max(h, w))
            nh, nw = int(h * scale), int(w * scale)

            bands = []
            for b in range(min(3, data.shape[0])):
                band = data[b].astype(np.float32)
                nd = src.nodata
                mask = (band != nd) if nd is not None else np.ones_like(band, bool)
                p2, p98 = np.percentile(band[mask], (2, 98)) if mask.any() else (0, 255)
                band = np.clip((band - p2) / (p98 - p2 + 1e-6) * 255, 0, 255).astype(np.uint8)
                bands.append(band)

            if len(bands) == 1:
                bands = bands * 3
            elif len(bands) == 2:
                bands.append(bands[0])

            rgb = np.stack(bands, axis=2)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if scale < 1.0:
                bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            return bgr, scale

    except ImportError:
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Cannot read: {path}")
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.dtype != np.uint8:
            arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        h, w = arr.shape[:2]
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            nh, nw = int(h * scale), int(w * scale)
            arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        return arr, scale


def _write_geotiff_label(path: str, label_map: np.ndarray, ref_path: str):
    """
    Write single-band uint8 class-ID GeoTIFF preserving CRS/transform.
    FIX: rasterio ImportError now warns and writes a non-georeferenced PNG
         instead of silently writing a broken .tif via cv2.
    """
    try:
        import rasterio
        with rasterio.open(ref_path) as ref:
            transform = ref.transform
            crs = ref.crs
            h0, w0 = ref.height, ref.width

        lh, lw = label_map.shape
        if lh != h0 or lw != w0:
            label_map = cv2.resize(
                label_map, (w0, h0), interpolation=cv2.INTER_NEAREST
            )

        with rasterio.open(
            path, "w", driver="GTiff",
            height=label_map.shape[0], width=label_map.shape[1],
            count=1, dtype=np.uint8,
            crs=crs, transform=transform, compress="lzw",
        ) as dst:
            dst.write(label_map, 1)

    except ImportError:
        # FIX: write to a clearly named PNG so the caller knows it's non-georeferenced
        fallback_path = str(path).replace(".tif", "_nongeo.png")
        cv2.imwrite(fallback_path, label_map)
        warnings.warn(
            f"rasterio not available — label map saved WITHOUT georeference to: {fallback_path}. "
            "Install rasterio for georeferenced GeoTIFF output."
        )


def _tile_segment(
    model,
    processor,
    bgr: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
    progress_cb: Callable[[float, str], None] = lambda p, m: None,
    progress_start: float = 20,
    progress_end: float = 80,
) -> np.ndarray:
    """
    Run SegFormer tile-by-tile and stitch results into a full label map.
    Uses soft voting (logit accumulation) across overlapping tiles.
    """
    import torch

    H, W = bgr.shape[:2]
    num_classes = 8

    logit_acc = np.zeros((num_classes, H, W), dtype=np.float32)
    count_acc = np.zeros((H, W), dtype=np.float32)

    ys = list(range(0, H - tile_size + 1, tile_size - overlap))
    if not ys or ys[-1] + tile_size < H:
        ys.append(max(0, H - tile_size))
    xs = list(range(0, W - tile_size + 1, tile_size - overlap))
    if not xs or xs[-1] + tile_size < W:
        xs.append(max(0, W - tile_size))
    ys = sorted(set(ys))
    xs = sorted(set(xs))

    total = len(ys) * len(xs)
    done  = 0

    for ty in ys:
        for tx in xs:
            ty2 = min(ty + tile_size, H)
            tx2 = min(tx + tile_size, W)
            tile_bgr = bgr[ty:ty2, tx:tx2]
            tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)

            inputs = processor(images=tile_rgb, return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs)

            logits = outputs.logits
            th, tw = ty2 - ty, tx2 - tx
            logits_up = torch.nn.functional.interpolate(
                logits, size=(th, tw), mode="bilinear", align_corners=False
            )
            logits_np = logits_up.squeeze(0).numpy()

            logit_acc[:, ty:ty2, tx:tx2] += logits_np
            count_acc[ty:ty2, tx:tx2]    += 1.0

            done += 1
            pct = progress_start + (done / total) * (progress_end - progress_start)
            progress_cb(pct, f"Segmenting: tile {done}/{total}")

    count_acc = np.maximum(count_acc, 1.0)
    logit_acc /= count_acc[np.newaxis, :, :]
    label_map = logit_acc.argmax(axis=0).astype(np.uint8)
    return label_map


class SegFormerService:

    def run(
        self,
        orthophoto_path: str,
        output_dir: str,
        progress_cb: Callable[[float, str], None],
        tile_size: int = 512,
        blend_alpha: float = 0.55,
    ) -> dict:
        """
        Run SegFormer-b2 semantic segmentation on orthophoto.
        Returns dict of output paths + per-class area stats.
        """
        try:
            from transformers import (
                SegformerForSemanticSegmentation,
                SegformerImageProcessor,
            )
        except ImportError:
            raise ImportError(
                "transformers not installed. Run: pip install transformers torch"
            )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        progress_cb(2, "Loading SegFormer-b2 model (first run downloads ~85 MB)…")
        MODEL_ID = "wu-pr-gw/segformer-b2-finetuned-with-LoveDA"
        processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
        model     = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
        model.eval()

        # Sanity-check: print the checkpoint's own id2label so you can verify
        # class order matches LOVEDA_NAMES above. If colours look wrong after
        # inference, use model.config.id2label as the ground truth and update
        # LOVEDA_NAMES + _get_palette_bgr() to match.
        print("[SegFormer] model.config.id2label:", model.config.id2label)

        progress_cb(10, "Model loaded — reading orthophoto…")

        bgr, scale = _read_ortho_rgb(orthophoto_path, max_dim=2048)
        H, W = bgr.shape[:2]
        progress_cb(15, f"Image ready: {W}×{H}px — running tile segmentation…")

        label_map = _tile_segment(
            model, processor, bgr,
            tile_size=tile_size,
            overlap=64,
            progress_cb=progress_cb,
            progress_start=20,
            progress_end=82,
        )

        progress_cb(83, "Building colour segmentation map…")
        palette = _get_palette_bgr()

        seg_colour = palette[label_map]
        overlay    = cv2.addWeighted(bgr, 1.0 - blend_alpha, seg_colour, blend_alpha, 0)

        progress_cb(87, "Computing per-class area statistics…")
        total_pixels = H * W
        unique, counts = np.unique(label_map, return_counts=True)
        stats = {}
        for cls_id, count in zip(unique.tolist(), counts.tolist()):
            name      = LOVEDA_NAMES.get(cls_id, f"Class {cls_id}")
            pct       = round(count / total_pixels * 100, 3)
            is_aerial = cls_id in AERIAL_RELEVANT
            stats[name] = {
                "class_id":        cls_id,
                "pixel_count":     count,
                "area_pct":        pct,
                "aerial_relevant": is_aerial,
            }

        stats = dict(sorted(stats.items(), key=lambda x: -x[1]["area_pct"]))

        progress_cb(90, "Saving overlay JPEG…")
        overlay_jpg = str(out_dir / "seg_overlay.jpg")
        cv2.imwrite(overlay_jpg, overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])

        progress_cb(92, "Saving pure segmentation map…")
        map_jpg = str(out_dir / "seg_map.jpg")
        cv2.imwrite(map_jpg, seg_colour, [cv2.IMWRITE_JPEG_QUALITY, 92])

        progress_cb(94, "Saving labelled GeoTIFF…")
        tif_path = str(out_dir / "seg_labelled.tif")
        _write_geotiff_label(tif_path, label_map, orthophoto_path)

        progress_cb(97, "Saving statistics…")
        stats_path = str(out_dir / "seg_stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        n_classes = len(unique)
        progress_cb(100, f"Segmentation complete — {n_classes} classes identified")

        return {
            "seg_overlay":    overlay_jpg,
            "seg_map":        map_jpg,
            "seg_labelled":   tif_path,
            "seg_stats":      stats_path,
            "seg_stats_data": stats,
            "n_classes":      n_classes,
        }