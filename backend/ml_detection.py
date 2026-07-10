"""
backend/ml_detection.py
───────────────────────
Object detection on drone orthomosaics using trained YOLOv11x ONNX model.
4 classes: tree (0), building (1), vehicle (2), water (3)

Strategy:
  - ONNX Runtime inference (no PyTorch dependency at runtime)
  - SAHI-style tiling with 20% overlap
  - Weighted Boxes Fusion (WBF) for cross-tile deduplication
  - Outputs:
      det_annotated.tif   – RGB GeoTIFF with bounding boxes drawn
      det_annotated.jpg   – JPEG preview
      det_results.json    – all detections {class, confidence, bbox_px}
      det_stats.json      – per-class count + confidence stats
      det_results.csv     – flat CSV export
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

# ── Class definitions ─────────────────────────────────────────────────────────
CLASS_NAMES  = {0: "tree", 1: "building", 2: "vehicle", 3: "water"}
CLASS_COLORS = {
    0: (34,  139, 34 ),   # tree     — forest green  (BGR)
    1: (255, 140, 0  ),   # building — orange
    2: (0,   180, 255),   # vehicle  — sky blue
    3: (255, 50,  50 ),   # water    — red-blue
}
CLASS_CONF_OVERRIDE = {
    0: 0.30,   # tree     — dense canopy can be ambiguous
    1: 0.35,   # building — generally clear from above
    2: 0.35,   # vehicle  — nadir view is reliable
    3: 0.30,   # water    — color/texture varies
}

MIN_BOX_AREA_PX  = 400    # 20×20 px minimum
MAX_ASPECT_RATIO = 8.0    # reject thin slivers

# ── Model path ────────────────────────────────────────────────────────────────
# Place best.onnx in the project root (same dir as run.py)
_DEFAULT_MODEL = str(Path(__file__).resolve().parent.parent / "best.onnx")


def _read_ortho_rgb(path: str, max_dim: int = 4096) -> tuple[np.ndarray, float]:
    """Read orthophoto → uint8 BGR, downsampled if needed. Returns (bgr, scale)."""
    try:
        import rasterio
        with rasterio.open(path) as src:
            data  = src.read()
            h, w  = data.shape[1], data.shape[2]
            scale = min(1.0, max_dim / max(h, w))
            bands = []
            for b in range(min(3, data.shape[0])):
                band = data[b].astype(np.float32)
                nd   = src.nodata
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
                nh, nw = int(h * scale), int(w * scale)
                bgr    = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            return bgr, scale
    except ImportError:
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Cannot read: {path}")
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.dtype != np.uint8:
            arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        h, w  = arr.shape[:2]
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            nh, nw = int(h * scale), int(w * scale)
            arr    = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        return arr, scale


def _write_geotiff_rgb(path: str, bgr: np.ndarray, ref_path: str):
    """Write BGR array as 3-band RGB GeoTIFF preserving CRS/transform."""
    try:
        import rasterio
        with rasterio.open(ref_path) as ref:
            transform = ref.transform
            crs       = ref.crs
            h0, w0    = ref.height, ref.width
        rh, rw = bgr.shape[:2]
        if rh != h0 or rw != w0:
            bgr = cv2.resize(bgr, (w0, h0), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with rasterio.open(
            path, "w", driver="GTiff",
            height=rgb.shape[0], width=rgb.shape[1],
            count=3, dtype=np.uint8,
            crs=crs, transform=transform, compress="lzw",
        ) as dst:
            dst.write(rgb[:, :, 0], 1)
            dst.write(rgb[:, :, 1], 2)
            dst.write(rgb[:, :, 2], 3)
    except ImportError:
        cv2.imwrite(path, bgr)


def _preprocess_tile(tile: np.ndarray, input_size: int = 832) -> np.ndarray:
    """Resize tile → letterbox → normalize → NCHW float32."""
    h, w  = tile.shape[:2]
    scale = input_size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(tile, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas  = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    rgb     = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[np.newaxis], scale, nh, nw


def _decode_outputs(
    outputs: list,
    scale_tile: float,
    nw: int,
    nh: int,
    tx: int,
    ty: int,
    img_scale: float,
    conf_threshold: float,
) -> list[dict]:
    """
    Decode YOLOv11x ONNX output → list of detections in full-image pixel coords.
    Output shape: [1, 4+num_classes, num_anchors] (ultralytics export format).
    """
    pred = outputs[0]  # shape [1, 8, num_anchors] for 4 classes
    if pred.ndim == 3:
        pred = pred[0]  # → [8, num_anchors]
    pred = pred.T       # → [num_anchors, 8]

    detections = []
    for row in pred:
        cx, cy, bw, bh = row[0], row[1], row[2], row[3]
        class_scores   = row[4:]
        cls_id         = int(np.argmax(class_scores))
        conf           = float(class_scores[cls_id])

        min_conf = CLASS_CONF_OVERRIDE.get(cls_id, conf_threshold)
        if conf < min_conf:
            continue

        # Convert from model input coords → tile pixel coords
        x1t = (cx - bw / 2) / scale_tile
        y1t = (cy - bh / 2) / scale_tile
        x2t = (cx + bw / 2) / scale_tile
        y2t = (cy + bh / 2) / scale_tile

        # Clamp to valid tile region
        x1t = max(0, min(x1t, nw / scale_tile))
        y1t = max(0, min(y1t, nh / scale_tile))
        x2t = max(0, min(x2t, nw / scale_tile))
        y2t = max(0, min(y2t, nh / scale_tile))

        # Offset to full-image coords
        x1g = round((x1t + tx) / img_scale)
        y1g = round((y1t + ty) / img_scale)
        x2g = round((x2t + tx) / img_scale)
        y2g = round((y2t + ty) / img_scale)

        bbox = [x1g, y1g, x2g, y2g]

        bw_px = x2g - x1g
        bh_px = y2g - y1g
        if bw_px * bh_px < MIN_BOX_AREA_PX:
            continue
        aspect = max(bw_px, bh_px) / (min(bw_px, bh_px) + 1e-6)
        if aspect > MAX_ASPECT_RATIO:
            continue

        detections.append({
            "class_id":   cls_id,
            "class_name": CLASS_NAMES.get(cls_id, str(cls_id)),
            "confidence": round(conf, 4),
            "bbox_px":    bbox,
            "color_bgr":  CLASS_COLORS.get(cls_id, (0, 255, 0)),
        })

    return detections


def _wbf(
    detections: list[dict],
    img_w: int,
    img_h: int,
    iou_thresh: float = 0.5,
) -> list[dict]:
    """
    Weighted Boxes Fusion — merges overlapping predictions from tile overlap zones.
    Groups by class_id, then fuses boxes weighted by confidence.
    """
    if not detections:
        return []

    by_class: dict[int, list[dict]] = {}
    for d in detections:
        by_class.setdefault(d["class_id"], []).append(d)

    result = []
    for cls_id, dets in by_class.items():
        dets = sorted(dets, key=lambda x: -x["confidence"])
        used = [False] * len(dets)

        for i, d in enumerate(dets):
            if used[i]:
                continue
            cluster = [d]
            used[i] = True
            x1i, y1i, x2i, y2i = d["bbox_px"]

            for j, d2 in enumerate(dets[i + 1:], start=i + 1):
                if used[j]:
                    continue
                x1j, y1j, x2j, y2j = d2["bbox_px"]
                ix1 = max(x1i, x1j); iy1 = max(y1i, y1j)
                ix2 = min(x2i, x2j); iy2 = min(y2i, y2j)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                a1    = (x2i - x1i) * (y2i - y1i)
                a2    = (x2j - x1j) * (y2j - y1j)
                union = a1 + a2 - inter
                iou   = inter / union if union > 0 else 0.0
                if iou >= iou_thresh:
                    cluster.append(d2)
                    used[j] = True

            # Weighted average
            total_conf = sum(c["confidence"] for c in cluster)
            wx1 = sum(c["bbox_px"][0] * c["confidence"] for c in cluster) / total_conf
            wy1 = sum(c["bbox_px"][1] * c["confidence"] for c in cluster) / total_conf
            wx2 = sum(c["bbox_px"][2] * c["confidence"] for c in cluster) / total_conf
            wy2 = sum(c["bbox_px"][3] * c["confidence"] for c in cluster) / total_conf
            avg_conf = total_conf / len(cluster)

            result.append({
                "class_id":   cls_id,
                "class_name": CLASS_NAMES.get(cls_id, str(cls_id)),
                "confidence": round(avg_conf, 4),
                "bbox_px":    [round(wx1), round(wy1), round(wx2), round(wy2)],
                "color_bgr":  CLASS_COLORS.get(cls_id, (0, 255, 0)),
            })

    return result


def _draw_detections(bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox_px"]]
        color           = det.get("color_bgr", (0, 255, 0))
        label           = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(y1 - 4, th + 4)
        cv2.rectangle(out, (x1, ly - th - 4), (x1 + tw + 4, ly), color, -1)
        cv2.putText(out, label, (x1 + 2, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def _compute_stats(detections: list[dict]) -> dict:
    stats: dict[str, dict] = {}
    for det in detections:
        name = det["class_name"]
        if name not in stats:
            stats[name] = {"count": 0, "confidences": [], "class_id": det["class_id"]}
        stats[name]["count"] += 1
        stats[name]["confidences"].append(det["confidence"])
    result = {}
    for name, s in sorted(stats.items(), key=lambda x: -x[1]["count"]):
        confs = s["confidences"]
        result[name] = {
            "class_id":       s["class_id"],
            "count":          s["count"],
            "avg_confidence": round(sum(confs) / len(confs), 3),
            "max_confidence": round(max(confs), 3),
        }
    return result


class MLDetectionService:

    def run(
        self,
        orthophoto_path: str,
        output_dir: str,
        progress_cb: Callable[[float, str], None],
        conf_threshold: float = 0.25,
        tile_size: int        = 832,
        tile_overlap: int     = 166,   # ~20% of 832
        model_path: str       = _DEFAULT_MODEL,
    ) -> dict:
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime not installed. Run: pip install onnxruntime")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        progress_cb(3, "Loading YOLOv11x ONNX model…")
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"ONNX model not found at: {model_path}\n"
                "Place best.onnx in the project root directory."
            )
        sess = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        input_name = sess.get_inputs()[0].name

        progress_cb(10, "Reading orthophoto…")
        bgr, img_scale = _read_ortho_rgb(orthophoto_path, max_dim=4096)
        H, W = bgr.shape[:2]
        progress_cb(15, f"Image ready: {W}×{H}px — tiling for inference…")

        # Build tile grid with overlap
        ys = list(range(0, max(1, H - tile_size + 1), tile_size - tile_overlap))
        if not ys or ys[-1] + tile_size < H:
            ys.append(max(0, H - tile_size))
        xs = list(range(0, max(1, W - tile_size + 1), tile_size - tile_overlap))
        if not xs or xs[-1] + tile_size < W:
            xs.append(max(0, W - tile_size))
        ys = sorted(set(ys))
        xs = sorted(set(xs))

        total_tiles    = len(ys) * len(xs)
        detections_raw = []
        done           = 0

        for ty in ys:
            for tx in xs:
                ty2  = min(ty + tile_size, H)
                tx2  = min(tx + tile_size, W)
                tile = bgr[ty:ty2, tx:tx2]

                inp, scale_tile, nh, nw = _preprocess_tile(tile, input_size=832)
                outputs = sess.run(None, {input_name: inp})

                dets = _decode_outputs(
                    outputs, scale_tile, nw, nh,
                    tx, ty, img_scale, conf_threshold,
                )
                detections_raw.extend(dets)

                done += 1
                pct   = 15 + int(done / total_tiles * 65)
                progress_cb(pct, f"Tile {done}/{total_tiles} — {len(detections_raw)} raw detections")

        progress_cb(82, f"Running WBF on {len(detections_raw)} raw detections…")
        detections = _wbf(detections_raw, W, H, iou_thresh=0.5)
        progress_cb(85, f"WBF complete — {len(detections)} final detections")

        progress_cb(87, "Drawing bounding boxes…")
        annotated = _draw_detections(bgr, detections)

        progress_cb(90, "Saving outputs…")
        tif_path = str(out_dir / "det_annotated.tif")
        _write_geotiff_rgb(tif_path, annotated, orthophoto_path)

        jpg_path = str(out_dir / "det_annotated.jpg")
        cv2.imwrite(jpg_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # JSON results
        det_json = [
            {"class_id": d["class_id"], "class_name": d["class_name"],
             "confidence": d["confidence"], "bbox_px": d["bbox_px"]}
            for d in detections
        ]
        results_path = str(out_dir / "det_results.json")
        with open(results_path, "w") as f:
            json.dump({
                "total_detections": len(det_json),
                "image_size":       [W, H],
                "conf_threshold":   conf_threshold,
                "classes":          list(CLASS_NAMES.values()),
                "detections":       det_json,
            }, f, indent=2)

        # Stats JSON
        stats      = _compute_stats(detections)
        stats_path = str(out_dir / "det_stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        # CSV export
        csv_path = str(out_dir / "det_results.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"])
            for d in detections:
                w.writerow([
                    d["class_id"], d["class_name"], d["confidence"],
                    *d["bbox_px"]
                ])

        progress_cb(100, f"Detection complete — {len(detections)} objects found")

        return {
            "det_annotated":     tif_path,
            "det_annotated_jpg": jpg_path,
            "det_results":       results_path,
            "det_stats":         stats_path,
            "det_results_csv":   csv_path,
            "det_stats_data":    stats,
            "det_count":         len(detections),
        }