"""
backend/enhance.py
Post-processing tools applied to the orthophoto GeoTIFF after ODM completes.

Operations
----------
sharpen   → LAB CLAHE + Mild Unsharp Mask   → sharpened.tif
grayscale → Luminance-weighted conversion    → grayscale.tif
heatmap   → False-colour colourmap           → heatmap.tif
"""

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_CV_CMAPS: dict[str, int] = {
    "JET":     cv2.COLORMAP_JET,
    "HOT":     cv2.COLORMAP_HOT,
    "VIRIDIS": cv2.COLORMAP_VIRIDIS,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "PLASMA":  cv2.COLORMAP_PLASMA,
    "MAGMA":   cv2.COLORMAP_MAGMA,
    "COOL":    cv2.COLORMAP_COOL,
    "SPRING":  cv2.COLORMAP_SPRING,
    "SUMMER":  cv2.COLORMAP_SUMMER,
    "AUTUMN":  cv2.COLORMAP_AUTUMN,
    "WINTER":  cv2.COLORMAP_WINTER,
    "RAINBOW": cv2.COLORMAP_RAINBOW,
}


def _read(path: str):
    import rasterio
    with rasterio.open(path) as src:
        data   = src.read()
        meta   = src.meta.copy()
        nodata = src.nodata
        count  = src.count
    return data, meta, nodata, count


def _write(path: str, data: np.ndarray, meta: dict):
    import rasterio
    n = data.shape[0] if data.ndim == 3 else 1
    m = {**meta, "count": n, "dtype": str(data.dtype)}
    with rasterio.open(path, "w", **m) as dst:
        if data.ndim == 3:
            dst.write(data)
        else:
            dst.write(data, 1)


def _stretch_uint8(band: np.ndarray, nodata_val) -> np.ndarray:
    nd    = nodata_val if nodata_val is not None else 0
    mask  = band != nd
    valid = band[mask]
    if valid.size == 0:
        return band.astype(np.uint8)
    lo, hi = np.percentile(valid, [2, 98])
    out = np.clip((band - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    out[~mask] = 0
    return out


def generate_preview(tif_path: str, preview_path: str, max_px: int = 1024):
    import rasterio
    from rasterio.enums import Resampling

    try:
        with rasterio.open(tif_path) as src:
            scale = max(1, max(src.width, src.height) // max_px)
            oh    = max(1, src.height // scale)
            ow    = max(1, src.width  // scale)
            nd    = src.nodata

            if src.count >= 3:
                bands = src.read(
                    [1, 2, 3], out_shape=(3, oh, ow),
                    resampling=Resampling.lanczos,
                ).astype(np.float32)
                img  = np.transpose(bands, (1, 2, 0))
                mask = (
                    np.any(img == nd, axis=2)
                    if nd is not None
                    else np.zeros((oh, ow), bool)
                )
                valid = img[~mask]
                if valid.size:
                    lo, hi = np.percentile(valid, [2, 98])
                    img = np.clip((img - lo) / max(hi - lo, 1) * 255, 0, 255)
                img[mask] = 0
                out_bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
            else:
                band = src.read(
                    1, out_shape=(oh, ow), resampling=Resampling.lanczos,
                ).astype(np.float32)
                nd_v  = nd if nd is not None else 0
                valid = band[band != nd_v]
                if valid.size:
                    lo, hi = np.percentile(valid, [2, 98])
                    band = np.clip((band - lo) / max(hi - lo, 1) * 255, 0, 255)
                out_bgr = cv2.cvtColor(band.astype(np.uint8), cv2.COLOR_GRAY2BGR)

        cv2.imwrite(preview_path, out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        logger.info(f"Preview -> {preview_path}")

    except Exception as exc:
        logger.error(f"generate_preview({tif_path}): {exc}", exc_info=True)


class EnhanceService:

    def sharpen(self, inp: str, out: str) -> str:
        """
        Natural enhancement for ODM orthomosaics.
        Pipeline:
        1. 2-98 percentile stretch
        2. RGB -> LAB
        3. CLAHE on L channel
        4. Mild unsharp mask
        5. Restore original range
        """
        data, meta, nodata, count = _read(inp)

        if count < 3:
            logger.warning("Sharpen requires at least 3 bands.")
            return inp

        output = data.copy()
        rgb    = np.stack([data[0], data[1], data[2]], axis=-1)

        if nodata is not None:
            mask = np.any(rgb == nodata, axis=2)
        else:
            mask = np.zeros(rgb.shape[:2], dtype=bool)

        rgb_u8      = np.zeros_like(rgb, dtype=np.uint8)
        percentiles = []

        for c in range(3):
            band  = rgb[:, :, c].astype(np.float32)
            valid = band[~mask]
            if valid.size < 10:
                percentiles.append((0.0, 255.0))
                rgb_u8[:, :, c] = np.clip(band, 0, 255).astype(np.uint8)
                continue
            lo, hi = np.percentile(valid, [2, 98])
            if hi <= lo:
                hi = lo + 1.0
            percentiles.append((lo, hi))
            rgb_u8[:, :, c] = np.clip(
                (band - lo) / (hi - lo) * 255.0, 0, 255
            ).astype(np.uint8)

        rgb_u8[mask] = 0

        lab                       = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        lab       = cv2.merge((l_channel, a_channel, b_channel))
        enhanced  = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        blur  = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
        sharp = cv2.addWeighted(enhanced, 1.3, blur, -0.3, 0)
        sharp = np.clip(sharp, 0, 255).astype(np.uint8)
        sharp[mask] = 0

        for c in range(3):
            lo, hi = percentiles[c]
            if hi <= lo:
                continue
            restored = (sharp[:, :, c].astype(np.float32) / 255.0) * (hi - lo) + lo
            if nodata is not None:
                restored[mask] = nodata
            output[c] = restored.astype(data.dtype)

        for i in range(3, count):
            output[i] = data[i]

        _write(out, output, meta)
        prev = str(Path(out).with_suffix("")) + "_preview.jpg"
        generate_preview(out, prev)
        logger.info(f"sharpen -> {out}")
        return out

    def grayscale(self, inp: str, out: str) -> str:
        import rasterio
        data, meta, nodata, count = _read(inp)

        if count >= 3:
            gray = (
                0.2989 * data[0].astype(np.float32)
                + 0.5870 * data[1].astype(np.float32)
                + 0.1140 * data[2].astype(np.float32)
            ).astype(data.dtype)
        else:
            gray = data[0]

        meta_out = {**meta, "count": 1, "dtype": str(gray.dtype)}
        with rasterio.open(out, "w", **meta_out) as dst:
            dst.write(gray, 1)

        prev = str(Path(out).with_suffix("")) + "_preview.jpg"
        generate_preview(out, prev)
        logger.info(f"grayscale -> {out}")
        return out

    def heatmap(self, inp: str, out: str, colormap: str = "JET") -> str:
        import rasterio
        data, meta, nodata, count = _read(inp)
        nd = nodata if nodata is not None else 0

        if count >= 3:
            lum = (
                0.2989 * data[0].astype(np.float32)
                + 0.5870 * data[1].astype(np.float32)
                + 0.1140 * data[2].astype(np.float32)
            )
        else:
            lum = data[0].astype(np.float32)

        nd_mask = lum == nd
        lum_u8  = _stretch_uint8(lum, nd)

        cv_cmap = _CV_CMAPS.get(colormap.upper(), cv2.COLORMAP_JET)
        col_bgr = cv2.applyColorMap(lum_u8, cv_cmap)
        col_rgb = cv2.cvtColor(col_bgr, cv2.COLOR_BGR2RGB)
        col_rgb[nd_mask] = 0

        meta_out = {**meta, "count": 3, "dtype": "uint8", "nodata": None}
        with rasterio.open(out, "w", **meta_out) as dst:
            dst.write(col_rgb[:, :, 0], 1)
            dst.write(col_rgb[:, :, 1], 2)
            dst.write(col_rgb[:, :, 2], 3)

        prev = str(Path(out).with_suffix("")) + "_preview.jpg"
        generate_preview(out, prev)
        logger.info(f"heatmap [{colormap}] -> {out}")
        return out