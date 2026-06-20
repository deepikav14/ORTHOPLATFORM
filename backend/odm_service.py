"""
backend/odm_service.py
Wraps PyODM to submit images to an OpenDroneMap NodeODM instance,
poll live progress, download outputs, and organise them for the API.

Requires a running NodeODM Docker container:
    docker run -ti -p 3000:3000 opendronemap/nodeodm
"""

import logging
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── ODM Node connection ────────────────────────────────────────────────────────
ODM_HOST = os.getenv("ODM_HOST", "localhost")
ODM_PORT = int(os.getenv("ODM_PORT", "3000"))

# ── Stage label & approximate progress mapping ────────────────────────────────
# Keys come from ODM's internal stage names that appear in running_progress.
STAGE_MAP: dict[str, tuple[str, int]] = {
    "dataset":            ("Loading Dataset",                   5),
    "split":              ("Splitting Dataset",                  7),
    "merge":              ("Merging Sub-models",                 9),
    "opensfm":            ("Feature Extraction & SfM",          28),
    "openmvs":            ("Dense Point Cloud (MVS)",           55),
    "odm_filterpoints":   ("Filtering Point Cloud",             62),
    "odm_meshing":        ("Mesh Generation",                   70),
    "mvs_texturing":      ("Texturing Mesh",                    77),
    "odm_georeferencing": ("Georeferencing",                    84),
    "odm_dem":            ("DEM Generation (DSM / DTM)",        90),
    "odm_orthophoto":     ("Orthophoto Generation",             95),
    "odm_report":         ("Generating Report",                  98),
}

# Global cancel flags: session_id → bool
_cancel_flags: dict[str, bool] = {}


# ─────────────────────────────────────────────────────────────────────────────
# SERVICE CLASS
# ─────────────────────────────────────────────────────────────────────────────

class ODMService:
    """Manages communication with a NodeODM instance via PyODM."""

    def __init__(self):
        self._node = None

    # ── Node connection ───────────────────────────────────────────────────────

    def _node_conn(self):
        """Return (or create) the PyODM Node connection."""
        from pyodm import Node
        if self._node is None:
            self._node = Node(ODM_HOST, ODM_PORT)
        return self._node

    def cancel_odm_task(self, odm_task_uuid: str):
        """Ask NodeODM to cancel a running task."""
        try:
            node = self._node_conn()
            task = node.get_task(odm_task_uuid)
            task.cancel()
            logger.info(f"ODM task {odm_task_uuid} cancellation sent")
        except Exception as exc:
            logger.warning(f"cancel_odm_task: {exc}")

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def process_images(
        self,
        session_id: str,
        image_files: list,
        output_dir: str,
        tasks: dict,
    ):
        """
        Full ODM photogrammetry pipeline:
            Upload → Feature Extract → SfM → MVS → Mesh → Georeference
            → DSM/DTM → Orthophoto → Download → Organise → Preview

        Runs in a FastAPI BackgroundTask (dedicated thread).
        Updates `tasks[session_id]` in-place so the /status endpoint
        can reflect live progress.
        """
        _cancel_flags[session_id] = False
        out_path = Path(output_dir)

        def _update(stage: str, progress: int, status: str = "processing"):
            tasks[session_id].update(stage=stage, progress=progress, status=status)

        try:
            # ── 1. Connect to ODM node ────────────────────────────────────────
            _update("Connecting to ODM Node …", 2)

            try:
                node = self._node_conn()
                info = node.info()
                logger.info(
                    f"ODM node connected — version={info.version}, "
                    f"max_images={info.max_images}"
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot reach NodeODM at {ODM_HOST}:{ODM_PORT}. "
                    f"Start it with:  docker run -ti -p 3000:3000 opendronemap/nodeodm\n"
                    f"Original error: {exc}"
                )

            # ── 2. Submit task (uploads all images) ───────────────────────────
            _update("Uploading Images to ODM Node …", 5)

            options = {
                "orthophoto-resolution": 5,
                "dsm":                   True,
                "dtm":                   True,
                "pc-quality":            "medium",
                "feature-quality":       "high",
                "matcher-neighbors":     8,
                "auto-boundary":         True,
                "use-3dmesh":            True,
                "mesh-size":             200000,
                "min-num-features":      8000,
                "texturing-data-term":   "area",
                "cog-geotiff":           True,
            }

            task = node.create_task(
                image_files,
                options,
                name=f"ortho_{session_id[:8]}",
            )
            tasks[session_id]["odm_task_id"] = task.uuid
            logger.info(f"ODM task created: {task.uuid}")

            _update("Processing started on ODM Node", 10)

            # ── 3. Poll for completion ────────────────────────────────────────
            from pyodm.types import TaskStatus

            while True:
                # User-requested cancellation
                if _cancel_flags.get(session_id):
                    task.cancel()
                    _update("Canceled by user", 0, "canceled")
                    return

                try:
                    info = task.info()
                except Exception as exc:
                    logger.warning(f"Poll error: {exc}")
                    time.sleep(5)
                    continue

                odm_status   = info.status
                odm_progress = float(info.progress or 0.0)

                # ── Map ODM stage → human-readable label ──────────────────────
                stage_label = self._get_stage_label(info, odm_progress)

                if odm_status == TaskStatus.RUNNING:
                    mapped = max(10, min(88, int(odm_progress)))
                    _update(stage_label, mapped)

                elif odm_status == TaskStatus.COMPLETED:
                    _update("Downloading Results …", 90)
                    break

                elif odm_status == TaskStatus.FAILED:
                    err = info.last_error or "Unknown ODM error"
                    logger.error(f"ODM task failed: {err}")
                    tasks[session_id].update(
                        status="failed",
                        stage=f"ODM Failed: {err}",
                        error=err,
                    )
                    return

                elif odm_status == TaskStatus.CANCELED:
                    tasks[session_id].update(
                        status="canceled",
                        stage="Task canceled on ODM Node",
                    )
                    return

                elif odm_status == TaskStatus.QUEUED:
                    _update("Queued on ODM Node — waiting for worker …", 8)

                time.sleep(3)

            # ── 4. Download result archive ────────────────────────────────────
            # NodeODM's download_zip() may write to a *directory* named after
            # the path we supply (e.g. results.zip/ containing <uuid>.zip)
            # instead of writing a single file.  We hand it a dedicated
            # download_dir and then search for the actual .zip inside it.
            download_dir = out_path / "download"
            download_dir.mkdir(exist_ok=True)

            _update("Downloading result archive …", 91)
            task.download_zip(str(download_dir))
            logger.info(f"download_dir contents: {list(download_dir.rglob('*'))}")

            # ── 5. Locate the actual zip and extract ──────────────────────────
            _update("Extracting output files …", 93)
            raw_dir = out_path / "raw"
            raw_dir.mkdir(exist_ok=True)

            zip_files = list(download_dir.rglob("*.zip"))
            if not zip_files:
                raise RuntimeError(
                    "ODM completed but no ZIP file was found in the download directory. "
                    f"Contents: {list(download_dir.rglob('*'))}"
                )

            actual_zip = zip_files[0]
            logger.info(f"Extracting {actual_zip}  ({actual_zip.stat().st_size / 1e6:.1f} MB)")

            with zipfile.ZipFile(str(actual_zip), "r") as zf:
                zf.extractall(str(raw_dir))

            try:
                shutil.rmtree(str(download_dir))
            except Exception as exc:
                logger.warning(f"Could not remove download_dir: {exc}")

            # ── 6. Organise key outputs ───────────────────────────────────────
            _update("Organising output files …", 95)

            # Debug: log every file extracted so path issues are visible
            for p in raw_dir.rglob("*"):
                if p.is_file():
                    logger.info(f"RAW FILE: {p.relative_to(raw_dir)}")

            self._organise_outputs(raw_dir, out_path)

            # ── 7. Generate preview ───────────────────────────────────────────
            _update("Generating preview …", 98)
            self._generate_preview(out_path)

            _update("Completed", 100, "completed")
            logger.info(f"Session {session_id} completed successfully")

        except Exception as exc:
            logger.error(f"Session {session_id} failed: {exc}", exc_info=True)
            tasks[session_id].update(
                status="failed",
                stage=f"Error: {exc}",
                error=str(exc),
            )
        finally:
            _cancel_flags.pop(session_id, None)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_stage_label(self, info, odm_progress: float) -> str:
        """
        Derive a human-readable stage string from the ODM TaskInfo.
        running_progress is a dict like:
          { "opensfm": {"progress": 45}, "odm_orthophoto": {"progress": 0} }
        """
        try:
            rp = info.running_progress  # may be None or dict
            if rp and isinstance(rp, dict):
                for key, (label, _) in STAGE_MAP.items():
                    if key in rp:
                        sub = rp[key]
                        sub_pct = (
                            sub.get("progress", 0)
                            if isinstance(sub, dict)
                            else 0
                        )
                        return f"{label} ({sub_pct:.0f}%)"
        except Exception:
            pass
        # Fallback: use overall progress
        return f"Processing … {odm_progress:.0f}%"

    # ── Output organisation ───────────────────────────────────────────────────

    def _find_first(self, directory: Path, *patterns: str) -> Optional[Path]:
        """Return the first file found matching any of the glob patterns."""
        for pattern in patterns:
            hits = list(directory.rglob(pattern))
            if hits:
                return hits[0]
        return None

    def _organise_outputs(self, raw_dir: Path, out_dir: Path):
        """
        Copy the key ODM output files from the extracted archive into the
        flat output directory used by the API.
        """
        copy_jobs = [
            # Orthophoto — may sit under odm_orthophoto/ or a dated sub-folder
            (
                ("odm_orthophoto.tif",),
                "orthophoto.tif",
            ),
            # DSM/DTM — may sit under odm_dem/ or a dated sub-folder
            (
                ("dsm.tif",),
                "dsm.tif",
            ),
            (
                ("dtm.tif",),
                "dtm.tif",
            ),
            # Point cloud (LAZ preferred; georeferenced PLY as fallback)
            (
                ("odm_georeferenced_model.laz", "*/odm_georeferenced_model.laz",
                 "odm_georeferenced_model.ply", "*/odm_georeferenced_model.ply"),
                "pointcloud.laz",
            ),
            # Unfiltered PLY (useful fallback when LAZ is absent)
            (
                ("point_cloud.ply", "*/point_cloud.ply",
                 "odm_filterpoints.ply", "*/odm_filterpoints.ply"),
                "pointcloud.ply",
            ),
        ]

        for patterns, dest_name in copy_jobs:
            src = self._find_first(raw_dir, *patterns)
            if src:
                dest = out_dir / dest_name
                try:
                    shutil.copy2(str(src), str(dest))
                    logger.info(f"Copied  {src.name}  →  {dest_name}")
                except Exception as exc:
                    logger.warning(f"Could not copy {src}: {exc}")
            else:
                logger.debug(f"Not found in archive: {patterns}")

    # ── Preview generation ────────────────────────────────────────────────────

    def _generate_preview(self, out_dir: Path, max_px: int = 1024):
        """
        Read the orthophoto.tif, downsample it, apply a 2-98 percentile
        stretch, and save as preview.jpg for the frontend.
        """
        import cv2
        import rasterio
        from rasterio.enums import Resampling

        ortho = out_dir / "orthophoto.tif"
        if not ortho.exists():
            logger.warning("orthophoto.tif not found — skipping preview")
            return

        try:
            with rasterio.open(str(ortho)) as src:
                scale  = max(1, max(src.width, src.height) // max_px)
                out_h  = max(1, src.height // scale)
                out_w  = max(1, src.width  // scale)
                nodata = src.nodata

                if src.count >= 3:
                    bands = src.read(
                        [1, 2, 3],
                        out_shape=(3, out_h, out_w),
                        resampling=Resampling.lanczos,
                    )
                    img = np.transpose(bands, (1, 2, 0)).astype(np.float32)
                    mask = (
                        np.any(img == nodata, axis=2)
                        if nodata is not None
                        else np.zeros((out_h, out_w), bool)
                    )
                    valid = img[~mask]
                    if valid.size:
                        lo, hi = np.percentile(valid, [2, 98])
                        img = np.clip((img - lo) / max(hi - lo, 1) * 255, 0, 255)
                    img[mask] = 0
                    img_bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)

                else:
                    band = src.read(
                        1,
                        out_shape=(out_h, out_w),
                        resampling=Resampling.lanczos,
                    ).astype(np.float32)
                    nd = nodata if nodata is not None else 0
                    valid = band[band != nd]
                    if valid.size:
                        lo, hi = np.percentile(valid, [2, 98])
                        band = np.clip((band - lo) / max(hi - lo, 1) * 255, 0, 255)
                    img_bgr = cv2.cvtColor(band.astype(np.uint8), cv2.COLOR_GRAY2BGR)

            dest = out_dir / "preview.jpg"
            cv2.imwrite(str(dest), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            logger.info(f"Preview written → {dest}")

        except Exception as exc:
            logger.error(f"Preview generation error: {exc}", exc_info=True)