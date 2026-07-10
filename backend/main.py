"""
backend/main.py
FastAPI server for the Orthomosaic Generation Platform.
Run with:  python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

import json
import logging
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Orthomosaic Generation Platform", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_BASE      = Path("temp")
UPLOAD_DIR = _BASE / "uploads"
OUTPUT_DIR = _BASE / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# { session_id: { status, stage, progress, files, output_dir, error, odm_task_id } }
tasks: dict = {}

# { session_id: { status, stage, progress, stats, error } }
det_tasks: dict = {}

# FIX: consistent key throughout — uses 'area_stats' not 'stats'
# { session_id: { status, stage, progress, area_stats, error } }
seg_tasks: dict = {}

_seg = None


def _seg_svc():
    global _seg
    if _seg is None:
        from backend.ml_segmentation import SegFormerService
        _seg = SegFormerService()
    return _seg


_odm     = None
_enhance = None


def _odm_svc():
    global _odm
    if _odm is None:
        from backend.odm_service import ODMService
        _odm = ODMService()
    return _odm


def _enhance_svc():
    global _enhance
    if _enhance is None:
        from backend.enhance import EnhanceService
        _enhance = EnhanceService()
    return _enhance


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _require_session(session_id: str):
    if session_id not in tasks:
        raise HTTPException(404, f"Session '{session_id}' not found")
    return tasks[session_id]


def _require_completed(session_id: str):
    task = _require_session(session_id)
    if task["status"] != "completed":
        raise HTTPException(400, f"Processing not completed (status={task['status']})")
    return task


def _require_seg(session_id: str):
    if session_id not in seg_tasks:
        raise HTTPException(404, "Segmentation not started")
    return seg_tasks[session_id]


def _ortho_path(session_id: str) -> Path:
    task = _require_completed(session_id)
    p    = Path(task["output_dir"]) / "orthophoto.tif"
    if not p.exists():
        raise HTTPException(404, "orthophoto.tif not found in output directory")
    return p


# ─────────────────────────────────────────────────────────────────────────────
# DETECTION BACKGROUND TASK
# ─────────────────────────────────────────────────────────────────────────────

def _run_detection_bg(session_id: str, conf: float, tile_size: int):
    try:
        from backend.ml_detection import MLDetectionService

        output_dir = tasks[session_id]["output_dir"]
        ortho      = str(Path(output_dir) / "orthophoto.tif")

        def _cb(pct: float, msg: str):
            det_tasks[session_id].update(progress=pct, stage=msg)

        svc    = MLDetectionService()
        result = svc.run(
            orthophoto_path=ortho,
            output_dir=output_dir,
            progress_cb=_cb,
            conf_threshold=conf,
            tile_size=tile_size,
        )

        det_tasks[session_id].update(
            status="completed",
            stage=f"Detection complete — {result['det_count']} objects found",
            progress=100,
            stats=result["det_stats_data"],
            error=None,
        )
        logger.info(f"Detection complete for session {session_id}: {result['det_count']} objects")

    except Exception as exc:
        logger.exception(f"Detection failed for session {session_id}")
        det_tasks[session_id].update(
            status="failed",
            stage=f"Detection error: {exc}",
            error=str(exc),
        )


# ─────────────────────────────────────────────────────────────────────────────
# SEGMENTATION BACKGROUND TASK
# ─────────────────────────────────────────────────────────────────────────────

def _run_segmentation_bg(session_id: str, tile_size: int, alpha: float):
    try:
        output_dir = tasks[session_id]["output_dir"]
        ortho      = str(Path(output_dir) / "orthophoto.tif")

        def _cb(pct: float, msg: str):
            seg_tasks[session_id].update(progress=pct, stage=msg)

        svc    = _seg_svc()
        result = svc.run(
            orthophoto_path=ortho,
            output_dir=output_dir,
            progress_cb=_cb,
            tile_size=tile_size,
            blend_alpha=alpha,
        )

        # FIX: use 'area_stats' key — was 'stats', mismatched with SegWorker
        seg_tasks[session_id].update(
            status="completed",
            progress=100,
            stage="Segmentation complete",
            area_stats=result["seg_stats_data"],
            error=None,
        )
        logger.info(f"Segmentation complete for session {session_id}: {result['n_classes']} classes")

    except Exception as exc:
        logger.exception(f"Segmentation failed for session {session_id}")
        seg_tasks[session_id].update(
            status="failed",
            stage=f"Segmentation error: {exc}",
            error=str(exc),
        )


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


# ── Upload ────────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_images(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "No files provided")

    session_id  = str(uuid.uuid4())
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True)

    saved: List[str] = []
    for uf in files:
        if not uf.filename:
            continue
        dest    = session_dir / uf.filename
        content = await uf.read()
        dest.write_bytes(content)
        saved.append(str(dest))

    if not saved:
        raise HTTPException(400, "All files were empty or had no filename")

    tasks[session_id] = {
        "status":     "uploaded",
        "stage":      "Images uploaded — ready to process",
        "progress":   0,
        "files":      saved,
        "file_count": len(saved),
        "output_dir": str(OUTPUT_DIR / session_id),
        "error":      None,
        "odm_task_id": None,
    }

    logger.info(f"Session {session_id}: uploaded {len(saved)} files")
    return {"session_id": session_id, "file_count": len(saved)}


# ── Process ───────────────────────────────────────────────────────────────────

@app.post("/process/{session_id}")
async def start_processing(session_id: str, background_tasks: BackgroundTasks):
    task = _require_session(session_id)

    if task["status"] == "processing":
        raise HTTPException(400, "Already processing")

    output_dir = Path(task["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks[session_id].update(
        status="processing",
        stage="Initialising ODM pipeline …",
        progress=1,
        error=None,
    )

    background_tasks.add_task(
        _odm_svc().process_images,
        session_id,
        task["files"],
        str(output_dir),
        tasks,
    )

    logger.info(f"Session {session_id}: processing started")
    return {"message": "Processing started", "session_id": session_id}


# ── Status ────────────────────────────────────────────────────────────────────

@app.get("/status/{session_id}")
async def get_status(session_id: str):
    task = _require_session(session_id)
    return {
        "status":     task.get("status"),
        "stage":      task.get("stage"),
        "progress":   task.get("progress", 0),
        "error":      task.get("error"),
        "file_count": task.get("file_count", 0),
    }


# ── Preview ───────────────────────────────────────────────────────────────────

@app.get("/preview/{session_id}")
async def get_preview(session_id: str):
    _require_session(session_id)
    p = Path(tasks[session_id]["output_dir"]) / "preview.jpg"
    if not p.exists():
        raise HTTPException(404, "Preview image not ready yet")
    return FileResponse(str(p), media_type="image/jpeg")


@app.get("/preview/{session_id}/{operation}")
async def get_operation_preview(session_id: str, operation: str):
    _require_session(session_id)

    _PREVIEW_FILES = {
        "sharpen":   "sharpened_preview.jpg",
        "grayscale": "grayscale_preview.jpg",
        "heatmap":   "heatmap_preview.jpg",
    }

    if operation not in _PREVIEW_FILES:
        raise HTTPException(400, f"Unknown operation '{operation}'")

    p = Path(tasks[session_id]["output_dir"]) / _PREVIEW_FILES[operation]
    if not p.exists():
        raise HTTPException(
            404,
            f"Preview for '{operation}' not ready — expected: {_PREVIEW_FILES[operation]}"
        )
    return FileResponse(str(p), media_type="image/jpeg")


# ── Enhancement ───────────────────────────────────────────────────────────────

@app.post("/enhance/{session_id}/sharpen")
async def enhance_sharpen(session_id: str):
    out_dir = Path(_require_completed(session_id)["output_dir"])
    _enhance_svc().sharpen(
        str(_ortho_path(session_id)),
        str(out_dir / "sharpened.tif"),
    )
    return {"status": "done", "file": "sharpened.tif"}


@app.post("/enhance/{session_id}/grayscale")
async def enhance_grayscale(session_id: str):
    out_dir = Path(_require_completed(session_id)["output_dir"])
    _enhance_svc().grayscale(
        str(_ortho_path(session_id)),
        str(out_dir / "grayscale.tif"),
    )
    return {"status": "done", "file": "grayscale.tif"}


@app.post("/enhance/{session_id}/heatmap")
async def enhance_heatmap(
    session_id: str,
    colormap: str = Query("JET", description="JET | HOT | VIRIDIS | INFERNO | PLASMA"),
):
    out_dir = Path(_require_completed(session_id)["output_dir"])
    _enhance_svc().heatmap(
        str(_ortho_path(session_id)),
        str(out_dir / "heatmap.tif"),
        colormap.upper(),
    )
    return {"status": "done", "file": "heatmap.tif", "colormap": colormap}


# ── File listing ──────────────────────────────────────────────────────────────

@app.get("/files/{session_id}")
async def list_files(session_id: str):
    _require_session(session_id)
    out_dir = Path(tasks[session_id]["output_dir"])

    # CHANGE 2: added det_results.csv to the file listing
    tiff_names = [
        "orthophoto.tif",
        "sharpened.tif",
        "grayscale.tif",
        "heatmap.tif",
        "dsm.tif",
        "dtm.tif",
        "det_annotated.tif",
        "det_results.csv",
        "seg_labelled.tif",
    ]

    result = []
    for name in tiff_names:
        p = out_dir / name
        if p.exists():
            size_bytes = p.stat().st_size
            result.append({
                "name":    name,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "bytes":   size_bytes,
            })

    return {"files": result}


# ── Download ──────────────────────────────────────────────────────────────────

# CHANGE 1: added det_results.json and det_results.csv to allowed downloads
_ALLOWED_DOWNLOADS = {
    "orthophoto.tif",
    "sharpened.tif",
    "grayscale.tif",
    "heatmap.tif",
    "dsm.tif",
    "dtm.tif",
    "preview.jpg",
    "pointcloud.laz",
    "det_annotated.tif",
    "det_results.json",
    "det_results.csv",
    "seg_overlay.jpg",
    "seg_map.jpg",
    "seg_labelled.tif",
    "seg_stats.json",
}


@app.get("/download/{session_id}/{filename}")
async def download_file(session_id: str, filename: str):
    _require_session(session_id)

    if filename not in _ALLOWED_DOWNLOADS:
        raise HTTPException(403, f"Download of '{filename}' is not permitted")

    p = Path(tasks[session_id]["output_dir"]) / filename
    if not p.exists():
        raise HTTPException(404, f"'{filename}' not found")

    return FileResponse(str(p), filename=filename)


# ── Cancel ────────────────────────────────────────────────────────────────────

@app.post("/cancel/{session_id}")
async def cancel_task(session_id: str):
    task = _require_session(session_id)

    if task["status"] not in ("processing", "uploaded"):
        raise HTTPException(400, f"Cannot cancel task in status '{task['status']}'")

    tasks[session_id].update(status="canceling", stage="Cancellation requested …")

    odm_uuid = task.get("odm_task_id")
    if odm_uuid:
        try:
            _odm_svc().cancel_odm_task(odm_uuid)
        except Exception as exc:
            logger.warning(f"ODM cancel failed: {exc}")

    return {"message": "Cancellation requested"}


# ─────────────────────────────────────────────────────────────────────────────
# DETECTION ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/det/run/{session_id}")
async def det_run(
    session_id: str,
    background_tasks: BackgroundTasks,
    conf: float    = Query(0.25, ge=0.05, le=0.95),
    tile_size: int = Query(640, description="320 / 640 / 1280"),
):
    _require_completed(session_id)

    if det_tasks.get(session_id, {}).get("status") == "running":
        raise HTTPException(400, "Detection already running for this session")

    det_tasks[session_id] = {
        "status":   "running",
        "stage":    "Queued …",
        "progress": 0,
        "stats":    {},
        "error":    None,
    }

    background_tasks.add_task(_run_detection_bg, session_id, conf, tile_size)
    logger.info(f"Detection started for session {session_id}  conf={conf}  tile={tile_size}")
    return {"message": "Detection started", "session_id": session_id}


@app.get("/det/status/{session_id}")
async def det_status(session_id: str):
    _require_session(session_id)
    state = det_tasks.get(session_id)
    if state is None:
        return {"status": "not_started", "stage": "Detection not yet run", "progress": 0, "stats": {}}
    return {
        "status":   state.get("status"),
        "stage":    state.get("stage"),
        "progress": state.get("progress", 0),
        "stats":    state.get("stats", {}),
        "error":    state.get("error"),
    }


@app.get("/det/preview/{session_id}")
async def det_preview(session_id: str):
    _require_session(session_id)
    p = Path(tasks[session_id]["output_dir"]) / "det_annotated.jpg"
    if not p.exists():
        raise HTTPException(404, "Detection preview not ready — run detection first")
    return FileResponse(str(p), media_type="image/jpeg")


@app.get("/det/results/{session_id}")
async def det_results(session_id: str):
    _require_session(session_id)
    p = Path(tasks[session_id]["output_dir"]) / "det_results.json"
    if not p.exists():
        raise HTTPException(404, "Detection results not ready — run detection first")
    return JSONResponse(content=json.loads(p.read_text()))


# ─────────────────────────────────────────────────────────────────────────────
# SEGMENTATION ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/seg/run/{session_id}")
async def seg_run(
    session_id: str,
    background_tasks: BackgroundTasks,
    tile_size: int = Query(512, ge=256, le=1024),
    alpha: float   = Query(0.5, ge=0.0, le=1.0),
):
    _require_completed(session_id)

    if seg_tasks.get(session_id, {}).get("status") == "running":
        raise HTTPException(400, "Segmentation already running")

    # FIX: init with 'area_stats' key to match the rest of the seg flow
    seg_tasks[session_id] = {
        "status":     "running",
        "stage":      "Starting SegFormer inference…",
        "progress":   0,
        "area_stats": {},
        "error":      None,
    }

    background_tasks.add_task(_run_segmentation_bg, session_id, tile_size, alpha)
    logger.info(f"Segmentation started for session {session_id}  tile={tile_size}  alpha={alpha}")
    return {"message": "Segmentation started", "session_id": session_id}


@app.get("/seg/status/{session_id}")
async def seg_status(session_id: str):
    _require_session(session_id)
    state = seg_tasks.get(session_id)

    if not state:
        return {
            "status":     "not_started",
            "stage":      "Segmentation not run yet",
            "progress":   0,
            "area_stats": {},
            "error":      None,
        }

    # FIX: explicitly return 'area_stats' key — was returning raw state dict
    # which had 'stats' key in old code, causing SegWorker to get empty dict
    return {
        "status":     state.get("status"),
        "stage":      state.get("stage"),
        "progress":   state.get("progress", 0),
        "area_stats": state.get("area_stats", {}),
        "error":      state.get("error"),
    }


@app.get("/seg/preview/{session_id}")
async def seg_preview(
    session_id: str,
    mode: str = Query("overlay", description="overlay | pure"),
):
    """
    FIX: 'mode' query param was ignored — always returned seg_overlay.jpg.
    Now correctly serves seg_map.jpg when mode='pure'.
    """
    _require_session(session_id)

    filename = "seg_map.jpg" if mode == "pure" else "seg_overlay.jpg"
    p        = Path(tasks[session_id]["output_dir"]) / filename

    if not p.exists():
        raise HTTPException(404, f"Segmentation preview '{filename}' not ready — run segmentation first")

    return FileResponse(str(p), media_type="image/jpeg")


@app.get("/seg/results/{session_id}")
async def seg_results(session_id: str):
    _require_session(session_id)
    p = Path(tasks[session_id]["output_dir"]) / "seg_stats.json"
    if not p.exists():
        raise HTTPException(404, "Segmentation results not ready")
    return JSONResponse(content=json.loads(p.read_text()))

