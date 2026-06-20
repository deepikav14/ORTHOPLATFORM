"""
backend/main.py
FastAPI server for the Orthomosaic Generation Platform.
Run with:  python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

import logging
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Orthomosaic Generation Platform", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Directories ───────────────────────────────────────────────────────────────
_BASE = Path("temp")
UPLOAD_DIR = _BASE / "uploads"
OUTPUT_DIR = _BASE / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── In-memory task registry ───────────────────────────────────────────────────
# { session_id: { status, stage, progress, files, output_dir, error, odm_task_id } }
tasks: dict = {}

# ── Lazy service singletons ───────────────────────────────────────────────────
_odm = None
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


def _ortho_path(session_id: str) -> Path:
    task = _require_completed(session_id)
    p = Path(task["output_dir"]) / "orthophoto.tif"
    if not p.exists():
        raise HTTPException(404, "orthophoto.tif not found in output directory")
    return p


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Liveness probe."""
    return {"status": "ok", "version": "1.0.0"}


# ── Upload ────────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_images(files: List[UploadFile] = File(...)):
    """
    Accept one or more drone images, save them to a new session directory.
    Returns the session_id to be used for subsequent calls.
    """
    if not files:
        raise HTTPException(400, "No files provided")

    session_id = str(uuid.uuid4())
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True)

    saved: List[str] = []
    for uf in files:
        if not uf.filename:
            continue
        dest = session_dir / uf.filename
        content = await uf.read()
        dest.write_bytes(content)
        saved.append(str(dest))

    if not saved:
        raise HTTPException(400, "All files were empty or had no filename")

    tasks[session_id] = {
        "status": "uploaded",
        "stage": "Images uploaded — ready to process",
        "progress": 0,
        "files": saved,
        "file_count": len(saved),
        "output_dir": str(OUTPUT_DIR / session_id),
        "error": None,
        "odm_task_id": None,
    }

    logger.info(f"Session {session_id}: uploaded {len(saved)} files")
    return {"session_id": session_id, "file_count": len(saved)}


# ── Process ───────────────────────────────────────────────────────────────────

@app.post("/process/{session_id}")
async def start_processing(session_id: str, background_tasks: BackgroundTasks):
    """
    Launch ODM photogrammetry pipeline in the background.
    The frontend should poll /status/{session_id} to track progress.
    """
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
    """Return current processing status, stage label and progress percent."""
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
    """Return the JPEG overview image of the orthophoto (downsampled)."""
    _require_session(session_id)
    p = Path(tasks[session_id]["output_dir"]) / "preview.jpg"
    if not p.exists():
        raise HTTPException(404, "Preview image not ready yet")
    return FileResponse(str(p), media_type="image/jpeg")


@app.get("/preview/{session_id}/{operation}")
async def get_operation_preview(session_id: str, operation: str):
    """Return the JPEG preview of a processed derivative (sharpen/grayscale/heatmap)."""
    _require_session(session_id)

    # Maps the operation name (from the URL) → the actual preview filename
    # written by enhance.py (which derives the name from the output .tif stem).
    # e.g.  sharpen  →  sharpened_preview.jpg   (NOT sharpen_preview.jpg)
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
            f"Preview for '{operation}' not ready — "
            f"expected file: {_PREVIEW_FILES[operation]}"
        )
    return FileResponse(str(p), media_type="image/jpeg")


# ── Enhancement ───────────────────────────────────────────────────────────────

@app.post("/enhance/{session_id}/sharpen")
async def enhance_sharpen(session_id: str):
    """Apply CLAHE + unsharp mask → sharpened.tif"""
    out_dir = Path(_require_completed(session_id)["output_dir"])
    _enhance_svc().sharpen(
        str(_ortho_path(session_id)),
        str(out_dir / "sharpened.tif"),
    )
    return {"status": "done", "file": "sharpened.tif"}


@app.post("/enhance/{session_id}/grayscale")
async def enhance_grayscale(session_id: str):
    """Convert to luminance grayscale → grayscale.tif"""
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
    """Apply false-colour heatmap → heatmap.tif"""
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
    """List all downloadable TIFF outputs with sizes."""
    _require_session(session_id)
    out_dir = Path(tasks[session_id]["output_dir"])

    tiff_names = [
        "orthophoto.tif",
        "sharpened.tif",
        "grayscale.tif",
        "heatmap.tif",
        "dsm.tif",
        "dtm.tif",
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

_ALLOWED_DOWNLOADS = {
    "orthophoto.tif",
    "sharpened.tif",
    "grayscale.tif",
    "heatmap.tif",
    "dsm.tif",
    "dtm.tif",
    "preview.jpg",
    "pointcloud.laz",
}


@app.get("/download/{session_id}/{filename}")
async def download_file(session_id: str, filename: str):
    """Stream a specific output file for download."""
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
    """Request cancellation of an in-progress ODM task."""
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