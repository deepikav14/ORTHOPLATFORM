"""
frontend/workers.py
QThread-based workers — signal names aligned with main.py.
"""

import time
from pathlib import Path

import requests
from PyQt6.QtCore import QThread, pyqtSignal

BASE_URL          = "http://127.0.0.1:8000"
_TIMEOUT_UPLOAD   = 600
_TIMEOUT_PROCESS  = 30
_TIMEOUT_ENHANCE  = 180
_TIMEOUT_DOWNLOAD = 600
_TIMEOUT_STATUS   = 12

# FIX: max consecutive poll errors before workers abort instead of spinning forever
_MAX_POLL_ERRORS  = 10


class ConnectionChecker(QThread):
    result = pyqtSignal(bool, str)

    def run(self):
        try:
            r = requests.get(f"{BASE_URL}/health", timeout=5)
            r.raise_for_status()
            self.result.emit(True, f"Backend OK  (v{r.json().get('version', '?')})")
        except Exception as exc:
            self.result.emit(False, f"Backend unreachable: {exc}")


class UploadWorker(QThread):
    progress = pyqtSignal(int, str)
    uploaded = pyqtSignal(str)
    error    = pyqtSignal(str)

    def __init__(self, file_paths: list[str]):
        super().__init__()
        self.file_paths = file_paths

    def run(self):
        try:
            n = len(self.file_paths)
            self.progress.emit(5, f"Reading {n} file(s) …")

            files = []
            for idx, fp in enumerate(self.file_paths):
                pct  = 5 + int(idx / n * 45)
                name = Path(fp).name
                self.progress.emit(pct, f"Buffering {name} …")
                with open(fp, "rb") as fh:
                    files.append(("files", (name, fh.read(), "image/jpeg")))

            self.progress.emit(55, f"Uploading {n} images to backend …")
            resp = requests.post(f"{BASE_URL}/upload", files=files,
                                 timeout=_TIMEOUT_UPLOAD)
            resp.raise_for_status()

            data = resp.json()
            self.progress.emit(100, f"Uploaded {data['file_count']} image(s)")
            self.uploaded.emit(data["session_id"])
        except Exception as exc:
            self.error.emit(str(exc))


class ProcessWorker(QThread):
    process_started = pyqtSignal(str)
    error           = pyqtSignal(str)

    def __init__(self, session_id: str):
        super().__init__()
        self.session_id = session_id

    def run(self):
        try:
            resp = requests.post(f"{BASE_URL}/process/{self.session_id}",
                                 timeout=_TIMEOUT_PROCESS)
            resp.raise_for_status()
            self.process_started.emit(self.session_id)
        except Exception as exc:
            self.error.emit(str(exc))


class StatusPoller(QThread):
    update        = pyqtSignal(dict)
    done          = pyqtSignal(bool)
    preview_ready = pyqtSignal()

    def __init__(self, session_id: str, interval: float = 2.5):
        super().__init__()
        self.session_id  = session_id
        self.interval    = interval
        self._alive      = True
        self._poll_errors = 0

    def stop(self):
        self._alive = False

    def run(self):
        while self._alive:
            try:
                resp = requests.get(f"{BASE_URL}/status/{self.session_id}",
                                    timeout=_TIMEOUT_STATUS)
                resp.raise_for_status()
                data = resp.json()
                self._poll_errors = 0   # reset on success
                self.update.emit(data)

                status = data.get("status", "")
                if status == "completed":
                    self.preview_ready.emit()
                    self.done.emit(True)
                    return
                if status in ("failed", "canceled"):
                    self.done.emit(False)
                    return
            except Exception as exc:
                self._poll_errors += 1
                self.update.emit({
                    "status":   "polling_error",
                    "stage":    f"Poll error ({self._poll_errors}/{_MAX_POLL_ERRORS}): {exc}",
                    "progress": -1,
                })
                if self._poll_errors >= _MAX_POLL_ERRORS:
                    self.update.emit({
                        "status": "failed",
                        "stage":  "Lost connection to backend — aborting",
                        "progress": -1,
                    })
                    self.done.emit(False)
                    return

            time.sleep(self.interval)


class EnhanceWorker(QThread):
    progress = pyqtSignal(str)
    enhanced = pyqtSignal(str, bytes)
    error    = pyqtSignal(str)

    def __init__(self, session_id: str, operation: str, colormap: str = "JET"):
        super().__init__()
        self.session_id = session_id
        self.operation  = operation
        self.colormap   = colormap

    def run(self):
        try:
            self.progress.emit(f"Applying {self.operation} …")
            params = {"colormap": self.colormap} if self.operation == "heatmap" else {}
            resp = requests.post(
                f"{BASE_URL}/enhance/{self.session_id}/{self.operation}",
                params=params, timeout=_TIMEOUT_ENHANCE)
            resp.raise_for_status()

            self.progress.emit(f"Fetching {self.operation} preview …")
            prev = requests.get(
                f"{BASE_URL}/preview/{self.session_id}/{self.operation}",
                timeout=30)
            prev.raise_for_status()
            self.enhanced.emit(self.operation, prev.content)
        except Exception as exc:
            self.error.emit(f"{self.operation}: {exc}")


class PreviewFetcher(QThread):
    ready = pyqtSignal(bytes)
    error = pyqtSignal(str)

    def __init__(self, session_id: str):
        super().__init__()
        self.session_id = session_id

    def run(self):
        try:
            resp = requests.get(f"{BASE_URL}/preview/{self.session_id}", timeout=30)
            resp.raise_for_status()
            self.ready.emit(resp.content)
        except Exception as exc:
            self.error.emit(str(exc))


class DownloadWorker(QThread):
    progress = pyqtSignal(int, str)
    saved    = pyqtSignal(str, str)
    error    = pyqtSignal(str)

    def __init__(self, session_id: str, filename: str, save_path: str):
        super().__init__()
        self.session_id = session_id
        self.filename   = filename
        self.save_path  = save_path

    def run(self):
        try:
            self.progress.emit(5, f"Starting download: {self.filename} …")
            resp = requests.get(
                f"{BASE_URL}/download/{self.session_id}/{self.filename}",
                stream=True, timeout=_TIMEOUT_DOWNLOAD)
            resp.raise_for_status()

            total      = int(resp.headers.get("content-length", 0))
            downloaded = 0
            with open(self.save_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=65_536):
                    if chunk:
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = int(downloaded / total * 100)
                            self.progress.emit(
                                pct,
                                f"Downloading {self.filename} … "
                                f"{downloaded/1_048_576:.1f} MB / {total/1_048_576:.1f} MB")

            self.progress.emit(100, f"Saved: {self.filename}")
            self.saved.emit(self.filename, self.save_path)
        except Exception as exc:
            self.error.emit(str(exc))


class FileLister(QThread):
    ready = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, session_id: str):
        super().__init__()
        self.session_id = session_id

    def run(self):
        try:
            resp = requests.get(f"{BASE_URL}/files/{self.session_id}", timeout=15)
            resp.raise_for_status()
            self.ready.emit(resp.json().get("files", []))
        except Exception as exc:
            self.error.emit(str(exc))


class CancelWorker(QThread):
    """Fire-and-forget POST /cancel/{session_id}."""

    def __init__(self, session_id: str):
        super().__init__()
        self.session_id = session_id

    def run(self):
        try:
            requests.post(f"{BASE_URL}/cancel/{self.session_id}", timeout=10)
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# OBJECT DETECTION WORKER
# ─────────────────────────────────────────────────────────────────────────────

class ODDetectWorker(QThread):
    """
    POST /det/run/{session_id} → poll GET /det/status/{session_id} until done.
    FIX: poll error counter — aborts after _MAX_POLL_ERRORS consecutive failures
         instead of spinning forever when the backend dies mid-job.
    """
    progress = pyqtSignal(float, str)
    done     = pyqtSignal(bool, dict)
    error    = pyqtSignal(str)

    def __init__(
        self,
        session_id: str,
        conf: float     = 0.25,
        tile_size: int  = 640,
        interval: float = 2.0,
    ):
        super().__init__()
        self.session_id   = session_id
        self.conf         = conf
        self.tile_size    = tile_size
        self.interval     = interval
        self._alive       = True
        self._poll_errors = 0   # FIX: track consecutive poll failures

    def stop(self):
        self._alive = False

    def run(self):
        try:
            resp = requests.post(
                f"{BASE_URL}/det/run/{self.session_id}",
                params={"conf": self.conf, "tile_size": self.tile_size},
                timeout=30,
            )
            resp.raise_for_status()
        except Exception as exc:
            self.error.emit(f"Failed to start detection: {exc}")
            return

        while self._alive:
            try:
                r = requests.get(
                    f"{BASE_URL}/det/status/{self.session_id}",
                    timeout=_TIMEOUT_STATUS,
                )
                r.raise_for_status()
                data = r.json()
                self._poll_errors = 0   # FIX: reset on success

                pct   = float(data.get("progress", 0))
                stage = data.get("stage", "")
                self.progress.emit(pct, stage)

                status = data.get("status", "")
                if status == "completed":
                    self.done.emit(True, data.get("stats", {}))
                    return
                if status in ("failed", "error"):
                    self.error.emit(data.get("stage", "Detection failed"))
                    self.done.emit(False, {})
                    return

            except Exception as exc:
                # FIX: count errors and abort after threshold
                self._poll_errors += 1
                self.progress.emit(
                    -1,
                    f"Poll error ({self._poll_errors}/{_MAX_POLL_ERRORS}): {exc}"
                )
                if self._poll_errors >= _MAX_POLL_ERRORS:
                    self.error.emit("Lost connection to backend — detection aborted")
                    self.done.emit(False, {})
                    return

            time.sleep(self.interval)


# ─────────────────────────────────────────────────────────────────────────────
# SEGMENTATION WORKER
# ─────────────────────────────────────────────────────────────────────────────

class SegWorker(QThread):
    """
    POST /seg/run/{session_id} → poll GET /seg/status/{session_id} until done.
    FIX: reads 'area_stats' key (aligned with fixed backend).
    FIX: poll error counter — aborts after _MAX_POLL_ERRORS consecutive failures.
    """
    progress = pyqtSignal(float, str)
    done     = pyqtSignal(bool, dict)
    error    = pyqtSignal(str)

    def __init__(
        self,
        session_id: str,
        tile_size: int  = 512,
        alpha: float    = 0.5,
        interval: float = 2.0,
    ):
        super().__init__()
        self.session_id   = session_id
        self.tile_size    = tile_size
        self.alpha        = alpha
        self.interval     = interval
        self._alive       = True
        self._poll_errors = 0   # FIX: track consecutive poll failures

    def stop(self):
        self._alive = False

    def run(self):
        try:
            resp = requests.post(
                f"{BASE_URL}/seg/run/{self.session_id}",
                params={"tile_size": self.tile_size, "alpha": self.alpha},
                timeout=30,
            )
            resp.raise_for_status()
        except Exception as exc:
            self.error.emit(f"Failed to start segmentation: {exc}")
            return

        while self._alive:
            try:
                r = requests.get(
                    f"{BASE_URL}/seg/status/{self.session_id}",
                    timeout=_TIMEOUT_STATUS,
                )
                r.raise_for_status()
                data = r.json()
                self._poll_errors = 0   # FIX: reset on success

                pct   = float(data.get("progress", 0))
                stage = data.get("stage", "")
                self.progress.emit(pct, stage)

                status = data.get("status", "")
                if status == "completed":
                    # FIX: key is 'area_stats' (aligned with fixed backend)
                    self.done.emit(True, data.get("area_stats", {}))
                    return
                if status in ("failed", "error"):
                    self.error.emit(data.get("stage", "Segmentation failed"))
                    self.done.emit(False, {})
                    return

            except Exception as exc:
                # FIX: count errors and abort after threshold
                self._poll_errors += 1
                self.progress.emit(
                    -1,
                    f"Poll error ({self._poll_errors}/{_MAX_POLL_ERRORS}): {exc}"
                )
                if self._poll_errors >= _MAX_POLL_ERRORS:
                    self.error.emit("Lost connection to backend — segmentation aborted")
                    self.done.emit(False, {})
                    return

            time.sleep(self.interval)