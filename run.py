"""
run.py
──────
Single-command launcher for the Orthomosaic Generation Platform.

  python run.py          (development)
  run.exe                (PyInstaller build)

What it does
────────────
1. Starts the FastAPI backend on http://127.0.0.1:8000 (subprocess).
2. Waits briefly for the server to become ready.
3. Launches the PyQt6 desktop GUI in the main process.
4. On GUI exit, terminates the backend process cleanly.

Prerequisites
─────────────
  • OpenDroneMap NodeODM running in Docker:
        docker run -ti -p 3000:3000 opendronemap/nodeodm
  • All Python dependencies installed:
        pip install -r requirements.txt

Building to .exe
────────────────
  pyinstaller --onefile --windowed ^
    --hidden-import=frontend ^
    --hidden-import=frontend.main ^
    --hidden-import=frontend.workers ^
    --hidden-import=frontend.pointcloud_viewer ^
    --hidden-import=backend ^
    --hidden-import=backend.main ^
    run.py
"""

# ── MUST be the very first thing before any other imports ────────────────────
from multiprocessing import freeze_support

import subprocess
import sys
import time
import signal
import os
import socket
import atexit


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

HOST          = "127.0.0.1"
PORT          = 8000
MAX_WAIT_SEC  = 15        # seconds to wait for backend to become ready
POLL_INTERVAL = 0.4


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _port_open(host: str, port: int) -> bool:
    """Return True if something is listening on host:port."""
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def _wait_for_backend(host: str, port: int, max_secs: float) -> bool:
    """Block until the backend is accepting connections or timeout."""
    deadline = time.time() + max_secs
    while time.time() < deadline:
        if _port_open(host, port):
            return True
        time.sleep(POLL_INTERVAL)
    return False


def _get_python_executable() -> str:
    """
    Return a usable Python interpreter path.

    When frozen by PyInstaller, sys.executable points to the .exe itself —
    we cannot use it to spawn uvicorn.  Instead we look for a python.exe
    sitting next to the .exe (ship one there, or use a venv).
    In development sys.executable is the real interpreter.
    """
    if getattr(sys, "frozen", False):
        # Running as a PyInstaller bundle
        exe_dir = os.path.dirname(sys.executable)

        # Option 1: python.exe shipped alongside run.exe
        candidate = os.path.join(exe_dir, "python.exe")
        if os.path.isfile(candidate):
            return candidate

        # Option 2: venv\Scripts\python.exe next to run.exe
        candidate2 = os.path.join(exe_dir, "venv", "Scripts", "python.exe")
        if os.path.isfile(candidate2):
            return candidate2

        # Fallback: use the system Python on PATH (may not have deps)
        return "python"

    # Development: use the current interpreter directly
    return sys.executable


def _get_base_dir() -> str:
    """
    Return the directory that contains backend/ and frontend/.

    In development this is the project root (where run.py lives).
    In a PyInstaller --onefile build the bundle is extracted to a temp
    folder stored in sys._MEIPASS.
    """
    if getattr(sys, "frozen", False):
        return sys._MEIPASS          # type: ignore[attr-defined]
    return os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────────────────

def main():
    base_dir   = _get_base_dir()
    python_exe = _get_python_executable()

    # ── Ensure temp directories exist ─────────────────────────────────────────
    os.makedirs(os.path.join(base_dir, "temp", "uploads"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "temp", "outputs"), exist_ok=True)

    # ── Launch backend ─────────────────────────────────────────────────────────
    extra_kwargs: dict = {}
    if sys.platform == "win32":
        extra_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

    print(f"[launcher] Python: {python_exe}")
    print(f"[launcher] Starting backend on http://{HOST}:{PORT} …")

    server = subprocess.Popen(
        [
            python_exe, "-m", "uvicorn",
            "backend.main:app",
            "--host", HOST,
            "--port", str(PORT),
            "--log-level", "warning",
        ],
        cwd=base_dir,          # ensure backend/ package is on the path
        **extra_kwargs,
    )

    # ── Register cleanup handler ───────────────────────────────────────────────
    
    def _stop_server():
        if server.poll() is None:
            print("\n[launcher] Stopping backend …")
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()

    atexit.register(_stop_server)

    def _sigint_handler(sig, frame):
        _stop_server()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sigint_handler)

    # ── Wait for backend ───────────────────────────────────────────────────────
    ready = _wait_for_backend(HOST, PORT, MAX_WAIT_SEC)
    if not ready:
        print(
            f"[launcher] ERROR: Backend did not start within {MAX_WAIT_SEC}s.\n"
            "Ensure python.exe is next to run.exe and all dependencies are installed."
        )
        _stop_server()
        sys.exit(1)

    print(f"[launcher] Backend ready at http://{HOST}:{PORT}")

    # ── Launch GUI ─────────────────────────────────────────────────────────────
    # Add base_dir to sys.path so frozen imports (frontend, backend) resolve
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)

    from PyQt6.QtWidgets import QApplication
    from frontend.main import MainWindow, STYLESHEET

    app = QApplication(sys.argv)
    app.setApplicationName("Orthomosaic Platform")
    app.setOrganizationName("DroneMapper")
    app.setStyleSheet(STYLESHEET)

    window = MainWindow()
    window.show()

    exit_code = app.exec()

    _stop_server()
    sys.exit(exit_code)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# freeze_support() MUST be called here — before main() — so that
# PyInstaller's multiprocessing support is registered before any subprocess
# or worker is spawned.  Without it, each worker re-imports this module and
# triggers another GUI + backend launch (the "15 windows" bug).
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    freeze_support()
    main()