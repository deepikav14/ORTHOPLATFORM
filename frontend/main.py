"""
frontend/main.py
PyQt6 desktop application — Orthomosaic Generation Platform.

Tabs
----
  Orthomosaic  – upload images, run ODM, live progress, zoomable preview
  Tools        – sharpen / grayscale / heatmap with side-by-side compare
  Downloads    – file list with Save buttons
  3D Preview   – DSM surface rendered via pyqtgraph GLViewWidget
"""

import sys
import os
import traceback
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, QThread, QTimer, pyqtSignal, pyqtSlot

from PyQt6.QtGui  import QColor, QFont, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame,
    QGroupBox, QHBoxLayout, QLabel, QListWidget,
    QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QSplitter, QStatusBar,
    QTabWidget, QToolBar, QVBoxLayout, QWidget, QGridLayout,
)

from frontend.workers import (
    CancelWorker, ConnectionChecker, DownloadWorker,
    EnhanceWorker, FileLister, PreviewFetcher,
    ProcessWorker, StatusPoller, UploadWorker,
)
from frontend.pointcloud_viewer import PointCloudViewer

BASE_URL = "http://127.0.0.1:8000"


# ─────────────────────────────────────────────────────────────────────────────
# FROZEN-SAFE BASE DIRECTORY
# When running as a PyInstaller .exe, __file__ no longer points to the
# source tree.  Use sys._MEIPASS (the temp extraction folder) instead.
# In development, fall back to the directory that contains this file.
# ─────────────────────────────────────────────────────────────────────────────

def _resource_base() -> str:
    if getattr(sys, "frozen", False):
        return sys._MEIPASS          # type: ignore[attr-defined]
    return str(Path(__file__).resolve().parent.parent)


RESOURCE_BASE = _resource_base()


def resource_path(*parts: str) -> str:
    """Return an absolute path to a bundled resource file."""
    return os.path.join(RESOURCE_BASE, *parts)


# ─────────────────────────────────────────────────────────────────────────────
# STYLESHEET
# ─────────────────────────────────────────────────────────────────────────────

STYLESHEET = """
QMainWindow, QWidget {
    background-color: #12121f;
    color: #d8d8e8;
    font-family: 'Segoe UI', 'SF Pro Display', Arial, sans-serif;
    font-size: 13px;
}
QSplitter::handle { background: #252540; width: 2px; height: 2px; }

QTabWidget::pane { border: 1px solid #252540; background: #14142b; border-radius: 4px; }
QTabBar::tab {
    background: #1a1a30; color: #7070a0;
    padding: 10px 22px; border-top-left-radius: 5px; border-top-right-radius: 5px;
    margin-right: 3px; font-size: 12px; font-weight: bold;
}
QTabBar::tab:selected              { background: #e02050; color: #ffffff; }
QTabBar::tab:hover:!selected       { background: #2a2a50; color: #c0c0e0; }

QPushButton {
    background: #1e1e3a; color: #c0c0e0;
    border: 1px solid #303060; border-radius: 6px;
    padding: 8px 14px; font-size: 12px;
}
QPushButton:hover    { background: #2a2a50; border-color: #e02050; color: #fff; }
QPushButton:pressed  { background: #e02050; color: #fff; }
QPushButton:disabled { background: #161628; color: #404060; border-color: #202040; }

QPushButton#btn_primary {
    background: #e02050; color: #ffffff;
    font-weight: bold; font-size: 13px; padding: 10px 20px; border: none;
}
QPushButton#btn_primary:hover    { background: #c01840; }
QPushButton#btn_primary:disabled { background: #601020; color: #a06070; }

QPushButton#btn_success  { background: #1a6640; color: #80ffb0; font-weight: bold; border-color: #20884a; }
QPushButton#btn_success:hover  { background: #20884a; color: #fff; }

QPushButton#btn_cancel   { background: #3a1a1a; color: #ff8080; border-color: #602020; }
QPushButton#btn_cancel:hover   { background: #602020; color: #fff; }

QPushButton#btn_tool {
    background: #1e1e3a; color: #a0a8ff;
    border: 1px solid #303070; padding: 9px 12px; text-align: left;
}
QPushButton#btn_tool:hover { background: #28286a; border-color: #6060ff; color: #fff; }

QGroupBox {
    border: 1px solid #252545; border-radius: 6px;
    margin-top: 10px; padding: 8px 6px 6px 6px;
    color: #6070c0; font-weight: bold; font-size: 11px;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 10px; padding: 0 5px;
    color: #e02050; font-size: 11px;
    text-transform: uppercase; letter-spacing: 1px;
}

QProgressBar {
    background: #0e0e20; border: 1px solid #252545; border-radius: 5px;
    height: 18px; text-align: center; color: #ffffff;
    font-size: 11px; font-weight: bold;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #e02050, stop:0.5 #8020c0, stop:1 #4040e0);
    border-radius: 4px;
}

QListWidget {
    background: #0e0e20; border: 1px solid #252545; border-radius: 4px;
    color: #b0b0d0; alternate-background-color: #121226; outline: none;
}
QListWidget::item          { padding: 5px 8px; }
QListWidget::item:selected { background: #2a1a50; color: #ffffff; }
QListWidget::item:hover:!selected { background: #1a1a38; }

QComboBox {
    background: #1a1a30; border: 1px solid #303060; border-radius: 5px;
    padding: 5px 10px; color: #c0c0e0; min-width: 100px;
}
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background: #1a1a30; border: 1px solid #4040a0;
    color: #c0c0e0; selection-background-color: #2a2a60;
}

QScrollBar:vertical   { background: #0e0e20; width: 9px;  border-radius: 4px; }
QScrollBar:horizontal { background: #0e0e20; height: 9px; border-radius: 4px; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #303060; border-radius: 4px; min-height: 20px; min-width: 20px;
}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: #5050a0; }
QScrollBar::add-line:vertical,   QScrollBar::sub-line:vertical   { height: 0; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width:  0; }

QToolBar   { background: #0e0e1e; border-bottom: 1px solid #252545; padding: 4px 8px; spacing: 6px; }
QStatusBar { background: #0a0a18; color: #5050a0; border-top: 1px solid #202040; font-size: 11px; }

QFrame[frameShape="4"], QFrame[frameShape="5"] { color: #252545; }

QLabel#lbl_stage   { color: #40d080; font-weight: bold; font-size: 12px; }
QLabel#lbl_error   { color: #ff4060; font-size: 12px; }
QLabel#lbl_title   { color: #e02050; font-size: 16px; font-weight: bold; }
QLabel#lbl_info    { color: #6060a0; font-size: 11px; }
QLabel#lbl_heading { color: #8080c0; font-size: 11px; font-weight: bold;
                     text-transform: uppercase; letter-spacing: 1px; }
"""


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE VIEWER
# ─────────────────────────────────────────────────────────────────────────────

class ImageViewer(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWidgetResizable(False)
        self.setStyleSheet("background:#060612; border:none;")
        self._scale  = 1.0
        self._pixmap = None
        self._lbl = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._lbl.setStyleSheet("background:transparent;")
        self.setWidget(self._lbl)
        self._show_placeholder()

    def load_bytes(self, data: bytes):
        pm = QPixmap()
        pm.loadFromData(data)
        if pm.isNull():
            return
        self._pixmap = pm
        self._scale  = 1.0
        self._apply()

    def zoom_in(self):
        self._scale = min(self._scale * 1.25, 8.0); self._apply()

    def zoom_out(self):
        self._scale = max(self._scale / 1.25, 0.05); self._apply()

    def zoom_fit(self):
        if self._pixmap is None:
            return
        vw = max(self.viewport().width()  - 20, 1)
        vh = max(self.viewport().height() - 20, 1)
        self._scale = min(vw / self._pixmap.width(), vh / self._pixmap.height())
        self._apply()

    def zoom_reset(self):
        self._scale = 1.0; self._apply()

    def _apply(self):
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            int(self._pixmap.width()  * self._scale),
            int(self._pixmap.height() * self._scale),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._lbl.setPixmap(scaled)
        self._lbl.resize(scaled.size())

    def _show_placeholder(self):
        ph = QPixmap(600, 400)
        ph.fill(QColor("#060612"))
        p = QPainter(ph)
        p.setPen(QPen(QColor("#252545"), 1, Qt.PenStyle.DashLine))
        p.drawRect(10, 10, 578, 378)
        p.setPen(QColor("#2a2a55"))
        p.setFont(QFont("Arial", 14))
        p.drawText(ph.rect(), Qt.AlignmentFlag.AlignCenter, "Preview will appear here")
        p.end()
        self._lbl.setPixmap(ph)
        self._lbl.resize(ph.size())



PIPELINE_STAGES = [
    "Uploading Images",
    "Feature Extraction & SfM",
    "Dense Reconstruction (MVS)",
    "Mesh Generation",
    "Georeferencing",
    "DEM Generation",
    "Orthophoto Generation",
    "Downloading Results",
    "Completed",
]


class StageTracker(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        self._labels: list[QLabel] = []
        for stage in PIPELINE_STAGES:
            lbl = QLabel(f"  o  {stage}")
            lbl.setStyleSheet("color:#303060; font-size:11px; padding:1px 0;")
            lay.addWidget(lbl)
            self._labels.append(lbl)

    def reset(self):
        for lbl, stage in zip(self._labels, PIPELINE_STAGES):
            lbl.setText(f"  o  {stage}")
            lbl.setStyleSheet("color:#303060; font-size:11px; padding:1px 0;")

    def set_active(self, keyword: str):
        kw = keyword.lower()
        for idx, stage in enumerate(PIPELINE_STAGES):
            if kw in stage.lower() or stage.lower() in kw:
                self._activate(idx); return
        if "complet" in kw:
            self.mark_all_done()

    def _activate(self, idx: int):
        for i, (lbl, stage) in enumerate(zip(self._labels, PIPELINE_STAGES)):
            if i < idx:
                lbl.setText(f"  v  {stage}")
                lbl.setStyleSheet("color:#30a060; font-size:11px; padding:1px 0;")
            elif i == idx:
                lbl.setText(f"  >  {stage}")
                lbl.setStyleSheet("color:#40d080; font-size:11px; padding:1px 0; font-weight:bold;")
            else:
                lbl.setText(f"  o  {stage}")
                lbl.setStyleSheet("color:#303060; font-size:11px; padding:1px 0;")

    def mark_all_done(self):
        for lbl, stage in zip(self._labels, PIPELINE_STAGES):
            lbl.setText(f"  v  {stage}")
            lbl.setStyleSheet("color:#30a060; font-size:11px; padding:1px 0;")


# ─────────────────────────────────────────────────────────────────────────────
# DSM DOWNLOAD WORKER  (streams pointcloud.laz to a temp file)
# ─────────────────────────────────────────────────────────────────────────────

class DSMFetchWorker(QThread):
    """Download pointcloud.laz from the backend into a temp file."""
    ready = pyqtSignal(str)   # local path to the downloaded file
    error = pyqtSignal(str)

    def __init__(self, session_id: str, dest_path: str):
        super().__init__()
        self.session_id = session_id
        self.dest_path  = dest_path

    def run(self):
        try:
            import requests
            resp = requests.get(
                f"{BASE_URL}/download/{self.session_id}/pointcloud.laz",
                stream=True, timeout=300,
            )
            resp.raise_for_status()
            with open(self.dest_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=65_536):
                    if chunk:
                        fh.write(chunk)
            self.ready.emit(self.dest_path)
        except Exception as exc:
            self.error.emit(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self._session_id    : str  = ""
        self._processing    : bool = False
        self._file_paths    : list = []
        self._active_workers: list = []

        self.setWindowTitle("Orthomosaic Generation Platform  |  Powered by ODM")
        self.setMinimumSize(1280, 780)
        self.resize(1480, 860)
        self.setStyleSheet(STYLESHEET)

        self._build_toolbar()
        self._build_central()
        self._build_statusbar()

        QTimer.singleShot(600, self._check_connection)

    # ─────────────────────────────────────────────────────────────────────────
    # TOOLBAR
    # ─────────────────────────────────────────────────────────────────────────

    def _build_toolbar(self):
        tb = QToolBar("Main", self)
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        self.addToolBar(tb)

        title = QLabel("  Orthomosaic Platform")
        title.setStyleSheet("font-size:15px; font-weight:bold; color:#e02050; padding:0 12px;")
        tb.addWidget(title)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color:#252545;")
        tb.addWidget(sep)

        self._conn_dot = QLabel("  Connecting …")
        self._conn_dot.setStyleSheet("color:#606080; font-size:11px;")
        tb.addWidget(self._conn_dot)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)

        odm_lbl = QLabel("  NodeODM: localhost:3000  ")
        odm_lbl.setStyleSheet("color:#404080; font-size:11px;")
        tb.addWidget(odm_lbl)

    # ─────────────────────────────────────────────────────────────────────────
    # CENTRAL
    # ─────────────────────────────────────────────────────────────────────────

    def _build_central(self):
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self.setCentralWidget(self._tabs)

        self._tabs.addTab(self._tab_ortho(),     "  Orthomosaic  ")
        self._tabs.addTab(self._tab_tools(),     "  Tools  ")
        self._tabs.addTab(self._tab_downloads(), "  Downloads  ")
        self._tabs.addTab(self._tab_3d(),        "  3D Preview  ")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1 — ORTHOMOSAIC
    # ─────────────────────────────────────────────────────────────────────────

    def _tab_ortho(self) -> QWidget:
        root = QWidget()
        h    = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        left = QWidget()
        left.setFixedWidth(290)
        left.setStyleSheet("background:#0e0e1e; border-right:1px solid #1e1e38;")
        lv   = QVBoxLayout(left)
        lv.setContentsMargins(12, 14, 12, 12)
        lv.setSpacing(10)

        grp_up = QGroupBox("Image Upload")
        gv = QVBoxLayout(grp_up)
        gv.setSpacing(6)
        self._btn_upload = QPushButton("Upload Drone Images")
        self._btn_upload.clicked.connect(self._on_upload_click)
        gv.addWidget(self._btn_upload)
        self._file_list = QListWidget()
        self._file_list.setFixedHeight(100)
        self._file_list.setAlternatingRowColors(True)
        gv.addWidget(self._file_list)
        self._lbl_file_count = QLabel("No files selected")
        self._lbl_file_count.setObjectName("lbl_info")
        gv.addWidget(self._lbl_file_count)
        lv.addWidget(grp_up)

        grp_gen = QGroupBox("ODM Processing")
        ggen = QVBoxLayout(grp_gen)
        ggen.setSpacing(8)
        self._btn_generate = QPushButton("Generate Orthomosaic")
        self._btn_generate.setObjectName("btn_primary")
        self._btn_generate.setEnabled(False)
        self._btn_generate.clicked.connect(self._on_generate_click)
        ggen.addWidget(self._btn_generate)
        self._btn_cancel = QPushButton("Cancel Processing")
        self._btn_cancel.setObjectName("btn_cancel")
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.clicked.connect(self._on_cancel_click)
        ggen.addWidget(self._btn_cancel)
        lv.addWidget(grp_gen)

        grp_prog = QGroupBox("Live Progress")
        gpv = QVBoxLayout(grp_prog)
        gpv.setSpacing(6)
        self._lbl_stage = QLabel("Idle")
        self._lbl_stage.setObjectName("lbl_stage")
        self._lbl_stage.setWordWrap(True)
        gpv.addWidget(self._lbl_stage)
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("%v%")
        gpv.addWidget(self._progress_bar)
        self._stage_tracker = StageTracker()
        gpv.addWidget(self._stage_tracker)
        lv.addWidget(grp_prog)

        lv.addStretch()
        h.addWidget(left)

        right = QWidget()
        rv    = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)

        zoom_bar = QWidget()
        zoom_bar.setStyleSheet("background:#0e0e1e; border-bottom:1px solid #1e1e38;")
        zb = QHBoxLayout(zoom_bar)
        zb.setContentsMargins(10, 6, 10, 6)
        zb.setSpacing(6)
        zb.addWidget(QLabel("Preview:"))
        self._lbl_preview_name = QLabel("—")
        self._lbl_preview_name.setStyleSheet("color:#5050a0; font-size:11px;")
        zb.addWidget(self._lbl_preview_name)
        zb.addStretch()
        for text, slot in [("Fit","_zoom_fit"),("1:1","_zoom_reset"),("+","_zoom_in"),("-","_zoom_out")]:
            btn = QPushButton(text)
            btn.setFixedWidth(42)
            btn.clicked.connect(getattr(self, slot))
            zb.addWidget(btn)
        rv.addWidget(zoom_bar)
        self._viewer = ImageViewer()
        rv.addWidget(self._viewer, 1)

        h.addWidget(right, 1)
        return root

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2 — TOOLS
    # ─────────────────────────────────────────────────────────────────────────

    def _tab_tools(self) -> QWidget:
        root = QWidget()
        h    = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        left = QWidget()
        left.setFixedWidth(260)
        left.setStyleSheet("background:#0e0e1e; border-right:1px solid #1e1e38;")
        lv   = QVBoxLayout(left)
        lv.setContentsMargins(12, 14, 12, 12)
        lv.setSpacing(12)

        info = QLabel("Apply post-processing to the\northophoto.  Requires a\ncompleted session.")
        info.setObjectName("lbl_info")
        info.setWordWrap(True)
        lv.addWidget(info)

        grp_s = QGroupBox("Sharpen")
        sv = QVBoxLayout(grp_s)
        sv.setSpacing(4)
        sv.addWidget(QLabel("CLAHE + Unsharp Mask (per band)"))
        self._btn_sharpen = QPushButton("Apply Sharpen  ->  sharpened.tif")
        self._btn_sharpen.setObjectName("btn_tool")
        self._btn_sharpen.setEnabled(False)
        self._btn_sharpen.clicked.connect(lambda: self._run_enhance("sharpen"))
        sv.addWidget(self._btn_sharpen)
        lv.addWidget(grp_s)

        grp_g = QGroupBox("Grayscale")
        gv2   = QVBoxLayout(grp_g)
        gv2.setSpacing(4)
        gv2.addWidget(QLabel("Rec.601 luminance conversion"))
        self._btn_gray = QPushButton("Apply Grayscale  ->  grayscale.tif")
        self._btn_gray.setObjectName("btn_tool")
        self._btn_gray.setEnabled(False)
        self._btn_gray.clicked.connect(lambda: self._run_enhance("grayscale"))
        gv2.addWidget(self._btn_gray)
        lv.addWidget(grp_g)

        grp_h = QGroupBox("Heatmap")
        hv    = QVBoxLayout(grp_h)
        hv.setSpacing(6)
        hv.addWidget(QLabel("False-colour colourmap overlay"))
        cm_row = QHBoxLayout()
        cm_row.addWidget(QLabel("Colourmap:"))
        self._cmap_combo = QComboBox()
        self._cmap_combo.addItems(["JET","HOT","VIRIDIS","INFERNO","PLASMA","MAGMA"])
        self._cmap_combo.setCurrentText("JET")
        cm_row.addWidget(self._cmap_combo)
        hv.addLayout(cm_row)
        self._btn_heatmap = QPushButton("Apply Heatmap  ->  heatmap.tif")
        self._btn_heatmap.setObjectName("btn_tool")
        self._btn_heatmap.setEnabled(False)
        self._btn_heatmap.clicked.connect(lambda: self._run_enhance("heatmap"))
        hv.addWidget(self._btn_heatmap)
        lv.addWidget(grp_h)

        self._lbl_tool_status = QLabel("")
        self._lbl_tool_status.setWordWrap(True)
        self._lbl_tool_status.setObjectName("lbl_stage")
        lv.addWidget(self._lbl_tool_status)
        lv.addStretch()
        h.addWidget(left)

        right = QWidget()
        rv    = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)

        cmp_bar = QWidget()
        cmp_bar.setStyleSheet("background:#0e0e1e; border-bottom:1px solid #1e1e38;")
        cb = QHBoxLayout(cmp_bar)
        cb.setContentsMargins(12, 6, 12, 6)
        lbl_orig = QLabel("Original Orthophoto")
        lbl_orig.setObjectName("lbl_heading")
        cb.addWidget(lbl_orig)
        cb.addStretch()
        self._lbl_tool_name = QLabel("No tool applied yet")
        self._lbl_tool_name.setObjectName("lbl_heading")
        self._lbl_tool_name.setAlignment(Qt.AlignmentFlag.AlignRight)
        cb.addWidget(self._lbl_tool_name)
        rv.addWidget(cmp_bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        self._tool_orig_viewer   = ImageViewer()
        self._tool_result_viewer = ImageViewer()
        split.addWidget(self._tool_orig_viewer)
        split.addWidget(self._tool_result_viewer)
        split.setSizes([600, 600])
        rv.addWidget(split, 1)

        h.addWidget(right, 1)
        return root

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3 — DOWNLOADS
    # ─────────────────────────────────────────────────────────────────────────

    def _tab_downloads(self) -> QWidget:
        root = QWidget()
        vl   = QVBoxLayout(root)
        vl.setContentsMargins(20, 16, 20, 16)
        vl.setSpacing(14)

        hdr = QLabel("Download Output Files")
        hdr.setObjectName("lbl_title")
        vl.addWidget(hdr)

        sub = QLabel("All outputs are georeferenced GeoTIFFs — open in QGIS, ArcGIS or any GIS software.")
        sub.setObjectName("lbl_info")
        sub.setWordWrap(True)
        vl.addWidget(sub)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color:#1e1e3a;")
        vl.addWidget(sep)

        self._dl_grid = QGridLayout()
        self._dl_grid.setSpacing(10)
        self._dl_grid.setColumnStretch(1, 1)
        dl_container = QWidget()
        dl_container.setLayout(self._dl_grid)
        vl.addWidget(dl_container)

        ref_row = QHBoxLayout()
        self._btn_refresh_files = QPushButton("Refresh File List")
        self._btn_refresh_files.setEnabled(False)
        self._btn_refresh_files.clicked.connect(self._refresh_file_list)
        ref_row.addWidget(self._btn_refresh_files)
        ref_row.addStretch()
        vl.addLayout(ref_row)

        self._dl_progress = QProgressBar()
        self._dl_progress.setRange(0, 100)
        self._dl_progress.setValue(0)
        self._dl_progress.setVisible(False)
        vl.addWidget(self._dl_progress)

        self._lbl_dl_status = QLabel("")
        self._lbl_dl_status.setObjectName("lbl_stage")
        vl.addWidget(self._lbl_dl_status)

        vl.addStretch()
        return root

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4 — 3D PREVIEW
    # ─────────────────────────────────────────────────────────────────────────

    def _tab_3d(self) -> QWidget:
        root = QWidget()
        vl   = QVBoxLayout(root)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)

        bar = QWidget()
        bar.setStyleSheet("background:#0e0e1e; border-bottom:1px solid #1e1e38;")
        bh  = QHBoxLayout(bar)
        bh.setContentsMargins(12, 7, 12, 7)
        bh.setSpacing(10)

        self._btn_load_dsm = QPushButton("Load DSM from Session")
        self._btn_load_dsm.setObjectName("btn_primary")
        self._btn_load_dsm.setEnabled(False)
        self._btn_load_dsm.clicked.connect(self._on_load_dsm_click)
        bh.addWidget(self._btn_load_dsm)

        self._lbl_3d_status = QLabel("Complete a session first, then click Load DSM.")
        self._lbl_3d_status.setObjectName("lbl_info")
        bh.addWidget(self._lbl_3d_status)

        bh.addStretch()

        self._3d_progress = QProgressBar()
        self._3d_progress.setRange(0, 0)
        self._3d_progress.setFixedWidth(160)
        self._3d_progress.setVisible(False)
        bh.addWidget(self._3d_progress)

        vl.addWidget(bar)

        self._dsm_viewer = PointCloudViewer()
        vl.addWidget(self._dsm_viewer, 1)

        return root

    # ─────────────────────────────────────────────────────────────────────────
    # STATUS BAR
    # ─────────────────────────────────────────────────────────────────────────

    def _build_statusbar(self):
        self._sb = QStatusBar()
        self.setStatusBar(self._sb)
        self._sb.showMessage(
            "Ready  —  start NodeODM: docker run -ti -p 3000:3000 opendronemap/nodeodm"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # CONNECTION CHECK
    # ─────────────────────────────────────────────────────────────────────────

    def _check_connection(self):
        w = ConnectionChecker()
        w.result.connect(self._on_connection_result)
        self._start_worker(w)

    @pyqtSlot(bool, str)
    def _on_connection_result(self, ok: bool, msg: str):
        if ok:
            self._conn_dot.setText(f"  {msg}")
            self._conn_dot.setStyleSheet("color:#40c060; font-size:11px;")
            self._sb.showMessage("Backend connected.  Upload images to begin.")
        else:
            self._conn_dot.setText("  Backend offline")
            self._conn_dot.setStyleSheet("color:#c03040; font-size:11px;")
            self._sb.showMessage(f"  {msg}")

    # ─────────────────────────────────────────────────────────────────────────
    # UPLOAD
    # ─────────────────────────────────────────────────────────────────────────

    def _on_upload_click(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Drone Images", "",
            "Images (*.jpg *.jpeg *.png *.tif *.tiff *.JPG *.JPEG *.PNG *.TIF *.TIFF)",
        )
        if not paths:
            return

        self._file_paths = paths
        self._file_list.clear()
        for p in paths:
            self._file_list.addItem(Path(p).name)
        self._lbl_file_count.setText(f"{len(paths)} image(s) selected")

        self._btn_upload.setEnabled(False)
        self._btn_generate.setEnabled(False)
        self._lbl_stage.setText("Uploading images …")
        self._progress_bar.setValue(0)

        w = UploadWorker(paths)
        w.progress.connect(self._on_upload_progress)
        w.uploaded.connect(self._on_upload_done)
        w.error.connect(self._on_worker_error)
        self._start_worker(w)

    @pyqtSlot(int, str)
    def _on_upload_progress(self, pct: int, msg: str):
        self._progress_bar.setValue(pct)
        self._lbl_stage.setText(msg)
        self._sb.showMessage(msg)

    @pyqtSlot(str)
    def _on_upload_done(self, session_id: str):
        self._session_id = session_id
        self._btn_upload.setEnabled(True)
        self._btn_generate.setEnabled(True)
        self._lbl_stage.setStyleSheet("color:#40d080; font-size:12px; font-weight:bold;")
        self._lbl_stage.setText(f"Uploaded  —  session {session_id[:8]}")
        self._progress_bar.setValue(100)
        self._sb.showMessage(f"Upload complete.  Session: {session_id[:8]}  Click Generate.")

    # ─────────────────────────────────────────────────────────────────────────
    # GENERATE
    # ─────────────────────────────────────────────────────────────────────────

    def _on_generate_click(self):
        if not self._session_id:
            QMessageBox.warning(self, "No Session", "Upload images first.")
            return

        self._processing = True
        self._btn_generate.setEnabled(False)
        self._btn_upload.setEnabled(False)
        self._btn_cancel.setEnabled(True)
        self._progress_bar.setValue(1)
        self._lbl_stage.setStyleSheet("color:#40d080; font-size:12px; font-weight:bold;")
        self._lbl_stage.setText("Connecting to ODM …")
        self._stage_tracker.reset()

        w = ProcessWorker(self._session_id)
        w.process_started.connect(self._on_process_started)
        w.error.connect(self._on_worker_error)
        self._start_worker(w)

    @pyqtSlot(str)
    def _on_process_started(self, session_id: str):
        self._sb.showMessage("ODM pipeline running …  This may take several minutes.")
        self._poller = StatusPoller(session_id, interval=2.5)
        self._poller.update.connect(self._on_status_update)
        self._poller.done.connect(self._on_processing_done)
        self._poller.preview_ready.connect(self._fetch_preview)
        self._start_worker(self._poller)

    @pyqtSlot(dict)
    def _on_status_update(self, data: dict):
        try:
            stage    = data.get("stage",   "")
            progress = data.get("progress", 0)
            status   = data.get("status",  "")
            error    = data.get("error")

            if isinstance(progress, (int, float)) and progress >= 0:
                self._progress_bar.setValue(max(0, min(100, int(progress))))

            self._lbl_stage.setText(stage)
            self._stage_tracker.set_active(stage)
            color = "#ff4060" if error else "#40d080"
            self._lbl_stage.setStyleSheet(f"color:{color}; font-size:12px; font-weight:bold;")
            self._sb.showMessage(f"[{status}]  {stage}")
        except Exception as exc:
            self._sb.showMessage(f"Status update error: {exc}")

    @pyqtSlot(bool)
    def _on_processing_done(self, success: bool):
        try:
            self._processing = False
            self._btn_cancel.setEnabled(False)
            self._btn_upload.setEnabled(True)
            self._btn_generate.setEnabled(True)

            if success:
                self._progress_bar.setValue(100)
                self._lbl_stage.setStyleSheet("color:#40d080; font-size:12px; font-weight:bold;")
                self._lbl_stage.setText("Orthomosaic generated successfully!")
                self._sb.showMessage("Processing complete.  Switch to Tools, Downloads, or 3D Preview.")
                self._stage_tracker.mark_all_done()

                self._btn_sharpen.setEnabled(True)
                self._btn_gray.setEnabled(True)
                self._btn_heatmap.setEnabled(True)
                self._btn_refresh_files.setEnabled(True)

                self._btn_load_dsm.setEnabled(True)
                self._lbl_3d_status.setText(
                    f"Session {self._session_id[:8]} ready — click Load DSM to render."
                )

                try:
                    self._refresh_file_list()
                except Exception as exc:
                    self._sb.showMessage(f"File list error: {exc}")
            else:
                self._lbl_stage.setStyleSheet("color:#ff4060; font-size:12px; font-weight:bold;")
                self._sb.showMessage("Processing failed or was canceled.")

        except Exception as exc:
            self._sb.showMessage(f"Completion handler error: {exc}")
            traceback.print_exc()

    # ─────────────────────────────────────────────────────────────────────────
    # CANCEL
    # ─────────────────────────────────────────────────────────────────────────

    def _on_cancel_click(self):
        if not self._session_id:
            return
        reply = QMessageBox.question(
            self, "Cancel Processing",
            "Cancel the active ODM task?\n\nProgress will be lost.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._btn_cancel.setEnabled(False)
        self._lbl_stage.setText("Cancellation requested …")
        self._start_worker(CancelWorker(self._session_id))

    # ─────────────────────────────────────────────────────────────────────────
    # PREVIEW
    # ─────────────────────────────────────────────────────────────────────────

    def _fetch_preview(self):
        if not self._session_id:
            return
        w = PreviewFetcher(self._session_id)
        w.ready.connect(self._on_preview_ready)
        w.error.connect(lambda e: self._sb.showMessage(f"Preview: {e}"))
        self._start_worker(w)

    @pyqtSlot(bytes)
    def _on_preview_ready(self, data: bytes):
        try:
            self._viewer.load_bytes(data)
            self._viewer.zoom_fit()
            self._lbl_preview_name.setText("orthophoto (preview)")
        except Exception as exc:
            self._sb.showMessage(f"Preview load error: {exc}")
        try:
            self._tool_orig_viewer.load_bytes(data)
            self._tool_orig_viewer.zoom_fit()
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # ZOOM
    # ─────────────────────────────────────────────────────────────────────────

    def _zoom_fit(self):   self._viewer.zoom_fit()
    def _zoom_reset(self): self._viewer.zoom_reset()
    def _zoom_in(self):    self._viewer.zoom_in()
    def _zoom_out(self):   self._viewer.zoom_out()

    # ─────────────────────────────────────────────────────────────────────────
    # ENHANCE
    # ─────────────────────────────────────────────────────────────────────────

    def _run_enhance(self, operation: str):
        if not self._session_id:
            QMessageBox.warning(self, "No Session", "Generate an orthomosaic first.")
            return

        colormap = self._cmap_combo.currentText() if operation == "heatmap" else "JET"
        self._btn_sharpen.setEnabled(False)
        self._btn_gray.setEnabled(False)
        self._btn_heatmap.setEnabled(False)
        self._lbl_tool_status.setStyleSheet("color:#40d080; font-size:12px;")
        self._lbl_tool_status.setText(f"Running {operation} …")

        w = EnhanceWorker(self._session_id, operation, colormap)
        w.progress.connect(lambda m: self._lbl_tool_status.setText(m))
        w.enhanced.connect(self._on_enhance_done)
        w.error.connect(self._on_enhance_error)
        self._start_worker(w)

    @pyqtSlot(str, bytes)
    def _on_enhance_done(self, operation: str, jpeg: bytes):
        try:
            self._btn_sharpen.setEnabled(True)
            self._btn_gray.setEnabled(True)
            self._btn_heatmap.setEnabled(True)
            self._lbl_tool_status.setStyleSheet("color:#40d080; font-size:12px;")
            self._lbl_tool_status.setText(f"{operation} complete")
            self._lbl_tool_name.setText(f"{operation}.tif")
            self._tool_result_viewer.load_bytes(jpeg)
            self._tool_result_viewer.zoom_fit()
            self._sb.showMessage(f"{operation} applied.  File available in Downloads.")
            if self._btn_refresh_files.isEnabled():
                self._refresh_file_list()
        except Exception as exc:
            self._sb.showMessage(f"Enhance done handler error: {exc}")

    @pyqtSlot(str)
    def _on_enhance_error(self, msg: str):
        self._btn_sharpen.setEnabled(True)
        self._btn_gray.setEnabled(True)
        self._btn_heatmap.setEnabled(True)
        self._lbl_tool_status.setStyleSheet("color:#ff4060; font-size:12px;")
        self._lbl_tool_status.setText(f"Error: {msg}")

    # ─────────────────────────────────────────────────────────────────────────
    # DOWNLOADS
    # ─────────────────────────────────────────────────────────────────────────

    def _refresh_file_list(self):
        if not self._session_id:
            return
        w = FileLister(self._session_id)
        w.ready.connect(self._populate_download_grid)
        w.error.connect(lambda e: self._lbl_dl_status.setText(f"Error: {e}"))
        self._start_worker(w)

    @pyqtSlot(list)
    def _populate_download_grid(self, files: list):
        try:
            while self._dl_grid.count():
                item = self._dl_grid.takeAt(0)
                w = item.widget()
                if w:
                    w.setParent(None)

            if not files:
                lbl = QLabel("No output files available yet.  Run processing first.")
                lbl.setObjectName("lbl_info")
                self._dl_grid.addWidget(lbl, 0, 0, 1, 3)
                return

            for col, text in enumerate(["File", "Size", "Action"]):
                h = QLabel(text)
                h.setObjectName("lbl_heading")
                self._dl_grid.addWidget(h, 0, col)

            for row, info in enumerate(files, start=1):
                name    = info["name"]
                size_mb = info["size_mb"]

                lbl_name = QLabel(f"  {name}")
                lbl_name.setStyleSheet("color:#a0a0c0;")
                self._dl_grid.addWidget(lbl_name, row, 0)

                lbl_size = QLabel(f"{size_mb:.1f} MB")
                lbl_size.setStyleSheet("color:#606090;")
                self._dl_grid.addWidget(lbl_size, row, 1)

                btn = QPushButton("Save")
                btn.setObjectName("btn_success")
                btn.setFixedWidth(80)
                btn.clicked.connect(lambda _chk, n=name: self._download_file(n))
                self._dl_grid.addWidget(btn, row, 2)

        except Exception as exc:
            self._sb.showMessage(f"Grid populate error: {exc}")

    def _download_file(self, filename: str):
        save_path, _ = QFileDialog.getSaveFileName(
            self, f"Save {filename}", filename,
            "GeoTIFF (*.tif *.tiff);;All files (*)",
        )
        if not save_path:
            return

        self._dl_progress.setVisible(True)
        self._dl_progress.setValue(0)
        self._lbl_dl_status.setStyleSheet("color:#40d080; font-size:12px;")
        self._lbl_dl_status.setText(f"Downloading {filename} …")

        w = DownloadWorker(self._session_id, filename, save_path)
        w.progress.connect(self._on_dl_progress)
        w.saved.connect(self._on_dl_done)
        w.error.connect(self._on_dl_error)
        self._start_worker(w)

    @pyqtSlot(int, str)
    def _on_dl_progress(self, pct: int, msg: str):
        self._dl_progress.setValue(pct)
        self._lbl_dl_status.setText(msg)

    @pyqtSlot(str, str)
    def _on_dl_done(self, filename: str, path: str):
        self._dl_progress.setVisible(False)
        self._lbl_dl_status.setText(f"Saved: {path}")
        self._sb.showMessage(f"Downloaded {filename} -> {path}")

    @pyqtSlot(str)
    def _on_dl_error(self, msg: str):
        self._dl_progress.setVisible(False)
        self._lbl_dl_status.setStyleSheet("color:#ff4060;")
        self._lbl_dl_status.setText(f"Error: {msg}")

    # ─────────────────────────────────────────────────────────────────────────
    # 3D DSM LOAD
    # ─────────────────────────────────────────────────────────────────────────

    def _on_load_dsm_click(self):
        if not self._session_id:
            return

        import tempfile
        dest = str(Path(tempfile.gettempdir()) / f"cloud_{self._session_id[:8]}.laz")

        self._btn_load_dsm.setEnabled(False)
        self._3d_progress.setVisible(True)
        self._lbl_3d_status.setText("Downloading georeferenced_model.las …")

        w = DSMFetchWorker(self._session_id, dest)
        w.ready.connect(self._on_dsm_ready)
        w.error.connect(self._on_dsm_error)
        self._start_worker(w)

    @pyqtSlot(str)
    def _on_dsm_ready(self, path: str):
        self._3d_progress.setVisible(False)
        self._btn_load_dsm.setEnabled(True)
        self._lbl_3d_status.setText("Rendering surface …")
        self._dsm_viewer.load_point_cloud(path)

    @pyqtSlot(str)
    def _on_dsm_error(self, msg: str):
        self._3d_progress.setVisible(False)
        self._btn_load_dsm.setEnabled(True)
        self._lbl_3d_status.setText(f"Error: {msg}")
        self._sb.showMessage(f"DSM load error: {msg}")

    # ─────────────────────────────────────────────────────────────────────────
    # GENERIC ERROR
    # ─────────────────────────────────────────────────────────────────────────

    @pyqtSlot(str)
    def _on_worker_error(self, msg: str):
        self._processing = False
        self._btn_upload.setEnabled(True)
        self._btn_generate.setEnabled(bool(self._session_id))
        self._btn_cancel.setEnabled(False)
        self._lbl_stage.setStyleSheet("color:#ff4060; font-size:12px; font-weight:bold;")
        self._lbl_stage.setText(f"Error: {msg}")
        self._sb.showMessage(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)

    # ─────────────────────────────────────────────────────────────────────────
    # WORKER LIFECYCLE
    # ─────────────────────────────────────────────────────────────────────────

    def _start_worker(self, worker: QThread):
        worker.finished.connect(lambda: self._cleanup_worker(worker))
        self._active_workers.append(worker)
        worker.start()

    def _cleanup_worker(self, worker: QThread):
        try:
            self._active_workers.remove(worker)
        except ValueError:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # CLOSE
    # ─────────────────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        if hasattr(self, "_poller") and self._poller.isRunning():
            self._poller.stop()
        for w in list(self._active_workers):
            if w.isRunning():
                w.quit()
                w.wait(1500)
        event.accept()


# ─────────────────────────────────────────────────────────────────────────────
# EXCEPTION HOOK
# ─────────────────────────────────────────────────────────────────────────────

def _install_exception_hook():
    def _hook(exc_type, exc_value, exc_tb):
        msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        print(msg, file=sys.stderr)
        try:
            box = QMessageBox()
            box.setWindowTitle("Unexpected Error")
            box.setIcon(QMessageBox.Icon.Critical)
            box.setText(f"An unexpected error occurred:\n\n{exc_value}")
            box.setDetailedText(msg)
            box.exec()
        except Exception:
            pass
    sys.excepthook = _hook


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT  (used when frontend/main.py is run directly, not via run.py)
# ─────────────────────────────────────────────────────────────────────────────

def main():
    _install_exception_hook()
    app = QApplication(sys.argv)
    app.setApplicationName("Orthomosaic Platform")
    app.setOrganizationName("DroneMapper")
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()