"""
frontend/main.py
PyQt6 desktop application — Orthomosaic Generation Platform.

Tabs
----
  Orthomosaic  – upload images, run ODM, live progress, zoomable preview
  Tools        – sharpen / grayscale / heatmap with side-by-side compare
  Detection    – mode toggle: Object Detection (YOLOv8n) | Segmentation (SegFormer-B2)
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
    QScrollArea, QSizePolicy, QSlider, QSplitter, QStackedWidget,
    QStatusBar, QTabWidget, QToolBar, QVBoxLayout, QWidget, QGridLayout,
    QTableWidget, QTableWidgetItem, QHeaderView,
)

from frontend.workers import (
    CancelWorker, ConnectionChecker, DownloadWorker,
    EnhanceWorker, FileLister, PreviewFetcher,
    ProcessWorker, StatusPoller, UploadWorker,
    ODDetectWorker, SegWorker,
)
from frontend.pointcloud_viewer import PointCloudViewer

BASE_URL = "http://127.0.0.1:8000"


# ─────────────────────────────────────────────────────────────────────────────
# FROZEN-SAFE BASE DIRECTORY
# ─────────────────────────────────────────────────────────────────────────────

def _resource_base() -> str:
    if getattr(sys, "frozen", False):
        return sys._MEIPASS          # type: ignore[attr-defined]
    return str(Path(__file__).resolve().parent.parent)


RESOURCE_BASE = _resource_base()


def resource_path(*parts: str) -> str:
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

QPushButton#btn_detect {
    background: #2a1800; color: #ffb060;
    border: 1px solid #604010; border-radius: 6px;
    font-weight: bold; font-size: 13px; padding: 10px 20px;
}
QPushButton#btn_detect:hover    { background: #ff8c00; color: #fff; border-color: #ff8c00; }
QPushButton#btn_detect:pressed  { background: #cc6a00; color: #fff; }
QPushButton#btn_detect:disabled { background: #1a1000; color: #604020; border-color: #302010; }

QPushButton#btn_seg {
    background: #001a2a; color: #60d0ff;
    border: 1px solid #104060; border-radius: 6px;
    font-weight: bold; font-size: 13px; padding: 10px 20px;
}
QPushButton#btn_seg:hover    { background: #00aaff; color: #fff; border-color: #00aaff; }
QPushButton#btn_seg:pressed  { background: #0080cc; color: #fff; }
QPushButton#btn_seg:disabled { background: #000f1a; color: #204060; border-color: #102030; }

QPushButton#mode_active {
    background: #e02050; color: #fff;
    border: 1px solid #e02050; border-radius: 5px;
    font-weight: bold; font-size: 12px; padding: 7px 18px;
}
QPushButton#mode_inactive {
    background: #1a1a30; color: #6060a0;
    border: 1px solid #303060; border-radius: 5px;
    font-size: 12px; padding: 7px 18px;
}
QPushButton#mode_inactive:hover { background: #2a2a50; color: #c0c0e0; }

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
QProgressBar#det_bar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #ff8c00, stop:0.6 #e05000, stop:1 #c03000);
    border-radius: 4px;
}
QProgressBar#seg_bar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #00aaff, stop:0.6 #0070cc, stop:1 #0040a0);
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

QSlider::groove:horizontal {
    background: #1a1a30; border: 1px solid #303060;
    height: 6px; border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #ff8c00; border: 2px solid #ffb060;
    width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
}
QSlider::sub-page:horizontal { background: #ff8c00; border-radius: 3px; }

QSlider#seg_slider::handle:horizontal {
    background: #00aaff; border: 2px solid #60d0ff;
}
QSlider#seg_slider::sub-page:horizontal { background: #00aaff; }

QTableWidget {
    background: #0e0e20; border: 1px solid #252545; border-radius: 4px;
    color: #b0b0d0; gridline-color: #1e1e3a; outline: none;
}
QTableWidget::item          { padding: 4px 8px; }
QTableWidget::item:selected { background: #2a1a40; color: #ffffff; }
QHeaderView::section {
    background: #1a1a30; color: #6060a0; border: none;
    border-bottom: 1px solid #252545; padding: 5px 8px;
    font-size: 11px; font-weight: bold; text-transform: uppercase;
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
QLabel#lbl_det_stage { color: #ffb060; font-weight: bold; font-size: 12px; }
QLabel#lbl_seg_stage { color: #60d0ff; font-weight: bold; font-size: 12px; }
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
        self._lbl    = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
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
# DSM DOWNLOAD WORKER
# ─────────────────────────────────────────────────────────────────────────────

class DSMFetchWorker(QThread):
    ready = pyqtSignal(str)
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
# DETECTION PREVIEW FETCHER
# ─────────────────────────────────────────────────────────────────────────────

class DetPreviewFetcher(QThread):
    ready = pyqtSignal(bytes)
    error = pyqtSignal(str)

    def __init__(self, session_id: str):
        super().__init__()
        self.session_id = session_id

    def run(self):
        try:
            import requests
            resp = requests.get(
                f"{BASE_URL}/det/preview/{self.session_id}", timeout=30
            )
            resp.raise_for_status()
            self.ready.emit(resp.content)
        except Exception as exc:
            self.error.emit(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# SEGMENTATION PREVIEW FETCHER
# ─────────────────────────────────────────────────────────────────────────────

class SegPreviewFetcher(QThread):
    ready = pyqtSignal(bytes)
    error = pyqtSignal(str)

    def __init__(self, session_id: str, mode: str = "overlay"):
        super().__init__()
        self.session_id = session_id
        self.mode       = mode

    def run(self):
        try:
            import requests
            resp = requests.get(
                f"{BASE_URL}/seg/preview/{self.session_id}",
                params={"mode": self.mode},
                timeout=30,
            )
            resp.raise_for_status()
            self.ready.emit(resp.content)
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
        self._det_worker    : ODDetectWorker | None = None
        self._seg_worker    : SegWorker | None      = None
        # FIX: initialise _poller so closeEvent hasattr guard is consistent
        self._poller        : StatusPoller | None   = None
        # FIX: store fetcher refs to prevent GC before thread finishes
        self._det_preview_fetcher : DetPreviewFetcher | None = None
        self._seg_preview_fetcher : SegPreviewFetcher | None = None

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

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.VLine)
        sep2.setStyleSheet("color:#252545;")
        tb.addWidget(sep2)

        self._det_dot = QLabel("  ⬡ Detection: idle")
        self._det_dot.setStyleSheet("color:#604020; font-size:11px;")
        tb.addWidget(self._det_dot)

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
        self._tabs.addTab(self._tab_detection(), "  ⬡ Detection  ")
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
    # TAB 3 — DETECTION
    # ─────────────────────────────────────────────────────────────────────────

    def _tab_detection(self) -> QWidget:
        root = QWidget()
        rv   = QVBoxLayout(root)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)

        toggle_bar = QWidget()
        toggle_bar.setStyleSheet("background:#0a0a18; border-bottom:2px solid #1e1e38;")
        tb = QHBoxLayout(toggle_bar)
        tb.setContentsMargins(16, 8, 16, 8)
        tb.setSpacing(6)

        self._btn_mode_detect = QPushButton("⬡  Object Detection")
        self._btn_mode_detect.setObjectName("mode_active")
        self._btn_mode_detect.setFixedHeight(34)
        self._btn_mode_detect.clicked.connect(lambda: self._switch_mode(0))

        self._btn_mode_seg = QPushButton("◈  Segmentation")
        self._btn_mode_seg.setObjectName("mode_inactive")
        self._btn_mode_seg.setFixedHeight(34)
        self._btn_mode_seg.clicked.connect(lambda: self._switch_mode(1))

        tb.addWidget(self._btn_mode_detect)
        tb.addWidget(self._btn_mode_seg)
        tb.addStretch()

        mode_hint = QLabel("SegFormer-B2 · ADE20K 150 classes · first run downloads ~85 MB")
        mode_hint.setObjectName("lbl_info")
        tb.addWidget(mode_hint)

        rv.addWidget(toggle_bar)

        self._det_stack = QStackedWidget()
        self._det_stack.addWidget(self._panel_object_detection())
        self._det_stack.addWidget(self._panel_segmentation())
        self._det_stack.setCurrentIndex(0)
        rv.addWidget(self._det_stack, 1)

        return root

    def _switch_mode(self, idx: int):
        self._det_stack.setCurrentIndex(idx)
        self._btn_mode_detect.setObjectName("mode_active"   if idx == 0 else "mode_inactive")
        self._btn_mode_seg.setObjectName(   "mode_inactive" if idx == 0 else "mode_active")
        # FIX: unpolish + polish + update() for reliable stylesheet re-evaluation
        for btn in (self._btn_mode_detect, self._btn_mode_seg):
            self.style().unpolish(btn)
            self.style().polish(btn)
            btn.update()

    # ── Object Detection panel ────────────────────────────────────────────────

    def _panel_object_detection(self) -> QWidget:
        root = QWidget()
        h    = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        left = QWidget()
        left.setFixedWidth(290)
        left.setStyleSheet("background:#0e0e1e; border-right:1px solid #1e1e38;")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(12, 14, 12, 12)
        lv.setSpacing(12)

        info = QLabel(
            "YOLOv11x tile-based detection on the orthomosaic.\n"
            "4 classes: Trees · Buildings · Vehicles · Water\n"
            "Trained on VisDrone, xView, LoveDA, NEON datasets."
        )
        info.setObjectName("lbl_info")
        info.setWordWrap(True)
        lv.addWidget(info)

        grp_conf = QGroupBox("Confidence Threshold")
        cv = QVBoxLayout(grp_conf)
        cv.setSpacing(6)
        conf_row = QHBoxLayout()
        self._lbl_conf_val = QLabel("0.25")
        self._lbl_conf_val.setStyleSheet("color:#ffb060; font-weight:bold; min-width:34px;")
        self._slider_conf = QSlider(Qt.Orientation.Horizontal)
        self._slider_conf.setRange(10, 90)
        self._slider_conf.setValue(25)
        self._slider_conf.setTickInterval(10)
        self._slider_conf.valueChanged.connect(
            lambda v: self._lbl_conf_val.setText(f"{v/100:.2f}")
        )
        conf_row.addWidget(self._slider_conf)
        conf_row.addWidget(self._lbl_conf_val)
        cv.addLayout(conf_row)
        hint = QLabel("Lower = more detections (may include false positives)")
        hint.setObjectName("lbl_info")
        hint.setWordWrap(True)
        cv.addWidget(hint)
        lv.addWidget(grp_conf)

        grp_tile = QGroupBox("Tile Size (px)")
        tv = QVBoxLayout(grp_tile)
        tv.setSpacing(6)
        self._combo_tile = QComboBox()
        self._combo_tile.addItems(["320", "640", "1280"])
        self._combo_tile.setCurrentText("640")
        tv.addWidget(self._combo_tile)
        tile_hint = QLabel("640 is optimal for CPU.  1280 is slower but catches large objects.")
        tile_hint.setObjectName("lbl_info")
        tile_hint.setWordWrap(True)
        tv.addWidget(tile_hint)
        lv.addWidget(grp_tile)

        self._btn_detect = QPushButton("⬡  Run Object Detection")
        self._btn_detect.setObjectName("btn_detect")
        self._btn_detect.setEnabled(False)
        self._btn_detect.clicked.connect(self._on_detect_click)
        lv.addWidget(self._btn_detect)

        grp_det_prog = QGroupBox("Detection Progress")
        dpv = QVBoxLayout(grp_det_prog)
        dpv.setSpacing(6)
        self._lbl_det_stage = QLabel("Idle — run detection to begin")
        self._lbl_det_stage.setObjectName("lbl_det_stage")
        self._lbl_det_stage.setWordWrap(True)
        dpv.addWidget(self._lbl_det_stage)
        self._det_progress = QProgressBar()
        self._det_progress.setObjectName("det_bar")
        self._det_progress.setRange(0, 100)
        self._det_progress.setValue(0)
        self._det_progress.setFormat("%v%")
        dpv.addWidget(self._det_progress)
        lv.addWidget(grp_det_prog)

        grp_dl = QGroupBox("Export")
        dlv = QVBoxLayout(grp_dl)
        self._btn_dl_det = QPushButton("Save  det_annotated.tif")
        self._btn_dl_det.setObjectName("btn_success")
        self._btn_dl_det.setEnabled(False)
        self._btn_dl_det.clicked.connect(lambda: self._download_file("det_annotated.tif"))
        dlv.addWidget(self._btn_dl_det)

        self._btn_dl_det_csv = QPushButton("Save  det_results.csv")
        self._btn_dl_det_csv.setObjectName("btn_success")
        self._btn_dl_det_csv.setEnabled(False)
        self._btn_dl_det_csv.clicked.connect(lambda: self._download_file("det_results.csv"))
        dlv.addWidget(self._btn_dl_det_csv)

        lv.addWidget(grp_dl)

        lv.addStretch()
        h.addWidget(left)

        right = QWidget()
        rv    = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)

        det_bar = QWidget()
        det_bar.setStyleSheet("background:#0e0e1e; border-bottom:1px solid #1e1e38;")
        db = QHBoxLayout(det_bar)
        db.setContentsMargins(12, 6, 12, 6)
        db.setSpacing(10)
        lbl_prev = QLabel("Annotated Preview")
        lbl_prev.setObjectName("lbl_heading")
        db.addWidget(lbl_prev)
        db.addStretch()
        self._lbl_det_count = QLabel("No detections yet")
        self._lbl_det_count.setStyleSheet("color:#ff8c00; font-size:11px; font-weight:bold;")
        db.addWidget(self._lbl_det_count)
        rv.addWidget(det_bar)

        vsplit = QSplitter(Qt.Orientation.Vertical)
        self._det_viewer = ImageViewer()
        vsplit.addWidget(self._det_viewer)

        tbl_wrap = QWidget()
        tbl_wrap.setStyleSheet("background:#0e0e20;")
        tw = QVBoxLayout(tbl_wrap)
        tw.setContentsMargins(8, 6, 8, 6)
        tw.setSpacing(4)
        tbl_hdr = QLabel("Detection Results  —  per-class summary")
        tbl_hdr.setObjectName("lbl_heading")
        tw.addWidget(tbl_hdr)

        self._det_table = QTableWidget(0, 4)
        self._det_table.setHorizontalHeaderLabels(["Class", "Count", "Avg Conf", "Max Conf"])
        self._det_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._det_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._det_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._det_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self._det_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._det_table.setAlternatingRowColors(True)
        self._det_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._det_table.verticalHeader().setVisible(False)
        self._det_table.setFixedHeight(180)
        tw.addWidget(self._det_table)
        vsplit.addWidget(tbl_wrap)
        vsplit.setSizes([500, 220])
        rv.addWidget(vsplit, 1)

        h.addWidget(right, 1)
        return root

    # ── Segmentation panel ────────────────────────────────────────────────────

    def _panel_segmentation(self) -> QWidget:
        root = QWidget()
        h    = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        left = QWidget()
        left.setFixedWidth(290)
        left.setStyleSheet("background:#0e0e1e; border-right:1px solid #1e1e38;")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(12, 14, 12, 12)
        lv.setSpacing(12)

        info = QLabel(
            "SegFormer-B2 semantic segmentation.\n"
            "150 ADE20K classes: road, building, tree,\n"
            "grass, water, car, person, sky and more."
        )
        info.setObjectName("lbl_info")
        info.setWordWrap(True)
        lv.addWidget(info)

        grp_tile = QGroupBox("Tile Size (px)")
        tv = QVBoxLayout(grp_tile)
        tv.setSpacing(6)
        self._combo_seg_tile = QComboBox()
        self._combo_seg_tile.addItems(["256", "512", "1024"])
        self._combo_seg_tile.setCurrentText("512")
        tv.addWidget(self._combo_seg_tile)
        tv.addWidget(self._make_info("512 is the SegFormer native resolution."))
        lv.addWidget(grp_tile)

        grp_alpha = QGroupBox("Overlay Blend (alpha)")
        av = QVBoxLayout(grp_alpha)
        av.setSpacing(6)
        alpha_row = QHBoxLayout()
        self._lbl_alpha_val = QLabel("0.50")
        self._lbl_alpha_val.setStyleSheet("color:#60d0ff; font-weight:bold; min-width:34px;")
        self._slider_alpha = QSlider(Qt.Orientation.Horizontal)
        self._slider_alpha.setObjectName("seg_slider")
        self._slider_alpha.setRange(10, 90)
        self._slider_alpha.setValue(50)
        self._slider_alpha.valueChanged.connect(
            lambda v: self._lbl_alpha_val.setText(f"{v/100:.2f}")
        )
        alpha_row.addWidget(self._slider_alpha)
        alpha_row.addWidget(self._lbl_alpha_val)
        av.addLayout(alpha_row)
        av.addWidget(self._make_info("Higher = more opaque colour overlay."))
        lv.addWidget(grp_alpha)

        grp_prev = QGroupBox("Preview Mode")
        pv = QVBoxLayout(grp_prev)
        pv.setSpacing(6)
        self._combo_seg_preview = QComboBox()
        self._combo_seg_preview.addItems(["Colour overlay", "Pure seg map"])
        self._combo_seg_preview.currentIndexChanged.connect(self._on_seg_preview_mode_changed)
        pv.addWidget(self._combo_seg_preview)
        lv.addWidget(grp_prev)

        self._btn_seg = QPushButton("◈  Run Segmentation")
        self._btn_seg.setObjectName("btn_seg")
        self._btn_seg.setEnabled(False)
        self._btn_seg.clicked.connect(self._on_seg_click)
        lv.addWidget(self._btn_seg)

        grp_seg_prog = QGroupBox("Segmentation Progress")
        spv = QVBoxLayout(grp_seg_prog)
        spv.setSpacing(6)
        self._lbl_seg_stage = QLabel("Idle — run segmentation to begin")
        self._lbl_seg_stage.setObjectName("lbl_seg_stage")
        self._lbl_seg_stage.setWordWrap(True)
        spv.addWidget(self._lbl_seg_stage)
        self._seg_progress = QProgressBar()
        self._seg_progress.setObjectName("seg_bar")
        self._seg_progress.setRange(0, 100)
        self._seg_progress.setValue(0)
        self._seg_progress.setFormat("%v%")
        spv.addWidget(self._seg_progress)
        lv.addWidget(grp_seg_prog)

        grp_seg_dl = QGroupBox("Export")
        sdlv = QVBoxLayout(grp_seg_dl)
        sdlv.setSpacing(6)
        self._btn_dl_seg = QPushButton("Save  seg_labelled.tif")
        self._btn_dl_seg.setObjectName("btn_success")
        self._btn_dl_seg.setEnabled(False)
        self._btn_dl_seg.clicked.connect(lambda: self._download_file("seg_labelled.tif"))
        sdlv.addWidget(self._btn_dl_seg)
        lv.addWidget(grp_seg_dl)

        lv.addStretch()
        h.addWidget(left)

        right = QWidget()
        rv    = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)

        seg_bar = QWidget()
        seg_bar.setStyleSheet("background:#0e0e1e; border-bottom:1px solid #1e1e38;")
        sb = QHBoxLayout(seg_bar)
        sb.setContentsMargins(12, 6, 12, 6)
        sb.setSpacing(10)
        lbl_prev = QLabel("Segmentation Preview")
        lbl_prev.setObjectName("lbl_heading")
        sb.addWidget(lbl_prev)
        sb.addStretch()
        self._lbl_seg_count = QLabel("No results yet")
        self._lbl_seg_count.setStyleSheet("color:#00aaff; font-size:11px; font-weight:bold;")
        sb.addWidget(self._lbl_seg_count)
        rv.addWidget(seg_bar)

        vsplit = QSplitter(Qt.Orientation.Vertical)
        self._seg_viewer = ImageViewer()
        vsplit.addWidget(self._seg_viewer)

        tbl_wrap = QWidget()
        tbl_wrap.setStyleSheet("background:#0e0e20;")
        tw = QVBoxLayout(tbl_wrap)
        tw.setContentsMargins(8, 6, 8, 6)
        tw.setSpacing(4)
        tbl_hdr = QLabel("Class Area Statistics  —  sorted by coverage %")
        tbl_hdr.setObjectName("lbl_heading")
        tw.addWidget(tbl_hdr)

        self._seg_table = QTableWidget(0, 3)
        self._seg_table.setHorizontalHeaderLabels(["Class", "Pixels", "Area %"])
        self._seg_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._seg_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._seg_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._seg_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._seg_table.setAlternatingRowColors(True)
        self._seg_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._seg_table.verticalHeader().setVisible(False)
        self._seg_table.setFixedHeight(200)
        tw.addWidget(self._seg_table)

        vsplit.addWidget(tbl_wrap)
        vsplit.setSizes([460, 240])
        rv.addWidget(vsplit, 1)

        h.addWidget(right, 1)
        return root

    def _make_info(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("lbl_info")
        lbl.setWordWrap(True)
        return lbl

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4 — DOWNLOADS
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
    # TAB 5 — 3D PREVIEW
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
            error    = data.get("error")
            status   = data.get("status",  "")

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
                self._sb.showMessage("Processing complete.  Switch to Tools, Detection, Downloads, or 3D Preview.")
                self._stage_tracker.mark_all_done()

                self._btn_sharpen.setEnabled(True)
                self._btn_gray.setEnabled(True)
                self._btn_heatmap.setEnabled(True)
                self._btn_refresh_files.setEnabled(True)
                self._btn_load_dsm.setEnabled(True)
                self._btn_detect.setEnabled(True)
                self._btn_seg.setEnabled(True)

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
    # OBJECT DETECTION
    # ─────────────────────────────────────────────────────────────────────────

    def _on_detect_click(self):
        if not self._session_id:
            QMessageBox.warning(self, "No Session", "Generate an orthomosaic first.")
            return

        conf      = self._slider_conf.value() / 100.0
        tile_size = int(self._combo_tile.currentText())

        self._btn_detect.setEnabled(False)
        self._det_progress.setValue(0)
        self._lbl_det_stage.setText("Starting detection …")
        self._det_dot.setText("  ⬡ Detection: running …")
        self._det_dot.setStyleSheet("color:#ff8c00; font-size:11px;")
        self._det_table.setRowCount(0)
        self._lbl_det_count.setText("Detecting …")
        self._btn_dl_det.setEnabled(False)
        self._btn_dl_det_csv.setEnabled(False)

        self._det_worker = ODDetectWorker(self._session_id, conf=conf, tile_size=tile_size)
        self._det_worker.progress.connect(self._on_det_progress)
        self._det_worker.done.connect(self._on_det_done)
        self._det_worker.error.connect(self._on_det_error)
        self._start_worker(self._det_worker)

    @pyqtSlot(float, str)
    def _on_det_progress(self, pct: float, stage: str):
        if pct >= 0:
            self._det_progress.setValue(int(pct))
        self._lbl_det_stage.setText(stage)
        self._sb.showMessage(f"[Detection]  {stage}")

    @pyqtSlot(bool, dict)
    def _on_det_done(self, success: bool, stats: dict):
        self._btn_detect.setEnabled(True)

        if not success:
            self._lbl_det_stage.setText("Detection failed — check logs")
            self._lbl_det_stage.setStyleSheet("color:#ff4060; font-weight:bold; font-size:12px;")
            self._det_dot.setText("  ⬡ Detection: failed")
            self._det_dot.setStyleSheet("color:#ff4060; font-size:11px;")
            return

        self._det_progress.setValue(100)
        total = sum(v.get("count", 0) for v in stats.values())
        self._lbl_det_stage.setText(f"Complete — {total} objects detected")
        self._lbl_det_stage.setStyleSheet("color:#ffb060; font-weight:bold; font-size:12px;")
        self._lbl_det_count.setText(f"{total} objects detected")
        self._det_dot.setText(f"  ⬡ Detection: {total} objects")
        self._det_dot.setStyleSheet("color:#40d080; font-size:11px;")

        self._populate_det_table(stats)
        self._btn_dl_det.setEnabled(True)
        self._btn_dl_det_csv.setEnabled(True)

        # FIX: store ref on self to prevent GC before thread finishes
        self._det_preview_fetcher = DetPreviewFetcher(self._session_id)
        self._det_preview_fetcher.ready.connect(self._on_det_preview_ready)
        self._det_preview_fetcher.error.connect(
            lambda e: self._sb.showMessage(f"Det preview error: {e}")
        )
        self._start_worker(self._det_preview_fetcher)

        if self._btn_refresh_files.isEnabled():
            self._refresh_file_list()

        self._sb.showMessage(f"Detection complete — {total} objects found.  Preview loading …")

    def _populate_det_table(self, stats: dict):
        self._det_table.setRowCount(0)
        rows = sorted(stats.items(), key=lambda x: -x[1].get("count", 0))
        for cls_name, info in rows:
            row = self._det_table.rowCount()
            self._det_table.insertRow(row)

            name_item = QTableWidgetItem(cls_name)
            name_item.setForeground(QColor("#ffb060"))
            self._det_table.setItem(row, 0, name_item)

            count_item = QTableWidgetItem(str(info.get("count", 0)))
            count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._det_table.setItem(row, 1, count_item)

            avg_conf  = info.get("avg_confidence", 0)
            avg_item  = QTableWidgetItem(f"{avg_conf:.3f}")
            avg_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            colour = "#40d080" if avg_conf >= 0.6 else "#ffb060" if avg_conf >= 0.4 else "#ff6060"
            avg_item.setForeground(QColor(colour))
            self._det_table.setItem(row, 2, avg_item)

            max_conf  = info.get("max_confidence", 0)
            max_item  = QTableWidgetItem(f"{max_conf:.3f}")
            max_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._det_table.setItem(row, 3, max_item)

    @pyqtSlot(bytes)
    def _on_det_preview_ready(self, data: bytes):
        self._det_viewer.load_bytes(data)
        self._det_viewer.zoom_fit()

    @pyqtSlot(str)
    def _on_det_error(self, msg: str):
        self._btn_detect.setEnabled(True)
        self._lbl_det_stage.setStyleSheet("color:#ff4060; font-weight:bold; font-size:12px;")
        self._lbl_det_stage.setText(f"Error: {msg}")
        self._det_dot.setText("  ⬡ Detection: error")
        self._det_dot.setStyleSheet("color:#ff4060; font-size:11px;")
        self._sb.showMessage(f"Detection error: {msg}")

    # ─────────────────────────────────────────────────────────────────────────
    # SEGMENTATION
    # ─────────────────────────────────────────────────────────────────────────

    def _on_seg_click(self):
        if not self._session_id:
            QMessageBox.warning(self, "No Session", "Generate an orthomosaic first.")
            return

        tile_size = int(self._combo_seg_tile.currentText())
        alpha     = self._slider_alpha.value() / 100.0

        self._btn_seg.setEnabled(False)
        self._seg_progress.setValue(0)
        self._lbl_seg_stage.setText("Starting segmentation …")
        self._seg_table.setRowCount(0)
        self._lbl_seg_count.setText("Running …")
        self._btn_dl_seg.setEnabled(False)

        self._seg_worker = SegWorker(self._session_id, tile_size=tile_size, alpha=alpha)
        self._seg_worker.progress.connect(self._on_seg_progress)
        self._seg_worker.done.connect(self._on_seg_done)
        self._seg_worker.error.connect(self._on_seg_error)
        self._start_worker(self._seg_worker)

    @pyqtSlot(float, str)
    def _on_seg_progress(self, pct: float, stage: str):
        if pct >= 0:
            self._seg_progress.setValue(int(pct))
        self._lbl_seg_stage.setText(stage)
        self._sb.showMessage(f"[Segmentation]  {stage}")

    @pyqtSlot(bool, dict)
    def _on_seg_done(self, success: bool, area_stats: dict):
        self._btn_seg.setEnabled(True)

        if not success:
            self._lbl_seg_stage.setText("Segmentation failed — check logs")
            self._lbl_seg_stage.setStyleSheet("color:#ff4060; font-weight:bold; font-size:12px;")
            self._lbl_seg_count.setText("Failed")
            return

        self._seg_progress.setValue(100)
        n_classes = len(area_stats)
        self._lbl_seg_stage.setText(f"Complete — {n_classes} classes detected")
        self._lbl_seg_stage.setStyleSheet("color:#60d0ff; font-weight:bold; font-size:12px;")
        self._lbl_seg_count.setText(f"{n_classes} classes")

        self._populate_seg_table(area_stats)
        self._btn_dl_seg.setEnabled(True)

        self._fetch_seg_preview()

        if self._btn_refresh_files.isEnabled():
            self._refresh_file_list()

        self._sb.showMessage(f"Segmentation complete — {n_classes} classes found.  Preview loading …")

    def _populate_seg_table(self, area_stats: dict):
        AERIAL_CLASSES = {
            "road", "building", "tree", "grass", "water", "car", "person",
            "sky", "vegetation", "earth", "sand", "sea", "river", "field",
            "path", "parking", "runway", "boat", "truck",
        }
        self._seg_table.setRowCount(0)
        rows = sorted(area_stats.items(), key=lambda x: -x[1].get("area_pct", 0))
        for cls_name, info in rows:
            row = self._seg_table.rowCount()
            self._seg_table.insertRow(row)

            is_aerial = any(k in cls_name.lower() for k in AERIAL_CLASSES)
            fg = QColor("#60d0ff") if is_aerial else QColor("#b0b0d0")

            name_item = QTableWidgetItem(cls_name)
            name_item.setForeground(fg)
            self._seg_table.setItem(row, 0, name_item)

            px_item = QTableWidgetItem(f"{info.get('pixel_count', 0):,}")
            px_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            px_item.setForeground(fg)
            self._seg_table.setItem(row, 1, px_item)

            pct      = info.get("area_pct", 0)
            pct_item = QTableWidgetItem(f"{pct:.2f}%")
            pct_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            colour   = "#60d0ff" if pct >= 10 else "#40a0d0" if pct >= 2 else "#306080"
            pct_item.setForeground(QColor(colour))
            self._seg_table.setItem(row, 2, pct_item)

    def _fetch_seg_preview(self):
        mode = "pure" if self._combo_seg_preview.currentIndex() == 1 else "overlay"
        # FIX: store ref on self to prevent GC before thread finishes
        self._seg_preview_fetcher = SegPreviewFetcher(self._session_id, mode=mode)
        self._seg_preview_fetcher.ready.connect(self._on_seg_preview_ready)
        self._seg_preview_fetcher.error.connect(
            lambda e: self._sb.showMessage(f"Seg preview error: {e}")
        )
        self._start_worker(self._seg_preview_fetcher)

    def _on_seg_preview_mode_changed(self, _idx: int):
        if not self._session_id or not self._btn_dl_seg.isEnabled():
            return
        self._fetch_seg_preview()

    @pyqtSlot(bytes)
    def _on_seg_preview_ready(self, data: bytes):
        self._seg_viewer.load_bytes(data)
        self._seg_viewer.zoom_fit()

    @pyqtSlot(str)
    def _on_seg_error(self, msg: str):
        self._btn_seg.setEnabled(True)
        self._lbl_seg_stage.setStyleSheet("color:#ff4060; font-weight:bold; font-size:12px;")
        self._lbl_seg_stage.setText(f"Error: {msg}")
        self._lbl_seg_count.setText("Error")
        self._sb.showMessage(f"Segmentation error: {msg}")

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
            # FIX: use deleteLater() instead of setParent(None) for proper Qt cleanup
            while self._dl_grid.count():
                item   = self._dl_grid.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()

            if not files:
                lbl = QLabel("No output files available yet.  Run processing first.")
                lbl.setObjectName("lbl_info")
                self._dl_grid.addWidget(lbl, 0, 0, 1, 3)
                return

            for col, text in enumerate(["File", "Size", "Action"]):
                hdr = QLabel(text)
                hdr.setObjectName("lbl_heading")
                self._dl_grid.addWidget(hdr, 0, col)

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
        ext_filter = (
            "GeoTIFF (*.tif *.tiff);;All files (*)"
            if filename.endswith(".tif")
            else "All files (*)"
        )
        save_path, _ = QFileDialog.getSaveFileName(
            self, f"Save {filename}", filename, ext_filter,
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
        # FIX: _poller is now always initialised in __init__ so no hasattr needed,
        # but guard kept for safety if subclasses skip super().__init__
        if self._poller is not None and self._poller.isRunning():
            self._poller.stop()
        if self._det_worker is not None and self._det_worker.isRunning():
            self._det_worker.stop()
        if self._seg_worker is not None and self._seg_worker.isRunning():
            self._seg_worker.stop()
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
# ENTRY POINT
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