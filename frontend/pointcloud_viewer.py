"""
frontend/pointcloud_viewer.py
Lightweight 3D point-cloud viewer for WebODM/ODM outputs, using
pyqtgraph.opengl — no Potree/WebGL/Chromium dependency, no live WebODM
server required.

Designed for integrated-GPU laptops: a raw ODM point cloud (commonly
5-50M+ points) is too much for a naive GL scatter render on iGPU, since
there's no octree/LOD streaming like Potree does. Instead, this loads
the file, voxel-decimates it down to a fixed target point budget
(default 400k), and renders that as a static GLScatterPlotItem.

Supports:
    - georeferenced_model.las  (preferred: has RGB, proper precision)
    - georeferenced_model.ply  (fallback)

Usage (drop into any QVBoxLayout):
    viewer = PointCloudViewer()
    layout.addWidget(viewer)
    viewer.load_point_cloud("/path/to/georeferenced_model.las")

Requires:
    pip install pyqtgraph PyOpenGL PyOpenGL_accelerate laspy
    (plyfile only needed if loading .ply files)
"""

import numpy as np
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QSlider, QSizePolicy, QFrame, QComboBox,
)

try:
    import pyqtgraph.opengl as gl
    from pyqtgraph.opengl import GLViewWidget
    _HAS_GL = True
except ImportError:
    _HAS_GL = False


# ─────────────────────────────────────────────────────────────────────────────
# VOXEL DECIMATION
# ─────────────────────────────────────────────────────────────────────────────

def voxel_decimate(xyz: np.ndarray, voxel_size: float, mins: np.ndarray) -> np.ndarray:
    """Return indices of one representative point per occupied voxel.

    Uses a hash-and-scatter approach (np.minimum.at) rather than sorting,
    since sorting tens of millions of rows is the dominant cost of a
    naive groupby/unique-based dedup. Hash collisions can rarely merge
    two distinct voxels into one bucket; for a visual decimation this is
    an acceptable trade for ~5-6x speed.
    """
    n = len(xyz)
    idx = np.floor((xyz - mins) / voxel_size).astype(np.int64)
    key = (
        idx[:, 0] * 73856093
        ^ idx[:, 1] * 19349663
        ^ idx[:, 2] * 83492791
    )
    table_size = max(n * 2, 1 << 21)
    bucket = (key % table_size).astype(np.int64)

    rep = np.full(table_size, n, dtype=np.int64)   # n = "unset" sentinel
    np.minimum.at(rep, bucket, np.arange(n, dtype=np.int64))
    return rep[rep < n]


def decimate_to_target(
    xyz: np.ndarray,
    target_points: int = 400_000,
    refine_passes: int = 2,
) -> np.ndarray:
    """Voxel-decimate xyz down to ~target_points, returning chosen indices.

    Point clouds are a thin surface in 3D, not a filled volume, so a
    voxel-size guess based on bounding-box VOLUME badly overestimates
    sparsity (off by ~2-3x in testing). Guessing from the XY footprint
    AREA instead, then refining via the fact that point count scales
    roughly as 1/voxel_size^2 for a surface-like cloud, converges to
    within ~2% of the target after 2-3 passes.
    """
    n = len(xyz)
    if n <= target_points:
        return np.arange(n)

    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)
    extent = maxs - mins
    footprint_area = max(extent[0] * extent[1], 1e-6)
    voxel_size = float(np.sqrt(footprint_area / target_points))

    chosen = np.arange(n)
    for _ in range(max(1, refine_passes + 1)):
        chosen = voxel_decimate(xyz, voxel_size, mins)
        ratio = len(chosen) / target_points
        if ratio <= 0:
            break
        voxel_size *= np.sqrt(ratio)

    return chosen


# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND LOADER
# ─────────────────────────────────────────────────────────────────────────────

class _PointCloudLoader(QThread):
    ready = pyqtSignal(np.ndarray, np.ndarray)   # (xyz, rgba float32 0-1)
    progress = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, path: str, target_points: int = 400_000):
        super().__init__()
        self.path = path
        self.target_points = target_points

    def run(self):
        try:
            suffix = Path(self.path).suffix.lower()
            if suffix == ".las" or suffix == ".laz":
                xyz, rgb = self._read_las(self.path)
            elif suffix == ".ply":
                xyz, rgb = self._read_ply(self.path)
            else:
                raise ValueError(f"Unsupported point cloud format: {suffix}")

            self.progress.emit(f"Loaded {len(xyz):,} points, decimating…")

            chosen = decimate_to_target(xyz, self.target_points)
            xyz_d = xyz[chosen]
            rgb_d = rgb[chosen] if rgb is not None else None

            if rgb_d is None:
                # No colour info: colour by elevation (same scheme as DSMViewer)
                z = xyz_d[:, 2]
                z_norm = (z - z.min()) / max(z.max() - z.min(), 1e-6)
                rgba = np.ones((len(xyz_d), 4), dtype=np.float32)
                rgba[:, 0] = np.clip(z_norm * 2, 0, 1)
                rgba[:, 1] = np.clip(1 - np.abs(z_norm - 0.5) * 2, 0, 1)
                rgba[:, 2] = np.clip(1 - z_norm * 2, 0, 1)
            else:
                rgba = np.ones((len(xyz_d), 4), dtype=np.float32)
                rgba[:, :3] = rgb_d.astype(np.float32) / 255.0

            # Recenter to origin (GL coordinates get imprecise far from 0,0,0;
            # real-world UTM-style coords are often in the millions)
            center = xyz_d.mean(axis=0)
            xyz_centered = (xyz_d - center).astype(np.float32)

            self.ready.emit(xyz_centered, rgba)

        except Exception as exc:
            self.error.emit(str(exc))

    @staticmethod
    def _read_las(path: str):
        import laspy

        with laspy.open(path) as f:
            las = f.read()
            xyz = np.column_stack([las.x, las.y, las.z]).astype(np.float64)

            rgb = None
            if "red" in las.point_format.dimension_names:
                # LAS RGB is typically 16-bit (0-65535); rescale to 0-255
                r = np.asarray(las.red, dtype=np.float64)
                g = np.asarray(las.green, dtype=np.float64)
                b = np.asarray(las.blue, dtype=np.float64)
                max_val = max(r.max(), g.max(), b.max(), 1.0)
                scale = 255.0 / max_val if max_val > 255 else 1.0
                rgb = np.column_stack([r, g, b]) * scale
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        return xyz, rgb

    @staticmethod
    def _read_ply(path: str):
        from plyfile import PlyData

        ply = PlyData.read(path)
        vertex = ply["vertex"]
        xyz = np.column_stack(
            [vertex["x"], vertex["y"], vertex["z"]]
        ).astype(np.float64)

        rgb = None
        names = vertex.data.dtype.names
        if "red" in names and "green" in names and "blue" in names:
            rgb = np.column_stack(
                [vertex["red"], vertex["green"], vertex["blue"]]
            ).astype(np.uint8)

        return xyz, rgb


# ─────────────────────────────────────────────────────────────────────────────
# VIEWER WIDGET
# ─────────────────────────────────────────────────────────────────────────────

class PointCloudViewer(QWidget):
    """
    Embeddable 3D point-cloud viewer for ODM/WebODM outputs.

    Loads a .las/.laz/.ply point cloud, voxel-decimates it to a fixed
    point budget (suited for integrated GPUs — no LOD streaming), and
    renders it as a static coloured point cloud.
    """

    POINT_BUDGETS = {
        "Low (150k — fastest)": 150_000,
        "Medium (400k)": 400_000,
        "High (800k — may lag on iGPU)": 800_000,
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scatter = None
        self._loader = None
        self._current_path = None

        vl = QVBoxLayout(self)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)

        if not _HAS_GL:
            msg = QLabel(
                "3D viewer requires pyqtgraph + PyOpenGL:\n\n"
                "  pip install pyqtgraph PyOpenGL PyOpenGL_accelerate"
            )
            msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            msg.setStyleSheet("color:#ff6060; font-size:13px; padding:20px;")
            vl.addWidget(msg)
            return

        # ── Control bar ───────────────────────────────────────────────────
        bar = QWidget()
        bar.setStyleSheet("background:#0e0e1e; border-bottom:1px solid #1e1e38;")
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(10, 5, 10, 5)
        bh.setSpacing(8)

        bh.addWidget(QLabel("Point Cloud Preview"))
        bh.addWidget(_sep())

        bh.addWidget(QLabel("Detail:"))
        self._budget_combo = QComboBox()
        self._budget_combo.addItems(list(self.POINT_BUDGETS.keys()))
        self._budget_combo.setCurrentIndex(1)   # Medium default
        self._budget_combo.currentIndexChanged.connect(self._on_budget_changed)
        bh.addWidget(self._budget_combo)

        bh.addWidget(_sep())

        self._point_size_slider = QSlider(Qt.Orientation.Horizontal)
        self._point_size_slider.setRange(1, 10)
        self._point_size_slider.setValue(3)
        self._point_size_slider.setFixedWidth(100)
        self._point_size_slider.valueChanged.connect(self._on_point_size)
        bh.addWidget(QLabel("Point size:"))
        bh.addWidget(self._point_size_slider)

        bh.addWidget(_sep())

        btn_reset = QPushButton("Reset View")
        btn_reset.clicked.connect(self._reset_camera)
        bh.addWidget(btn_reset)

        bh.addStretch()

        self._lbl_status = QLabel("No point cloud loaded")
        self._lbl_status.setStyleSheet("color:#404080; font-size:11px;")
        bh.addWidget(self._lbl_status)

        vl.addWidget(bar)

        # ── GL viewport ───────────────────────────────────────────────────
        self._gl = GLViewWidget()
        self._gl.setBackgroundColor("#060612")
        self._gl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._gl.setCameraPosition(distance=200, elevation=30, azimuth=225)
        vl.addWidget(self._gl, 1)

        grid = gl.GLGridItem()
        grid.setColor((40, 40, 80, 100))
        self._gl.addItem(grid)

    # ── Public API ────────────────────────────────────────────────────────

    def load_point_cloud(self, path: str, target_points: int = None):
        """Load and display a .las/.laz/.ply point cloud in the background."""
        if not _HAS_GL:
            return

        self._current_path = path
        if target_points is None:
            target_points = self.POINT_BUDGETS[self._budget_combo.currentText()]

        self._lbl_status.setText("Loading point cloud …")
        self._loader = _PointCloudLoader(path, target_points=target_points)
        self._loader.ready.connect(self._on_loaded)
        self._loader.progress.connect(lambda msg: self._lbl_status.setText(msg))
        self._loader.error.connect(self._on_error)
        self._loader.start()

    # ── Internals ─────────────────────────────────────────────────────────

    def _on_loaded(self, xyz: np.ndarray, rgba: np.ndarray):
        if self._scatter is not None:
            self._gl.removeItem(self._scatter)

        size = self._point_size_slider.value() if hasattr(self, "_point_size_slider") else 3
        self._scatter = gl.GLScatterPlotItem(
            pos=xyz, color=rgba, size=size, pxMode=True
        )
        self._gl.addItem(self._scatter)

        self._reset_camera_for(xyz)
        self._lbl_status.setText(f"{len(xyz):,} points displayed")

    def _on_error(self, msg: str):
        self._lbl_status.setText(f"Error: {msg}")

    def _on_budget_changed(self, _index: int):
        if self._current_path:
            self.load_point_cloud(self._current_path)

    def _on_point_size(self, val: int):
        if self._scatter is not None:
            self._scatter.setData(size=val)

    def _reset_camera(self):
        self._gl.setCameraPosition(distance=200, elevation=30, azimuth=225)

    def _reset_camera_for(self, xyz: np.ndarray):
        # Frame the camera distance to the cloud's actual extent, since
        # real-world point clouds vary wildly in scale (a 20m garden plot
        # vs a 2km survey site).
        extent = float(np.max(xyz.max(axis=0) - xyz.min(axis=0)))
        distance = max(extent * 1.5, 5.0)
        self._gl.setCameraPosition(distance=distance, elevation=30, azimuth=225)


def _sep() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.VLine)
    f.setStyleSheet("color:#252545;")
    return f