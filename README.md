# Orthomosaic Generation Platform

A PyQt6 desktop application that generates orthomosaics from drone imagery using OpenDroneMap (ODM).

---

## Prerequisites

- Python 3.10+
- Docker Desktop (must be running)

---

## Installation

```bash
# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS/Linux

# Install dependencies
pip install -r requirements.txt --break-system-packages
```

If `rasterio` fails to install:
- **macOS:** `brew install gdal` then `pip install rasterio`
- **Linux:** `sudo apt install gdal-bin libgdal-dev` then `pip install rasterio`

---

## Ports Used

| Port | Service |
|---|---|
| `3000` | NodeODM (Docker) |
| `8000` | FastAPI backend |

If your Docker container is mapped to a different port, set it before running the app:

```cmd
:: Windows (cmd)
set ODM_PORT=your_port_number

:: Windows (PowerShell)
$env:ODM_PORT="your_port_number"

:: macOS/Linux
export ODM_PORT=your_port_number
```

---

## Step 1 — Start NodeODM

```bash
docker run -ti -p 3000:3000 opendronemap/nodeodm
```

Keep this terminal open while using the app.

---

## Step 2 — Run the app

```bash
python run.py
```

This starts the backend and opens the desktop GUI automatically. Closing the GUI window stops the backend too.

---

## Using the App

1. **Orthomosaic tab** — Upload images, click Generate Orthomosaic, watch live progress
2. **Tools tab** — Apply Sharpen / Grayscale / Heatmap once generation completes
3. **Downloads tab** — Save any output GeoTIFF to disk

---

## Output Files

| File | Description |
|---|---|
| `orthophoto.tif` | The orthomosaic |
| `dsm.tif` | Digital Surface Model |
| `dtm.tif` | Digital Terrain Model |
| `sharpened.tif` | Sharpened version |
| `grayscale.tif` | Grayscale version |
| `heatmap.tif` | False-colour heatmap |

---

## Troubleshooting

**"Backend offline" in the toolbar**
Port 8000 may already be in use. Check:
```cmd
netstat -ano | findstr ":8000"
```

**ODM connection errors**
Confirm NodeODM is still running:
```cmd
docker ps
```

**Checking what's using your ports**
```cmd
netstat -ano | findstr ":3000 :8000"
```

**Find what process owns a PID**
```cmd
tasklist /FI "PID eq YOUR_PID_HERE"
```

**Kill a stuck process on a port**
```cmd
taskkill /PID YOUR_PID_HERE /F
```

**App closes with no error**
Check the terminal window the app was launched from — errors print there.
