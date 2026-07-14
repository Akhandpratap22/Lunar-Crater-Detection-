# 🌕 Lunar Crater Detection & Topography Analysis

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://tensorflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-teal.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg)](https://react.dev)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://docker.com)

> An end-to-end AI-powered system for detecting lunar craters, estimating crater depths, and identifying Permanently Shadowed Regions (PSRs) from satellite DEM data, with a premium React dashboard.

---

## ✨ Features
- **Deep Learning Inference** — U-Net segmentation model with automatic OpenCV contour extraction
- **Depth Estimation** — Elevation delta analysis between crater rim and floor via Rasterio
- **PSR Detection** — Permanently Shadowed Region classification per detected crater
- **FastAPI Backend** — Asynchronous, production-grade REST API with auto-generated Swagger docs
- **Premium React UI** — Dark space-themed dashboard with pipeline stage visualization, metrics, and data table
- **Docker Ready** — Full Docker Compose setup for one-command launch

---

## 🗂 Project Structure
```
crater-depth-topography-psr/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app & /api/process-dem endpoint
│   │   └── ml/
│   │       ├── model.py         # Model loading (U-Net or fallback mock)
│   │       ├── inference.py     # Image preprocessing + prediction + contour extraction
│   │       └── topography.py    # Crater depth & PSR analysis via Rasterio
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Main React app (premium UI)
│   │   └── App.css              # Dark space-themed styles
│   ├── public/index.html
│   └── package.json
├── training/
│   ├── dataset.py               # tf.data pipeline + augmentation
│   ├── model_architecture.py    # U-Net model definition (TensorFlow/Keras)
│   ├── train.py                 # Main training script with callbacks
│   ├── requirements.txt
│   └── README.md                # Training guide
└── docker-compose.yml
```

---

## 🚀 Quick Start

### Option A — Docker Compose (Recommended)
```bash
docker compose up --build
```
- **Frontend:** http://localhost:3000
- **Backend API:** http://localhost:8000
- **Swagger Docs:** http://localhost:8000/docs

### Option B — Run Separately

**Backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm start
```

---

## 🧠 Training Your Own Model

See the dedicated **[Training Guide](training/README.md)** for full instructions.

**Dry-run (test without real data):**
```bash
cd training
pip install -r requirements.txt
python train.py --mock --epochs 3
```

**Train on your dataset:**
```bash
python train.py --data_dir data --epochs 30 --batch_size 16
```
The best model is automatically saved to `backend/app/ml/weights/crater_unet.h5`.

---

## 📡 API Reference

### `GET /health`
Returns `{"status": "ok"}`

### `POST /api/process-dem`
Accepts `multipart/form-data` with field `dem_file`.  
Returns a JSON object with `job_id`, `stages`, and `summary` containing all detected craters with coordinates, radii, depths, and PSR status.

Full interactive API docs available at `http://localhost:8000/docs`.

---

## 🔮 Future Roadmap
- [ ] YOLOv8 object detection for multi-scale crater bounding boxes
- [ ] Grad-CAM explainability heatmap overlay on results
- [ ] 3D Moon globe visualization (Three.js / CesiumJS)
- [ ] PostgreSQL + PostGIS persistence layer
- [ ] GitHub Actions CI/CD pipeline
- [ ] Cloud deployment (AWS ECS / Render)
