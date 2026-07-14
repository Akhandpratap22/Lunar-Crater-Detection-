from __future__ import annotations

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uuid
import shutil
import os

from app.ml.inference import detect_craters
from app.ml.topography import calculate_depth_and_psr

app = FastAPI(title="Crater Depth and Topography Analysis (PSRs) Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProcessResponse(BaseModel):
    job_id: str
    stages: dict
    summary: dict


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/process-dem", response_model=ProcessResponse)
async def process_dem(dem_file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, f"{job_id}_{dem_file.filename}")
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(dem_file.file, buffer)
            
        stages = {
            "ingest_preprocess": "completed",
            "crater_detection": "processing",
            "depth_estimation": "pending",
            "psr_detection": "pending",
            "postprocess_exports": "pending",
        }
        
        # 1. Crater Detection
        craters = detect_craters(temp_path)
        stages["crater_detection"] = "completed"
        
        # 2. Depth Estimation & PSR
        stages["depth_estimation"] = "processing"
        stages["psr_detection"] = "processing"
        
        results = calculate_depth_and_psr(temp_path, craters)
        
        stages["depth_estimation"] = "completed"
        stages["psr_detection"] = "completed"
        stages["postprocess_exports"] = "completed"
        
        summary = {
            "filename": dem_file.filename,
            "craters_detected": len(results),
            "depth_estimates": results,
            "psr_shadow_tiles": sum(1 for r in results if r.get("is_psr", False)),
            "message": "Processed successfully using the DL pipeline."
        }
        
    except Exception as e:
        stages = {"error": str(e)}
        summary = {"message": f"Failed to process DEM: {str(e)}"}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return ProcessResponse(job_id=job_id, stages=stages, summary=summary)
