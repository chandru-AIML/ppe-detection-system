"""
PPE Detection REST API
Built with FastAPI for production deployment

Endpoints:
- GET  /               : Welcome message
- GET  /health         : Health check
- POST /detect/image   : Single image detection
- POST /detect/batch   : Batch image processing
- GET  /stats          : Model statistics
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import cv2
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
import sys

# Import our detector
from src.inference import PPEDetector

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'../logs/api_{datetime.now().strftime("%Y%m%d")}.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# PYDANTIC MODELS (Data Validation Schemas)
# ============================================================================

class Detection(BaseModel):
    """Single detection object"""
    class_name: str = Field(..., alias="class", description="Detected class name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    bbox: List[float] = Field(..., description="Bounding box [x1, y1, x2, y2]")

    class Config:
        populate_by_name = True


class ComplianceStatus(BaseModel):
    """PPE compliance information"""
    total_persons: int = Field(..., ge=0)
    helmets_detected: int = Field(..., ge=0)
    vests_detected: int = Field(..., ge=0)
    masks_detected: int = Field(..., ge=0)
    goggles_detected: int = Field(..., ge=0)
    gloves_detected: int = Field(..., ge=0)
    is_compliant: bool
    missing_ppe: List[str] = Field(default_factory=list)


class DetectionResponse(BaseModel):
    """Response for single image detection"""
    status: str
    timestamp: str
    image_size: List[int]
    detections: List[Detection]
    compliance: ComplianceStatus
    inference_time_ms: float


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    model_loaded: bool
    model_path: str
    uptime_seconds: float


class ModelStats(BaseModel):
    """Model performance statistics"""
    model_name: str
    classes: List[str]
    num_classes: int
    map_50: float
    map_50_95: float
    precision: float
    recall: float


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

# Initialize FastAPI app
app = FastAPI(
    title="PPE Detection API",
    description="Production-ready API for Personal Protective Equipment detection",
    version="1.0.0",
    docs_url="/docs",  # Swagger UI
    redoc_url="/redoc"  # ReDoc UI
)

# CORS Middleware (allows frontend to call this API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# GLOBAL VARIABLES
# ============================================================================

# Model initialization
MODEL_PATH = Path("models/production/best.pt")
DETECTOR = None
START_TIME = datetime.now()

# Model statistics (from your MODEL_CARD.md)
MODEL_STATISTICS = {
    "model_name": "yolov8n.pt",
    "classes": ['glove', 'goggles', 'helmet', 'mask', 'person', 'vest'],
    "num_classes": 6,
    "map_50": 0.8326,
    "map_50_95": 0.4450,
    "precision": 0.8504,
    "recall": 0.8085
}

# ============================================================================
# STARTUP EVENT
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """
    Runs when API starts
    Loads the model into memory
    """
    global DETECTOR

    try:
        logger.info("="*60)
        logger.info("Starting PPE Detection API")
        logger.info("="*60)

        logger.info(f"Loading model from: {MODEL_PATH}")
        DETECTOR = PPEDetector(
            model_path=str(MODEL_PATH),
            conf_threshold=0.5
        )

        logger.info("✓ Model loaded successfully!")
        logger.info(f"✓ API ready to serve requests")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"✗ Failed to load model: {str(e)}")
        logger.error("API will not function properly!")
        raise

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def decode_image(file_bytes: bytes) -> np.ndarray:
    """
    Convert uploaded file bytes to OpenCV image

    Args:
        file_bytes: Raw file bytes

    Returns:
        OpenCV image (numpy array)
    """
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Could not decode image")

    return image


def validate_image_file(filename: str) -> bool:
    """
    Check if uploaded file is a valid image

    Args:
        filename: Name of uploaded file

    Returns:
        True if valid image format
    """
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    ext = Path(filename).suffix.lower()
    return ext in valid_extensions


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", tags=["General"])
async def root():
    """
    Welcome endpoint

    Returns:
        Welcome message with API info
    """
    return {
        "message": "PPE Detection API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "detect_image": "/detect/image",
            "detect_batch": "/detect/batch",
            "stats": "/stats"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    Health check endpoint

    Used by monitoring systems to verify API is alive

    Returns:
        System health status
    """
    uptime = (datetime.now() - START_TIME).total_seconds()

    return HealthResponse(
        status="healthy" if DETECTOR is not None else "unhealthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=DETECTOR is not None,
        model_path=str(MODEL_PATH),
        uptime_seconds=uptime
    )


@app.post("/detect/image", response_model=DetectionResponse, tags=["Detection"])
async def detect_image(
    file: UploadFile = File(..., description="Image file to analyze")
):
    """
    Detect PPE in a single uploaded image

    Args:
        file: Uploaded image file (jpg, png, bmp, webp)

    Returns:
        Detection results with compliance status

    Example:
        curl -X POST "http://localhost:8000/detect/image" \
             -F "file=@construction_site.jpg"
    """

    # Validate model is loaded
    if DETECTOR is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please check server logs."
        )

    # Validate file type
    if not validate_image_file(file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type. Supported: jpg, jpeg, png, bmp, webp"
        )

    try:
        # Read and decode image
        contents = await file.read()
        image = decode_image(contents)

        logger.info(f"Processing image: {file.filename} | Size: {image.shape}")

        # Run detection
        start_time = datetime.now()
        detections = DETECTOR.detect(image)
        compliance = DETECTOR.check_compliance(detections)
        inference_time = (datetime.now() - start_time).total_seconds() * 1000

        logger.info(
            f"Detection complete | Objects: {len(detections)} | "
            f"Compliant: {compliance['is_compliant']} | "
            f"Time: {inference_time:.2f}ms"
        )

        # Format response
        detection_objects = [
            Detection(
                class_name=d['class'],
                confidence=d['confidence'],
                bbox=d['bbox']
            )
            for d in detections
        ]

        compliance_obj = ComplianceStatus(**compliance)

        return DetectionResponse(
            status="success",
            timestamp=datetime.now().isoformat(),
            image_size=list(image.shape),
            detections=detection_objects,
            compliance=compliance_obj,
            inference_time_ms=round(inference_time, 2)
        )

    except ValueError as e:
        logger.error(f"Invalid image: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image: {str(e)}"
        )

    except Exception as e:
        logger.error(f"Detection failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Detection failed: {str(e)}"
        )


@app.post("/detect/batch", tags=["Detection"])
async def detect_batch(
    files: List[UploadFile] = File(..., description="Multiple image files")
):
    """
    Detect PPE in multiple images

    Args:
        files: List of uploaded image files

    Returns:
        Detection results for each image

    Example:
        curl -X POST "http://localhost:8000/detect/batch" \
             -F "files=@image1.jpg" \
             -F "files=@image2.jpg"
    """

    if DETECTOR is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )

    if len(files) > 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 10 images per batch"
        )

    results = []

    for file in files:
        try:
            # Validate file
            if not validate_image_file(file.filename):
                results.append({
                    "filename": file.filename,
                    "status": "error",
                    "error": "Invalid file type"
                })
                continue

            # Process image
            contents = await file.read()
            image = decode_image(contents)

            detections = DETECTOR.detect(image)
            compliance = DETECTOR.check_compliance(detections)

            results.append({
                "filename": file.filename,
                "status": "success",
                "detections_count": len(detections),
                "is_compliant": compliance['is_compliant'],
                "compliance": compliance
            })

        except Exception as e:
            logger.error(f"Failed to process {file.filename}: {str(e)}")
            results.append({
                "filename": file.filename,
                "status": "error",
                "error": str(e)
            })

    return {
        "status": "completed",
        "total_images": len(files),
        "results": results
    }


@app.get("/stats", response_model=ModelStats, tags=["Model Info"])
async def get_model_stats():
    """
    Get model performance statistics

    Returns:
        Model metadata and performance metrics
    """
    return ModelStats(**MODEL_STATISTICS)


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Handle 404 errors"""
    return JSONResponse(
        status_code=404,
        content={
            "error": "Endpoint not found",
            "message": "Please check API documentation at /docs"
        }
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": "Please check server logs"
        }
    )


# ============================================================================
# MAIN (for direct execution)
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    # Run the API
    uvicorn.run(
        "app:app",
        host="0.0.0.0",  # Listen on all network interfaces
        port=8000,       # Port number
        reload=True,     # Auto-reload on code changes (dev only)
        log_level="info"
    )