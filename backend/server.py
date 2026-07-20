from fastapi import FastAPI, APIRouter, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime, timezone
import numpy as np
import cv2
import base64

from mediapipe_processor import MediaPipeProcessor
from lstm_model import ISLModel
from prediction_engine import PredictionEngine
from data_manager import DataManager
from isl_config import ISL_WORDS, ISL_SENTENCES, MODEL_CONFIG

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

app = FastAPI()
api_router = APIRouter(prefix="/api")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

mp_processor = MediaPipeProcessor()
isl_model = ISLModel()
data_manager = DataManager()

try:
    model_path = ROOT_DIR / "models" / "isl_model.keras"
    if model_path.exists():
        isl_model.load_model(str(model_path))
        logger.info("Loaded existing model")
    else:
        isl_model.build_model()
        logger.info("Built new model")
except Exception as e:
    logger.warning(f"Could not load model: {e}. Building new model.")
    isl_model.build_model()

prediction_engine = PredictionEngine(isl_model)

class FrameData(BaseModel):
    frame: str
    timestamp: float

class LandmarkExtractionRequest(BaseModel):
    frames: List[str]

class LandmarkExtractionResponse(BaseModel):
    landmarks: List[List[float]]
    total_frames: int
    landmarks_shape: List[int]

class PredictionRequest(BaseModel):
    landmarks: List[List[float]]

class PredictionResponse(BaseModel):
    predicted_word: str
    confidence: float
    class_index: int
    all_predictions: Optional[Dict[str, float]] = None

class RecordingRequest(BaseModel):
    word: str
    landmarks: List[List[float]]

class RecordingResponse(BaseModel):
    recording_id: str
    word: str
    num_frames: int
    message: str

class RecognitionHistory(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    word: str
    sentence: str
    confidence: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class RecognitionHistoryCreate(BaseModel):
    word: str
    sentence: str
    confidence: float

@api_router.get("/")
async def root():
    return {"message": "ISL Recognition System API", "version": "1.0"}

@api_router.get("/config")
async def get_config():
    """Get system configuration"""
    return {
        "vocabulary_size": len(ISL_WORDS),
        "vocabulary": ISL_WORDS,
        "sentences": ISL_SENTENCES,
        "model_config": MODEL_CONFIG,
        "total_landmarks": 258
    }

@api_router.post("/landmarks/extract")
async def extract_landmarks(request: LandmarkExtractionRequest):
    """Extract landmarks from base64 encoded frames"""
    try:
        all_landmarks = []
        
        for frame_b64 in request.frames:
            try:
                img_data = base64.b64decode(frame_b64.split(',')[1] if ',' in frame_b64 else frame_b64)
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                results = mp_processor.extract_landmarks(frame)
                if results:
                    landmarks = mp_processor.landmarks_to_array(results)
                    all_landmarks.append(landmarks.tolist())
            except Exception as e:
                logger.error(f"Error processing frame: {e}")
                continue
        
        if not all_landmarks:
            raise HTTPException(status_code=400, detail="No landmarks extracted")
        
        return {
            "landmarks": all_landmarks,
            "total_frames": len(all_landmarks),
            "landmarks_shape": [len(all_landmarks), len(all_landmarks[0])]
        }
    except Exception as e:
        logger.error(f"Error in landmark extraction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/predict")
async def predict_sign(request: PredictionRequest):
    """Predict ISL sign from landmarks"""
    try:
        landmarks_array = np.array(request.landmarks)
        
        if len(landmarks_array) < MODEL_CONFIG["sequence_length"]:
            padding = np.zeros((MODEL_CONFIG["sequence_length"] - len(landmarks_array), landmarks_array.shape[1]))
            landmarks_array = np.vstack([landmarks_array, padding])
        elif len(landmarks_array) > MODEL_CONFIG["sequence_length"]:
            landmarks_array = landmarks_array[:MODEL_CONFIG["sequence_length"]]
        
        class_idx, confidence = isl_model.predict(landmarks_array)
        predicted_word = ISL_WORDS[class_idx]
        
        all_preds = isl_model.predict_batch(np.expand_dims(landmarks_array, axis=0))[0]
        top_5_indices = np.argsort(all_preds)[-5:][::-1]
        all_predictions = {ISL_WORDS[i]: float(all_preds[i]) for i in top_5_indices}
        
        return {
            "predicted_word": predicted_word,
            "confidence": confidence,
            "class_index": int(class_idx),
            "all_predictions": all_predictions
        }
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/recording/save")
async def save_recording(request: RecordingRequest):
    """Save a recording for training"""
    try:
        landmarks_array = np.array(request.landmarks)
        recording_id = data_manager.save_recording(request.word, landmarks_array)
        
        return {
            "recording_id": recording_id,
            "word": request.word,
            "num_frames": len(landmarks_array),
            "message": "Recording saved successfully"
        }
    except Exception as e:
        logger.error(f"Error saving recording: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/recordings/stats")
async def get_recording_stats():
    """Get dataset statistics"""
    try:
        stats = data_manager.get_dataset_statistics()
        return stats
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/model/info")
async def get_model_info():
    """Get model information"""
    try:
        return {
            "num_classes": len(ISL_WORDS),
            "sequence_length": MODEL_CONFIG["sequence_length"],
            "model_architecture": "Bidirectional LSTM",
            "input_shape": [MODEL_CONFIG["sequence_length"], 258],
            "total_parameters": isl_model.model.count_params() if isl_model.model else 0
        }
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/history", response_model=RecognitionHistory)
async def create_history(input: RecognitionHistoryCreate):
    """Save recognition history"""
    history_dict = input.model_dump()
    history_obj = RecognitionHistory(**history_dict)
    
    doc = history_obj.model_dump()
    doc['timestamp'] = doc['timestamp'].isoformat()
    
    _ = await db.recognition_history.insert_one(doc)
    return history_obj

@api_router.get("/history", response_model=List[RecognitionHistory])
async def get_history():
    """Get recognition history"""
    history_items = await db.recognition_history.find({}, {"_id": 0}).sort("timestamp", -1).limit(50).to_list(50)
    
    for item in history_items:
        if isinstance(item['timestamp'], str):
            item['timestamp'] = datetime.fromisoformat(item['timestamp'])
    
    return history_items

@api_router.delete("/history")
async def clear_history():
    """Clear recognition history"""
    result = await db.recognition_history.delete_many({})
    return {"deleted_count": result.deleted_count}

app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
    mp_processor.close()
