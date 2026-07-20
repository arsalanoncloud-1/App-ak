from fastapi import FastAPI, APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
import tempfile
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
import train_model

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

# Try to load trained model, else build default
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def load_or_build_model():
    """Load trained model if exists, else build default"""
    global isl_model
    model_path = MODELS_DIR / "isl_model.keras"
    trained_words = train_model.get_trained_words()
    
    if model_path.exists() and trained_words:
        try:
            isl_model = ISLModel(num_classes=len(trained_words))
            isl_model.load_model(str(model_path))
            logger.info(f"Loaded trained model with {len(trained_words)} classes")
            return trained_words
        except Exception as e:
            logger.warning(f"Could not load trained model: {e}")
    
    isl_model = ISLModel()
    isl_model.build_model()
    logger.info("Built new untrained model")
    return ISL_WORDS

CURRENT_WORDS = load_or_build_model()
prediction_engine = PredictionEngine(isl_model)


class LandmarkExtractionRequest(BaseModel):
    frames: List[str]
    include_structured: bool = False


class PredictionRequest(BaseModel):
    landmarks: List[List[float]]


class RecordingRequest(BaseModel):
    word: str
    landmarks: List[List[float]]


class TrainingRequest(BaseModel):
    epochs: int = 50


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


def landmarks_to_structured(results):
    """Convert MediaPipe results to structured format for frontend rendering"""
    structured = {
        "left_hand": [],
        "right_hand": [],
        "pose": []
    }
    
    if results.left_hand_landmarks:
        for lm in results.left_hand_landmarks.landmark:
            structured["left_hand"].append({"x": lm.x, "y": lm.y, "z": lm.z})
    
    if results.right_hand_landmarks:
        for lm in results.right_hand_landmarks.landmark:
            structured["right_hand"].append({"x": lm.x, "y": lm.y, "z": lm.z})
    
    if results.pose_landmarks:
        for lm in results.pose_landmarks.landmark:
            structured["pose"].append({"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility})
    
    return structured


@api_router.get("/")
async def root():
    return {"message": "ISL Recognition System API", "version": "1.0"}


@api_router.get("/config")
async def get_config():
    return {
        "vocabulary_size": len(ISL_WORDS),
        "vocabulary": ISL_WORDS,
        "sentences": ISL_SENTENCES,
        "model_config": MODEL_CONFIG,
        "total_landmarks": 258,
        "trained_words": train_model.get_trained_words(),
        "current_words": CURRENT_WORDS
    }


@api_router.post("/landmarks/extract")
async def extract_landmarks(request: LandmarkExtractionRequest):
    try:
        all_landmarks = []
        structured_landmarks = []
        
        for frame_b64 in request.frames:
            try:
                img_data = base64.b64decode(frame_b64.split(',')[1] if ',' in frame_b64 else frame_b64)
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                results = mp_processor.extract_landmarks(frame)
                if results:
                    landmarks = mp_processor.landmarks_to_array(results)
                    all_landmarks.append(landmarks.tolist())
                    if request.include_structured:
                        structured_landmarks.append(landmarks_to_structured(results))
            except Exception as e:
                logger.error(f"Error processing frame: {e}")
                continue
        
        if not all_landmarks:
            raise HTTPException(status_code=400, detail="No landmarks extracted")
        
        response = {
            "landmarks": all_landmarks,
            "total_frames": len(all_landmarks),
            "landmarks_shape": [len(all_landmarks), len(all_landmarks[0])]
        }
        if request.include_structured:
            response["structured_landmarks"] = structured_landmarks
        
        return response
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in landmark extraction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post("/predict")
async def predict_sign(request: PredictionRequest):
    try:
        landmarks_array = np.array(request.landmarks)
        
        if len(landmarks_array) < MODEL_CONFIG["sequence_length"]:
            padding = np.zeros((MODEL_CONFIG["sequence_length"] - len(landmarks_array), landmarks_array.shape[1]))
            landmarks_array = np.vstack([landmarks_array, padding])
        elif len(landmarks_array) > MODEL_CONFIG["sequence_length"]:
            landmarks_array = landmarks_array[:MODEL_CONFIG["sequence_length"]]
        
        class_idx, confidence = isl_model.predict(landmarks_array)
        
        # Use current words (may be trained subset or full vocabulary)
        words_list = CURRENT_WORDS
        if class_idx >= len(words_list):
            class_idx = 0
        
        predicted_word = words_list[class_idx]
        
        all_preds = isl_model.predict_batch(np.expand_dims(landmarks_array, axis=0))[0]
        top_5_indices = np.argsort(all_preds)[-5:][::-1]
        all_predictions = {words_list[i]: float(all_preds[i]) for i in top_5_indices if i < len(words_list)}
        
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
    try:
        landmarks_array = np.array(request.landmarks)
        recording_id = data_manager.save_recording(request.word, landmarks_array)
        stats = data_manager.get_dataset_statistics()
        
        return {
            "recording_id": recording_id,
            "word": request.word,
            "num_frames": len(landmarks_array),
            "total_samples_for_word": stats["word_counts"].get(request.word, 0),
            "message": "Recording saved successfully"
        }
    except Exception as e:
        logger.error(f"Error saving recording: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get("/recordings/stats")
async def get_recording_stats():
    try:
        stats = data_manager.get_dataset_statistics()
        return stats
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get("/model/info")
async def get_model_info():
    try:
        trained_words = train_model.get_trained_words()
        return {
            "num_classes": len(CURRENT_WORDS),
            "sequence_length": MODEL_CONFIG["sequence_length"],
            "model_architecture": "Bidirectional LSTM",
            "input_shape": [MODEL_CONFIG["sequence_length"], 258],
            "total_parameters": isl_model.model.count_params() if isl_model.model else 0,
            "is_trained": trained_words is not None,
            "trained_words_count": len(trained_words) if trained_words else 0
        }
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post("/training/start")
async def start_training(request: TrainingRequest):
    try:
        result = train_model.start_training(epochs=request.epochs)
        return result
    except Exception as e:
        logger.error(f"Error starting training: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get("/training/status")
async def get_training_status():
    try:
        status = train_model.get_training_status()
        
        # Reload model if training just completed
        global CURRENT_WORDS
        if status["status"] == "completed":
            trained_words = train_model.get_trained_words()
            if trained_words and trained_words != CURRENT_WORDS:
                CURRENT_WORDS = load_or_build_model()
        
        return status
    except Exception as e:
        logger.error(f"Error getting training status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post("/training/reload_model")
async def reload_model():
    """Reload trained model"""
    try:
        global CURRENT_WORDS, prediction_engine
        CURRENT_WORDS = load_or_build_model()
        prediction_engine = PredictionEngine(isl_model)
        return {"success": True, "num_classes": len(CURRENT_WORDS)}
    except Exception as e:
        logger.error(f"Error reloading model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post("/video/upload")
async def upload_video(file: UploadFile = File(...)):
    """Process uploaded video file and return predictions"""
    tmp_path = None
    try:
        # Save uploaded file to temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            content = await file.read()
            if len(content) == 0:
                raise HTTPException(status_code=400, detail="Empty file uploaded")
            if len(content) > 50 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="File too large (max 50MB)")
            tmp.write(content)
            tmp_path = tmp.name
        
        # Extract frames
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        
        all_landmarks = []
        frame_count = 0
        max_frames = 300  # Limit to 10 seconds at 30fps
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Sample every 3rd frame for speed
            if frame_count % 3 == 0:
                results = mp_processor.extract_landmarks(frame)
                if results:
                    landmarks = mp_processor.landmarks_to_array(results)
                    all_landmarks.append(landmarks)
            
            frame_count += 1
        
        cap.release()
        
        if len(all_landmarks) < 5:
            raise HTTPException(status_code=400, detail="Not enough landmarks extracted from video")
        
        # Process in sliding windows for continuous prediction
        seq_len = MODEL_CONFIG["sequence_length"]
        predictions = []
        
        for i in range(0, len(all_landmarks) - seq_len + 1, seq_len // 2):
            window = np.array(all_landmarks[i:i + seq_len])
            if len(window) < seq_len:
                padding = np.zeros((seq_len - len(window), window.shape[1]))
                window = np.vstack([window, padding])
            
            class_idx, confidence = isl_model.predict(window)
            words_list = CURRENT_WORDS
            if class_idx < len(words_list):
                predictions.append({
                    "word": words_list[class_idx],
                    "confidence": float(confidence),
                    "frame_start": i,
                    "frame_end": i + seq_len
                })
        
        # Build sentence from unique consecutive predictions
        sentence_words = []
        last_word = None
        for pred in predictions:
            if pred["word"] != last_word and pred["confidence"] > 0.4:
                sentence_words.append(pred["word"])
                last_word = pred["word"]
        
        return {
            "total_frames_processed": frame_count,
            "landmarks_extracted": len(all_landmarks),
            "predictions": predictions,
            "sentence": " ".join(sentence_words),
            "unique_words": list(set(sentence_words))
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing video: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


@api_router.post("/history", response_model=RecognitionHistory)
async def create_history(input: RecognitionHistoryCreate):
    history_dict = input.model_dump()
    history_obj = RecognitionHistory(**history_dict)
    
    doc = history_obj.model_dump()
    doc['timestamp'] = doc['timestamp'].isoformat()
    
    _ = await db.recognition_history.insert_one(doc)
    return history_obj


@api_router.get("/history", response_model=List[RecognitionHistory])
async def get_history():
    history_items = await db.recognition_history.find({}, {"_id": 0}).sort("timestamp", -1).limit(50).to_list(50)
    
    for item in history_items:
        if isinstance(item['timestamp'], str):
            item['timestamp'] = datetime.fromisoformat(item['timestamp'])
    
    return history_items


@api_router.delete("/history")
async def clear_history():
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
