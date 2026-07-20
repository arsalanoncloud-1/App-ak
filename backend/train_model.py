"""Training script for ISL Recognition Model"""
import numpy as np
import os
import json
import threading
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Optional

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard, Callback
from tensorflow.keras.utils import to_categorical

from lstm_model import ISLModel
from data_manager import DataManager
from isl_config import ISL_WORDS, MODEL_CONFIG

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR = Path(__file__).parent / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# Global training state
TRAINING_STATE = {
    "status": "idle",  # idle, running, completed, failed
    "current_epoch": 0,
    "total_epochs": 0,
    "loss": 0.0,
    "accuracy": 0.0,
    "val_loss": 0.0,
    "val_accuracy": 0.0,
    "history": [],
    "message": "",
    "started_at": None,
    "completed_at": None,
    "dataset_size": 0,
    "num_classes": 0
}

training_thread = None
training_lock = threading.Lock()


class TrainingProgressCallback(Callback):
    """Callback to update training progress"""
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        with training_lock:
            TRAINING_STATE["current_epoch"] = epoch + 1
            TRAINING_STATE["loss"] = float(logs.get("loss", 0.0))
            TRAINING_STATE["accuracy"] = float(logs.get("accuracy", 0.0))
            TRAINING_STATE["val_loss"] = float(logs.get("val_loss", 0.0))
            TRAINING_STATE["val_accuracy"] = float(logs.get("val_accuracy", 0.0))
            TRAINING_STATE["history"].append({
                "epoch": epoch + 1,
                "loss": float(logs.get("loss", 0.0)),
                "accuracy": float(logs.get("accuracy", 0.0)),
                "val_loss": float(logs.get("val_loss", 0.0)),
                "val_accuracy": float(logs.get("val_accuracy", 0.0))
            })


def prepare_dataset(min_samples_per_class: int = 2):
    """Load and prepare training dataset"""
    data_manager = DataManager()
    X, y = [], []
    
    words_with_data = set()
    for rec in data_manager.metadata["recordings"]:
        words_with_data.add(rec["word"])
    
    used_words = []
    for word in ISL_WORDS:
        if word not in words_with_data:
            continue
        recordings = data_manager.get_recordings_by_word(word)
        if len(recordings) < min_samples_per_class:
            continue
        
        used_words.append(word)
        word_idx = len(used_words) - 1
        
        for rec in recordings:
            landmarks = data_manager.load_recording_landmarks(rec["id"])
            
            # Pad or truncate to sequence_length
            if len(landmarks) < MODEL_CONFIG["sequence_length"]:
                padding = np.zeros((MODEL_CONFIG["sequence_length"] - len(landmarks), landmarks.shape[1]))
                landmarks = np.vstack([landmarks, padding])
            else:
                landmarks = landmarks[:MODEL_CONFIG["sequence_length"]]
            
            X.append(landmarks)
            y.append(word_idx)
    
    return np.array(X) if X else np.array([]), np.array(y) if y else np.array([]), used_words


def train_model_background(epochs: int = 50, test_size: float = 0.2):
    """Background training function"""
    global TRAINING_STATE
    
    try:
        with training_lock:
            TRAINING_STATE.update({
                "status": "running",
                "current_epoch": 0,
                "total_epochs": epochs,
                "history": [],
                "message": "Preparing dataset...",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None
            })
        
        # Load data
        X, y, used_words = prepare_dataset()
        
        if len(X) == 0:
            with training_lock:
                TRAINING_STATE["status"] = "failed"
                TRAINING_STATE["message"] = "No training data available. Please collect samples first."
            return
        
        if len(used_words) < 2:
            with training_lock:
                TRAINING_STATE["status"] = "failed"
                TRAINING_STATE["message"] = f"Need at least 2 different words with recordings. Only found: {used_words}"
            return
        
        num_classes = len(used_words)
        y_cat = to_categorical(y, num_classes=num_classes)
        
        with training_lock:
            TRAINING_STATE["dataset_size"] = len(X)
            TRAINING_STATE["num_classes"] = num_classes
            TRAINING_STATE["message"] = f"Training on {len(X)} samples, {num_classes} classes..."
        
        # Split data
        if len(X) >= 5:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y_cat, test_size=test_size, random_state=42
            )
        else:
            X_train, y_train = X, y_cat
            X_val, y_val = X, y_cat
        
        # Build model
        model = ISLModel(num_classes=num_classes)
        model.build_model()
        
        # Callbacks
        callbacks = [
            TrainingProgressCallback(),
            EarlyStopping(
                monitor="val_loss",
                patience=MODEL_CONFIG["early_stopping_patience"],
                restore_best_weights=True
            ),
            ModelCheckpoint(
                str(MODELS_DIR / "isl_model_best.keras"),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=0
            ),
            TensorBoard(log_dir=str(LOGS_DIR))
        ]
        
        # Train
        model.model.fit(
            X_train, y_train,
            batch_size=min(MODEL_CONFIG["batch_size"], len(X_train)),
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=0
        )
        
        # Save model and word list
        model.save_model(str(MODELS_DIR / "isl_model.keras"))
        with open(MODELS_DIR / "trained_words.json", "w") as f:
            json.dump(used_words, f)
        
        with training_lock:
            TRAINING_STATE["status"] = "completed"
            TRAINING_STATE["message"] = f"Training completed successfully! Model saved with {num_classes} classes."
            TRAINING_STATE["completed_at"] = datetime.now(timezone.utc).isoformat()
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        with training_lock:
            TRAINING_STATE["status"] = "failed"
            TRAINING_STATE["message"] = f"Training failed: {str(e)}"


def start_training(epochs: int = 50) -> Dict:
    """Start training in background thread"""
    global training_thread
    
    with training_lock:
        if TRAINING_STATE["status"] == "running":
            return {"success": False, "message": "Training already in progress"}
    
    training_thread = threading.Thread(target=train_model_background, args=(epochs,))
    training_thread.daemon = True
    training_thread.start()
    
    return {"success": True, "message": "Training started"}


def get_training_status() -> Dict:
    """Get current training status"""
    with training_lock:
        return dict(TRAINING_STATE)


def get_trained_words():
    """Get list of trained words"""
    trained_words_file = MODELS_DIR / "trained_words.json"
    if trained_words_file.exists():
        with open(trained_words_file, "r") as f:
            return json.load(f)
    return None
