"""Data Collection and Management"""
import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class DataManager:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.recordings_dir = self.data_dir / "recordings"
        self.recordings_dir.mkdir(exist_ok=True)
        
        self.metadata_file = self.data_dir / "metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Load metadata from file"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {"recordings": []}
    
    def _save_metadata(self):
        """Save metadata to file"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def save_recording(self, word: str, landmarks: np.ndarray, 
                      video_frames: List = None) -> str:
        """Save a recording with landmarks"""
        timestamp = datetime.now(timezone.utc).isoformat()
        recording_id = f"{word}_{len(self.metadata['recordings'])}"
        
        # Save landmarks
        landmarks_file = self.recordings_dir / f"{recording_id}_landmarks.npy"
        np.save(landmarks_file, landmarks)
        
        # Update metadata
        recording_info = {
            "id": recording_id,
            "word": word,
            "timestamp": timestamp,
            "landmarks_file": str(landmarks_file),
            "num_frames": len(landmarks)
        }
        
        self.metadata["recordings"].append(recording_info)
        self._save_metadata()
        
        logger.info(f"Saved recording: {recording_id}")
        return recording_id
    
    def get_recordings_by_word(self, word: str) -> List[Dict]:
        """Get all recordings for a specific word"""
        return [
            rec for rec in self.metadata["recordings"] 
            if rec["word"] == word
        ]
    
    def load_recording_landmarks(self, recording_id: str) -> np.ndarray:
        """Load landmarks for a recording"""
        recording = next(
            (r for r in self.metadata["recordings"] if r["id"] == recording_id),
            None
        )
        
        if recording is None:
            raise ValueError(f"Recording {recording_id} not found")
        
        return np.load(recording["landmarks_file"])
    
    def get_dataset_statistics(self) -> Dict:
        """Get statistics about the dataset"""
        word_counts = {}
        for rec in self.metadata["recordings"]:
            word = rec["word"]
            word_counts[word] = word_counts.get(word, 0) + 1
        
        return {
            "total_recordings": len(self.metadata["recordings"]),
            "unique_words": len(word_counts),
            "word_counts": word_counts
        }
