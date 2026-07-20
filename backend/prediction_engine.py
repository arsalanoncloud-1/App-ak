"""Prediction Engine with Smoothing and Sentence Formation"""
import numpy as np
from collections import deque, Counter
from typing import List, Tuple, Optional
import logging
from isl_config import ISL_WORDS, ISL_SENTENCES

logger = logging.getLogger(__name__)

class PredictionEngine:
    def __init__(self, model, window_size: int = 5, confidence_threshold: float = 0.6):
        self.model = model
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold
        self.prediction_window = deque(maxlen=window_size)
        self.word_history = []
        self.last_predicted_word = None
        self.same_word_count = 0
        self.duplicate_threshold = 3
    
    def add_prediction(self, class_idx: int, confidence: float) -> Optional[str]:
        """Add prediction to window and return smoothed result"""
        self.prediction_window.append((class_idx, confidence))
        
        # Need minimum predictions in window
        if len(self.prediction_window) < 3:
            return None
        
        # Get most common prediction in window with high confidence
        high_conf_predictions = [
            idx for idx, conf in self.prediction_window 
            if conf >= self.confidence_threshold
        ]
        
        if not high_conf_predictions:
            return None
        
        # Get most common prediction
        most_common = Counter(high_conf_predictions).most_common(1)[0]
        predicted_idx = most_common[0]
        predicted_word = ISL_WORDS[predicted_idx]
        
        # Duplicate removal logic
        if predicted_word == self.last_predicted_word:
            self.same_word_count += 1
            if self.same_word_count < self.duplicate_threshold:
                return None
        else:
            self.same_word_count = 0
            self.last_predicted_word = predicted_word
        
        return predicted_word
    
    def add_word_to_history(self, word: str):
        """Add word to recognition history"""
        self.word_history.append(word)
    
    def form_sentence(self) -> Optional[str]:
        """Form sentence from word history"""
        if len(self.word_history) < 2:
            return None
        
        # Get last N words
        recent_words = self.word_history[-10:]
        sentence = " ".join(recent_words)
        
        # Check if matches any predefined sentence
        for predefined in ISL_SENTENCES:
            if predefined in sentence:
                return predefined
        
        return sentence
    
    def get_sentence_confidence(self, sentence: str) -> float:
        """Calculate sentence confidence based on matching"""
        if sentence in ISL_SENTENCES:
            return 0.95
        return 0.7
    
    def reset(self):
        """Reset prediction engine"""
        self.prediction_window.clear()
        self.word_history.clear()
        self.last_predicted_word = None
        self.same_word_count = 0
    
    def get_current_sentence(self) -> str:
        """Get current sentence from word history"""
        return " ".join(self.word_history) if self.word_history else ""
