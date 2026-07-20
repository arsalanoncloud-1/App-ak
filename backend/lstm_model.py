"""LSTM Model for ISL Recognition"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from typing import List, Tuple
import logging
from isl_config import ISL_WORDS, MODEL_CONFIG, TOTAL_LANDMARKS

logger = logging.getLogger(__name__)

class ISLModel:
    def __init__(self, num_classes: int = None):
        self.num_classes = num_classes or len(ISL_WORDS)
        self.model = None
        self.sequence_length = MODEL_CONFIG["sequence_length"]
        self.input_shape = (self.sequence_length, TOTAL_LANDMARKS)
    
    def build_model(self):
        """Build Bidirectional LSTM model"""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # First Bidirectional LSTM layer
            layers.Bidirectional(
                layers.LSTM(
                    MODEL_CONFIG["lstm_units"][0],
                    return_sequences=True,
                    activation='relu'
                )
            ),
            layers.Dropout(MODEL_CONFIG["dropout"]),
            
            # Second Bidirectional LSTM layer
            layers.Bidirectional(
                layers.LSTM(
                    MODEL_CONFIG["lstm_units"][1],
                    return_sequences=False,
                    activation='relu'
                )
            ),
            layers.Dropout(MODEL_CONFIG["dropout"]),
            
            # Dense layers
            layers.Dense(128, activation='relu'),
            layers.Dropout(MODEL_CONFIG["dropout"]),
            layers.Dense(64, activation='relu'),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=MODEL_CONFIG["learning_rate"]),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        self.model = model
        logger.info(f"Model built successfully with {self.num_classes} classes")
        return model
    
    def get_model_summary(self) -> str:
        """Get model architecture summary"""
        if self.model is None:
            self.build_model()
        
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return "\n".join(summary_list)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              callbacks: List = None) -> keras.callbacks.History:
        """Train the model"""
        if self.model is None:
            self.build_model()
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        history = self.model.fit(
            X_train, y_train,
            batch_size=MODEL_CONFIG["batch_size"],
            epochs=MODEL_CONFIG["epochs"],
            validation_data=validation_data,
            callbacks=callbacks or [],
            verbose=1
        )
        
        return history
    
    def predict(self, X: np.ndarray) -> Tuple[int, float]:
        """Predict class for a single sequence"""
        if self.model is None:
            raise ValueError("Model not built or loaded")
        
        # Ensure input shape is correct
        if len(X.shape) == 2:
            X = np.expand_dims(X, axis=0)
        
        predictions = self.model.predict(X, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        return predicted_class, confidence
    
    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """Predict classes for a batch of sequences"""
        if self.model is None:
            raise ValueError("Model not built or loaded")
        
        return self.model.predict(X, verbose=0)
    
    def save_model(self, filepath: str):
        """Save model to file"""
        if self.model is None:
            raise ValueError("Model not built")
        
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model from file"""
        self.model = keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Evaluate model on test data"""
        if self.model is None:
            raise ValueError("Model not built or loaded")
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        return {
            "loss": float(results[0]),
            "accuracy": float(results[1]),
            "top_k_accuracy": float(results[2])
        }
