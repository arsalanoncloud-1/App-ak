# Training Guide for ISL Recognition System

## Overview
This guide explains how to collect data, train the model, and evaluate performance.

## Data Collection

### Step 1: Record Training Samples
1. Open the dashboard
2. Click "START CAMERA"
3. Select a word from the vocabulary
4. Perform the sign 10-20 times
5. System automatically saves landmarks

### Step 2: Verify Data Quality
```bash
curl http://localhost:8001/api/recordings/stats
```

Expected output:
```json
{
  "total_recordings": 1000,
  "unique_words": 100,
  "word_counts": {...}
}
```

### Recommended Samples per Word
- Minimum: 10 samples
- Recommended: 20-30 samples
- Optimal: 50+ samples

## Model Training

### Training Script
Create `/app/backend/train_model.py`:

```python
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from lstm_model import ISLModel
from data_manager import DataManager
from isl_config import ISL_WORDS, MODEL_CONFIG

def prepare_dataset():
    """Load and prepare training dataset"""
    data_manager = DataManager()
    X, y = [], []
    
    for word_idx, word in enumerate(ISL_WORDS):
        recordings = data_manager.get_recordings_by_word(word)
        for rec in recordings:
            landmarks = data_manager.load_recording_landmarks(rec['id'])
            
            # Pad or truncate to sequence_length
            if len(landmarks) < MODEL_CONFIG['sequence_length']:
                padding = np.zeros((MODEL_CONFIG['sequence_length'] - len(landmarks), landmarks.shape[1]))
                landmarks = np.vstack([landmarks, padding])
            else:
                landmarks = landmarks[:MODEL_CONFIG['sequence_length']]
            
            X.append(landmarks)
            y.append(word_idx)
    
    return np.array(X), np.array(y)

def main():
    # Load data
    X, y = prepare_dataset()
    
    # One-hot encode labels
    from tensorflow.keras.utils import to_categorical
    y_cat = to_categorical(y, num_classes=len(ISL_WORDS))
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Build model
    model = ISLModel()
    model.build_model()
    print(model.get_model_summary())
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=MODEL_CONFIG['early_stopping_patience'],
            restore_best_weights=True
        ),
        ModelCheckpoint(
            'models/isl_model_best.keras',
            monitor='val_accuracy',
            save_best_only=True
        ),
        TensorBoard(log_dir='logs')
    ]
    
    # Train
    history = model.train(X_train, y_train, X_val, y_val, callbacks=callbacks)
    
    # Save final model
    model.save_model('models/isl_model.keras')
    print("Training complete!")
    
    # Evaluate
    metrics = model.evaluate(X_val, y_val)
    print(f"Validation Metrics: {metrics}")

if __name__ == "__main__":
    main()
```

### Run Training
```bash
cd /app/backend
python train_model.py
```

### Monitor with TensorBoard
```bash
tensorboard --logdir=/app/backend/logs
```

## Hyperparameter Tuning

### Key Parameters (isl_config.py)
```python
MODEL_CONFIG = {
    "sequence_length": 30,      # Number of frames
    "lstm_units": [128, 128],   # LSTM layer sizes
    "dropout": 0.3,             # Dropout rate
    "learning_rate": 0.001,     # Adam learning rate
    "batch_size": 32,           # Batch size
    "epochs": 100,              # Max epochs
    "early_stopping_patience": 15
}
```

### Tuning Tips
1. **Low accuracy (<60%)**:
   - Increase LSTM units: [256, 256]
   - Collect more training data
   - Reduce dropout to 0.2

2. **Overfitting (train>>val accuracy)**:
   - Increase dropout to 0.4
   - Add more data augmentation
   - Reduce model complexity

3. **Slow training**:
   - Increase batch size to 64
   - Reduce sequence_length to 20
   - Use GRU instead of LSTM

## Data Augmentation

### Augmentation Techniques
```python
def augment_landmarks(landmarks):
    """Apply data augmentation"""
    # Random noise
    noise = np.random.normal(0, 0.01, landmarks.shape)
    augmented = landmarks + noise
    
    # Random time shift
    shift = np.random.randint(-3, 3)
    augmented = np.roll(augmented, shift, axis=0)
    
    # Random scaling
    scale = np.random.uniform(0.9, 1.1)
    augmented = augmented * scale
    
    return augmented
```

## Evaluation

### Evaluation Script
```python
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(model, X_test, y_test):
    # Predictions
    y_pred = model.predict_batch(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # Classification report
    print(classification_report(
        y_true_classes, 
        y_pred_classes,
        target_names=ISL_WORDS
    ))
    
    # Confusion matrix
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm, annot=False, xticklabels=ISL_WORDS, yticklabels=ISL_WORDS)
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    
    # Word Error Rate
    errors = np.sum(y_pred_classes != y_true_classes)
    wer = errors / len(y_test)
    print(f"Word Error Rate: {wer:.2%}")
```

## Model Export

### Export for Production
```python
# Convert to TensorFlow Lite
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_keras_model(model.model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('isl_model.tflite', 'wb') as f:
    f.write(tflite_model)
```

## Troubleshooting

### Issue: Low Accuracy
**Solutions**:
- Collect more diverse training samples
- Increase model capacity
- Add data augmentation
- Verify landmark extraction quality

### Issue: Slow Inference
**Solutions**:
- Reduce sequence_length
- Use model quantization
- Optimize MediaPipe settings
- Use GPU acceleration

### Issue: Poor Real-time Performance
**Solutions**:
- Reduce frame capture rate
- Increase confidence threshold
- Optimize prediction smoothing
- Use lighter model architecture

## Performance Benchmarks

### Target Metrics
- Training Accuracy: >95%
- Validation Accuracy: >85%
- Test Accuracy: >80%
- Real-time FPS: >15 fps
- Inference Latency: <100ms

### Hardware Requirements
- **Minimum**: 4GB RAM, 2-core CPU
- **Recommended**: 8GB RAM, 4-core CPU, webcam
- **Optimal**: 16GB RAM, GPU (CUDA), HD webcam

---

**Next Steps**:
1. Collect training data for all 110 words
2. Train model with collected data
3. Evaluate on test set
4. Deploy trained model
5. Fine-tune based on real-world performance
