# Architecture Documentation

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    ISL Recognition System                    │
└─────────────────────────────────────────────────────────────┘

┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│   Frontend   │◄────►│   Backend    │◄────►│   MongoDB    │
│   (React)    │ HTTP │  (FastAPI)   │ Motor│  (Database)  │
└──────────────┘      └──────────────┘      └──────────────┘
       │                      │
       │                      ├──► MediaPipe (Landmarks)
       │                      ├──► TensorFlow (Model)
       │                      └──► OpenCV (Video)
       │
  ┌────▼─────┐
  │  Webcam  │
  └──────────┘
```

## Component Architecture

### 1. Frontend Layer

#### Components
- **Dashboard**: Main application container
- **VideoFeed**: Webcam capture and display
- **MetricsPanel**: Real-time metrics (FPS, word, confidence)
- **HistoryPanel**: Recognition history display
- **Controls**: Camera and system controls

#### Data Flow
```
Webcam → Canvas → Base64 Frames → Frame Buffer → API Request
         ↓
    Display Video
         ↓
    Update UI (FPS, Word, Confidence)
```

### 2. Backend Layer

#### API Endpoints
```
/api/config              GET    System configuration
/api/landmarks/extract   POST   Extract landmarks from frames
/api/predict            POST   Predict word from landmarks
/api/history            GET    Retrieve history
/api/history            POST   Save recognition
/api/history            DELETE Clear history
/api/recording/save     POST   Save training sample
/api/recordings/stats   GET    Dataset statistics
/api/model/info         GET    Model information
```

#### Processing Pipeline
```
┌──────────────┐
│ Video Frames │
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│ MediaPipe        │
│ Holistic         │
│ - Left Hand      │
│ - Right Hand     │
│ - Pose           │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ Landmark Array   │
│ (30 x 258)       │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ LSTM Model       │
│ Bidirectional    │
│ 2 Layers         │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ Prediction       │
│ Engine           │
│ - Smoothing      │
│ - Deduplication  │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│ Final Word       │
│ + Confidence     │
└──────────────────┘
```

### 3. AI/ML Layer

#### MediaPipe Holistic
```python
Input: RGB Frame (640x480)
Output: {
  left_hand_landmarks: 21 points (x,y,z),
  right_hand_landmarks: 21 points (x,y,z),
  pose_landmarks: 33 points (x,y,z,visibility)
}

Total Features: 21×3 + 21×3 + 33×4 = 258 features/frame
```

#### LSTM Model Architecture
```
Input Layer: (30, 258)
    ↓
Bidirectional LSTM: 128 units, return_sequences=True
    ↓
Dropout: 0.3
    ↓
Bidirectional LSTM: 128 units, return_sequences=False
    ↓
Dropout: 0.3
    ↓
Dense: 128 units, ReLU
    ↓
Dropout: 0.3
    ↓
Dense: 64 units, ReLU
    ↓
Dense: 110 units, Softmax
    ↓
Output: Word probabilities

Total Parameters: ~500K
```

#### Prediction Engine
```python
Prediction Window (size=5)
    ↓
Confidence Filtering (threshold=0.6)
    ↓
Majority Voting
    ↓
Duplicate Removal (threshold=3 frames)
    ↓
Word Output
```

### 4. Database Layer

#### MongoDB Collections

**recognition_history**
```javascript
{
  id: string,
  word: string,
  sentence: string,
  confidence: float,
  timestamp: datetime
}
```

**training_recordings** (File System)
```
data/recordings/
  ├── HELLO_0_landmarks.npy
  ├── HELLO_1_landmarks.npy
  └── ...

data/metadata.json
```

## Technology Stack

### Backend
- **FastAPI**: 0.110.1
- **TensorFlow**: 2.19.1
- **Keras**: 3.15.0
- **MediaPipe**: 0.10.14
- **OpenCV**: 5.0.0
- **Motor**: 3.3.1 (MongoDB async)
- **NumPy**: 2.1.3
- **Scikit-learn**: 1.9.0

### Frontend
- **React**: 19.0.0
- **Axios**: 1.16.0
- **Tailwind CSS**: 3.4.17
- **Radix UI**: (Various components)
- **Phosphor Icons**: 2.1.10
- **Sonner**: 2.0.3 (Toasts)

## Design Patterns

### 1. MVC Pattern
- **Model**: LSTM model, Data manager
- **View**: React components
- **Controller**: FastAPI endpoints

### 2. Observer Pattern
- Frontend polls backend for predictions
- Real-time UI updates based on predictions

### 3. Strategy Pattern
- Prediction smoothing algorithms
- Landmark extraction strategies

### 4. Singleton Pattern
- MediaPipe processor instance
- Model instance
- Database connection

## Performance Optimization

### Frontend
1. **Frame Buffering**: Capture frames at 100ms intervals
2. **Lazy Loading**: Load history on demand
3. **Debouncing**: Limit API calls
4. **Memoization**: Cache configuration

### Backend
1. **Async Processing**: Motor for MongoDB, async FastAPI
2. **Batch Prediction**: Process multiple frames together
3. **Caching**: Cache model predictions
4. **Connection Pooling**: Reuse MediaPipe instance

### Model
1. **Sequence Padding**: Pre-allocate arrays
2. **Batch Inference**: Use model.predict_batch
3. **Model Quantization**: TFLite conversion
4. **GPU Acceleration**: CUDA support

## Security Considerations

### API Security
- CORS configuration
- Input validation (Pydantic models)
- File upload limits
- Rate limiting (to be implemented)

### Data Privacy
- No video storage (only landmarks)
- Configurable data retention
- User consent for recordings
- Anonymized history

## Scalability

### Horizontal Scaling
- Stateless API design
- Load balancer support
- Distributed training
- CDN for frontend

### Vertical Scaling
- GPU utilization
- Multi-threading
- Async I/O
- Memory optimization

## Deployment

### Development
```bash
# Backend
uvicorn server:app --reload --host 0.0.0.0 --port 8001

# Frontend
yarn start
```

### Production
```bash
# Backend
gunicorn server:app -w 4 -k uvicorn.workers.UvicornWorker

# Frontend
yarn build
serve -s build
```

### Docker
```dockerfile
# Backend Dockerfile
FROM python:3.11
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8001"]

# Frontend Dockerfile
FROM node:18
WORKDIR /app
COPY package.json yarn.lock ./
RUN yarn install
COPY . .
RUN yarn build
CMD ["yarn", "start"]
```

## Testing Strategy

### Unit Tests
- Model prediction accuracy
- Landmark extraction
- API endpoint responses

### Integration Tests
- End-to-end recognition flow
- Database operations
- API integration

### Performance Tests
- FPS benchmarks
- Latency measurements
- Load testing

## Monitoring

### Metrics to Track
- Prediction accuracy
- Response times
- FPS (frames per second)
- API request rates
- Error rates
- Model confidence scores

### Logging
- Request/response logs
- Error logs
- Performance logs
- Training logs

---

## Future Architecture Improvements

1. **Microservices**: Separate model serving service
2. **Message Queue**: RabbitMQ/Redis for async processing
3. **Caching Layer**: Redis for predictions
4. **CDN**: Static asset delivery
5. **API Gateway**: Centralized routing
6. **Service Mesh**: Inter-service communication
7. **Auto-scaling**: Kubernetes deployment
8. **Real-time**: WebSocket for live updates
