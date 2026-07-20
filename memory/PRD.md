# Product Requirements Document (PRD)
# Continuous Indian Sign Language Recognition System

## Original Problem Statement
Build a complete Continuous Indian Sign Language (ISL) Recognition System using Deep Learning for a final-year M.Tech/M.E. project. Real-time AI system that recognizes continuous Indian Sign Language sentences using a webcam or uploaded video and translates them into English text.

## Architecture

### Backend (FastAPI + Python 3.11)
- **Server**: `/app/backend/server.py` - FastAPI with /api prefix
- **ISL Config**: `/app/backend/isl_config.py` - 110 words + 50 sentences vocabulary
- **MediaPipe**: `/app/backend/mediapipe_processor.py` - Landmark extraction (258 features/frame)
- **LSTM Model**: `/app/backend/lstm_model.py` - Bidirectional LSTM (128 units x 2 layers)
- **Prediction Engine**: `/app/backend/prediction_engine.py` - Smoothing + duplicate removal
- **Data Manager**: `/app/backend/data_manager.py` - Training data collection
- **Database**: MongoDB via Motor async driver

### Frontend (React 19 + Tailwind)
- **Main App**: `/app/frontend/src/App.js` - Dashboard with camera, metrics, history
- **Design**: Dark theme, Performance Pro + Swiss Brutalism, high-density grid
- **Fonts**: Chivo (headings), JetBrains Mono (metrics), Inter (body)
- **Icons**: Phosphor Icons

## Core Requirements (Static)
1. Continuous ISL sentence recognition
2. Vocabulary of 100+ ISL words (110 implemented)
3. Support 50 predefined ISL sentences
4. MediaPipe Holistic for landmark extraction
5. Bidirectional LSTM for sequence recognition
6. Real-time webcam recognition
7. Video upload support
8. Confidence score, FPS display, prediction smoothing
9. Recognition history + download
10. Modern dashboard with dark theme
11. FastAPI REST API
12. Training pipeline with early stopping, checkpointing, TensorBoard

## User Personas
- **M.Tech/M.E. Student**: Building dissertation project on continuous SLR
- **Sign Language Researchers**: Studying ISL recognition systems
- **Accessibility Developers**: Building tools for deaf community

## What's Been Implemented (2026-02)
✅ Complete backend ML infrastructure
✅ 110 ISL words vocabulary + 50 sentences
✅ Bidirectional LSTM model architecture (110 classes)
✅ MediaPipe landmark extraction pipeline
✅ Prediction engine with smoothing & duplicate removal
✅ FastAPI REST API with all endpoints:
   - GET /api/config, /api/model/info
   - POST /api/landmarks/extract, /api/predict
   - GET/POST/DELETE /api/history
   - POST /api/recording/save, GET /api/recordings/stats
✅ MongoDB integration for recognition history
✅ Professional dark-themed React dashboard
✅ Real-time webcam integration
✅ Live metrics display (FPS, current word, confidence, sentence)
✅ Recognition history panel with download/clear
✅ Camera start/stop controls
✅ Tracing beam animation on active video feed

## Phase 2 Complete (2026-02)
✅ Tab navigation: Recognition, Data Collection, Training, Video Upload
✅ Skeleton overlay canvas on Recognition tab (toggle-able)
✅ Data Collection UI with word selector, search, sample counts
✅ Record button captures 30 frames per sample
✅ Full training pipeline with:
   - Background training thread
   - Real-time progress polling
   - Recharts LineChart for loss/accuracy visualization
   - Auto model reload after training
✅ Video File Upload with:
   - Drag & drop / click to upload
   - 50MB size limit
   - Sliding window prediction across video
   - Sentence formation from predictions
✅ Backend endpoints:
   - POST /api/training/start, GET /api/training/status
   - POST /api/training/reload_model
   - POST /api/video/upload
   - POST /api/landmarks/extract (with include_structured for skeleton)
✅ Testing: 22/22 backend tests passing, all 4 tabs verified end-to-end
✅ Trained sample model with HELLO, HI (2 classes) for demo
✅ Scanline overlay for CV aesthetic
✅ All data-testids for testing
✅ Documentation: README.md, TRAINING_GUIDE.md, ARCHITECTURE.md
✅ Backend tested (11/11 pytest passing)
✅ Frontend tested (end-to-end pipeline verified)

## Prioritized Backlog

### P0 (Deferred - Requires Training Data)
- Actual model training with real ISL data (needs dataset collection)
- Fine-tuned prediction accuracy (currently random due to untrained model)

### P1 (Enhancements)
- Video file upload interface
- Text-to-Speech for recognized sentences
- Data collection UI for recording training samples
- Skeleton visualization overlay on video feed
- Model training UI with progress tracking
- Sentence grammar validation

### P2 (Future Features)
- Expand vocabulary to 500+ words
- Mobile app version
- Multi-user data collection
- Model ensemble for improved accuracy
- Regional ISL dialect support
- Docker deployment configuration
- WebSocket for lower-latency streaming

## Next Tasks
1. Collect training data using webcam recording
2. Train LSTM model with collected data
3. Add video file upload feature
4. Implement Text-to-Speech output
5. Add skeleton overlay visualization on webcam feed
6. Build training dashboard with TensorBoard integration
7. Add evaluation metrics visualization (confusion matrix, F1)

## Testing Status
- **Backend**: 11/11 pytest cases passing (100%)
- **Frontend**: All UI components verified, end-to-end flow working
- **AI/ML**: MediaPipe + TensorFlow + MongoDB verified end-to-end
- **Known Limitation**: Model is untrained, predictions are random but structurally correct
