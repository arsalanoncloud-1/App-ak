# Continuous Indian Sign Language Recognition System

## Overview
A real-time AI-powered system for recognizing Continuous Indian Sign Language (ISL) using Deep Learning. Built for M.Tech/M.E. final year project.

## Features
- **Real-time Recognition**: Webcam-based continuous ISL recognition
- **100 Word Vocabulary**: Comprehensive ISL vocabulary covering greetings, verbs, objects, places, and more
- **50 Predefined Sentences**: Common everyday sentences in ISL
- **Deep Learning**: Bidirectional LSTM model with MediaPipe Holistic landmarks
- **Live Dashboard**: Professional dark-themed dashboard with real-time metrics
- **Recognition History**: Track and download recognition history
- **High Accuracy**: Confidence scoring and prediction smoothing

## Tech Stack

### Backend
- **Framework**: FastAPI (Python 3.11)
- **Deep Learning**: TensorFlow/Keras 2.19.1
- **Computer Vision**: OpenCV 5.0, MediaPipe 0.10.14
- **Database**: MongoDB (Motor async driver)
- **Landmark Extraction**: MediaPipe Holistic

### Frontend
- **Framework**: React 19.0
- **Styling**: Tailwind CSS 3.4.17
- **UI Components**: Radix UI + Shadcn/UI
- **Icons**: Phosphor Icons
- **Fonts**: Chivo (headings), JetBrains Mono (metrics), Inter (body)

## System Architecture

### Model Architecture
- **Input**: Sequence of 30 frames with 258 landmarks per frame
  - Left hand: 21 landmarks × 3 (x, y, z) = 63 features
  - Right hand: 21 landmarks × 3 = 63 features
  - Pose: 33 landmarks × 4 (x, y, z, visibility) = 132 features
- **Model**: Bidirectional LSTM
  - Layer 1: Bidirectional LSTM (128 units) + Dropout (0.3)
  - Layer 2: Bidirectional LSTM (128 units) + Dropout (0.3)
  - Dense: 128 → 64 → 110 (softmax)
- **Output**: Predicted word with confidence score

### Data Flow
1. Webcam captures video frames
2. MediaPipe extracts hand + pose landmarks
3. Landmarks buffered into sequences of 30 frames
4. LSTM model predicts ISL word
5. Prediction engine smooths results and removes duplicates
6. Sentence formation from word sequence
7. History stored in MongoDB

## Installation

### Backend Setup
```bash
cd backend
pip install -r requirements.txt
python server.py
```

### Frontend Setup
```bash
cd frontend
yarn install
yarn start
```

## API Endpoints

### Configuration
- `GET /api/config` - Get system configuration (vocabulary, sentences, model config)
- `GET /api/model/info` - Get model architecture information

### Recognition
- `POST /api/landmarks/extract` - Extract landmarks from video frames
- `POST /api/predict` - Predict ISL word from landmarks
- `POST /api/history` - Save recognition to history
- `GET /api/history` - Retrieve recognition history
- `DELETE /api/history` - Clear history

### Training Data
- `POST /api/recording/save` - Save recording for training
- `GET /api/recordings/stats` - Get dataset statistics

## ISL Vocabulary (110 Words)

### Greetings (10)
HELLO, HI, GOOD_MORNING, GOOD_AFTERNOON, GOOD_EVENING, GOODBYE, THANK_YOU, SORRY, PLEASE, WELCOME

### Pronouns (10)
I, YOU, HE, SHE, WE, THEY, MY, YOUR, OUR, THEIR

### Verbs (20)
GO, COME, EAT, DRINK, STUDY, LEARN, WORK, READ, WRITE, SLEEP, WAKE, OPEN, CLOSE, SIT, STAND, WALK, RUN, PLAY, BUY, SELL

### Objects (10)
BOOK, PEN, MOBILE, LAPTOP, COMPUTER, BAG, CHAIR, TABLE, DOOR, WINDOW

### Places (10)
HOME, SCHOOL, COLLEGE, OFFICE, HOSPITAL, MARKET, BANK, BUS_STOP, RAILWAY_STATION, AIRPORT

### Food (10)
RICE, WATER, TEA, COFFEE, MILK, BREAD, FRUIT, VEGETABLE, EGG, CHICKEN

### Family (10)
FATHER, MOTHER, BROTHER, SISTER, FRIEND, TEACHER, STUDENT, DOCTOR, ENGINEER, POLICE

### Questions (7)
WHAT, WHERE, WHEN, WHY, WHO, WHICH, HOW

### Numbers (10)
ONE, TWO, THREE, FOUR, FIVE, SIX, SEVEN, EIGHT, NINE, TEN

### Time (3)
TODAY, TOMORROW, YESTERDAY

### Miscellaneous (10)
YES, NO, STOP, START, HELP, WAIT, FINISH, AGAIN, CORRECT, WRONG

## Sample Sentences (50)

1. HELLO HOW ARE YOU
2. I AM FINE
3. THANK YOU
4. PLEASE HELP ME
5. WHERE IS THE HOSPITAL
6. I WANT WATER
7. I AM GOING TO COLLEGE
8. HE IS READING A BOOK
9. SHE IS DRINKING TEA
10. WE ARE STUDYING
... (40 more)

## Usage

### Real-time Recognition
1. Open the dashboard
2. Click "START CAMERA"
3. Perform ISL signs in front of the webcam
4. View real-time predictions with confidence scores
5. Current sentence builds automatically
6. Download recognition history as text file

### Training Mode
1. Use the data collection module
2. Record multiple samples per word
3. System saves landmarks for training
4. Train model with collected data
5. Evaluate using built-in metrics

## Model Training

```python
from lstm_model import ISLModel
from data_manager import DataManager
import numpy as np

# Load training data
data_manager = DataManager()
X_train, y_train = data_manager.prepare_training_data()

# Build and train model
model = ISLModel()
model.build_model()
history = model.train(X_train, y_train, epochs=100)

# Save model
model.save_model('models/isl_model.keras')
```

## Evaluation Metrics
- Accuracy
- Precision, Recall, F1-Score
- Word Error Rate (WER)
- BLEU Score
- Confusion Matrix
- Top-K Accuracy

## Performance
- **FPS**: 10-30 fps (depending on hardware)
- **Latency**: ~100-200ms per prediction
- **Confidence Threshold**: 60% (configurable)
- **Prediction Smoothing**: 5-frame window

## Project Structure
```
/app
├── backend/
│   ├── server.py                 # FastAPI server
│   ├── isl_config.py            # Configuration
│   ├── mediapipe_processor.py   # Landmark extraction
│   ├── lstm_model.py            # LSTM model
│   ├── prediction_engine.py     # Prediction smoothing
│   ├── data_manager.py          # Data collection
│   ├── requirements.txt         # Python dependencies
│   └── models/                  # Trained models
├── frontend/
│   ├── src/
│   │   ├── App.js              # Main dashboard
│   │   ├── index.js            # Entry point
│   │   ├── index.css           # Styles
│   │   └── components/         # UI components
│   └── package.json            # Node dependencies
└── README.md
```

## Design Guidelines
- **Theme**: Dark mode with Performance Pro + Swiss Brutalism aesthetic
- **Colors**: #0A0A0A (bg), #007AFF (primary), #22C55E (success)
- **Typography**: Chivo (headings), JetBrains Mono (metrics), Inter (body)
- **Layout**: High-density grid with sharp borders and cardless design
- **Animation**: Tracing beam effect on live video feed

## Future Enhancements
- [ ] Add more ISL words (expand to 500+ vocabulary)
- [ ] Implement sentence grammar validation
- [ ] Add Text-to-Speech for recognized sentences
- [ ] Support video file upload
- [ ] Multi-user training data collection
- [ ] Model ensemble for improved accuracy
- [ ] Mobile app version
- [ ] Regional ISL dialect support

## Research Paper Topics
1. Continuous ISL Recognition using Bidirectional LSTM
2. MediaPipe Holistic for Real-time Hand Tracking
3. Temporal Prediction Smoothing in Sign Language Recognition
4. Performance Optimization for Real-time SLR Systems

## Contributors
- M.Tech/M.E. Final Year Project
- Deep Learning & Computer Vision
- Indian Sign Language Recognition

## License
MIT License - For Academic and Research Purposes

## Acknowledgments
- MediaPipe by Google
- TensorFlow/Keras
- Indian Sign Language vocabulary references
- OpenCV community

---

**Note**: This system is designed for academic research and demonstration purposes. For production deployment, additional training data and model optimization are recommended.
