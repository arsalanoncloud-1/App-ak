"""MediaPipe Landmark Extraction"""
import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)

class MediaPipeProcessor:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            static_image_mode=False
        )
    
    def extract_landmarks(self, frame: np.ndarray) -> Optional[Dict]:
        """Extract landmarks from a single frame"""
        try:
            # Convert BGR to RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            
            # Process
            results = self.holistic.process(image)
            
            # Convert back to BGR for rendering
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            return results
        except Exception as e:
            logger.error(f"Error extracting landmarks: {e}")
            return None
    
    def landmarks_to_array(self, results) -> np.ndarray:
        """Convert landmarks to numpy array"""
        landmarks = []
        
        # Left hand landmarks (21 * 3 = 63)
        if results.left_hand_landmarks:
            for lm in results.left_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        else:
            landmarks.extend([0.0] * 63)
        
        # Right hand landmarks (21 * 3 = 63)
        if results.right_hand_landmarks:
            for lm in results.right_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        else:
            landmarks.extend([0.0] * 63)
        
        # Pose landmarks (33 * 4 = 132)
        if results.pose_landmarks:
            for lm in results.pose_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
        else:
            landmarks.extend([0.0] * 132)
        
        return np.array(landmarks)
    
    def draw_landmarks(self, image: np.ndarray, results) -> np.ndarray:
        """Draw landmarks on image"""
        # Draw pose landmarks
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                self.mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )
        
        # Draw left hand landmarks
        if results.left_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                image,
                results.left_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
        
        # Draw right hand landmarks
        if results.right_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                image,
                results.right_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
        
        return image
    
    def process_sequence(self, frames: List[np.ndarray]) -> np.ndarray:
        """Process a sequence of frames and return landmark array"""
        sequence_landmarks = []
        
        for frame in frames:
            results = self.extract_landmarks(frame)
            if results:
                landmarks = self.landmarks_to_array(results)
                sequence_landmarks.append(landmarks)
        
        return np.array(sequence_landmarks)
    
    def close(self):
        """Release resources"""
        self.holistic.close()
