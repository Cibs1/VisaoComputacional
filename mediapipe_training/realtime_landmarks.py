# mediapipe_training/realtime_landmarks.py

"""
Real-time hand gesture recognition using MediaPipe landmarks + trained classifier.

This script uses MediaPipe to detect hand landmarks in real-time, then classifies
the gesture using the trained Random Forest or MLP model.

Usage:
    # Use Random Forest model
    python mediapipe_training/realtime_landmarks.py --model rf
    
    # Use MLP model
    python mediapipe_training/realtime_landmarks.py --model mlp

Controls:
    - Press 'q' to quit
    - Press 's' to toggle statistics display
"""

import os
import sys
import argparse
import cv2
import numpy as np
import pickle
import json
import mediapipe as mp
from collections import deque
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_DIR = "mediapipe_training/models"
DATA_DIR = "mediapipe_training/data"

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.7


class LandmarksClassifier:
    """Wrapper for landmarks-based gesture classifier"""
    
    def __init__(self, model_type="rf"):
        self.model_type = model_type
        self.model = None
        self.scaler = None
        self.class_names = None
        self.load_model()
    
    def load_model(self):
        """Load trained model from disk"""
        print(f"📂 Loading {self.model_type.upper()} model...")
        
        if self.model_type == "rf":
            model_path = os.path.join(MODEL_DIR, "landmarks_rf.pkl")
        else:
            model_path = os.path.join(MODEL_DIR, "landmarks_mlp.pkl")
            scaler_path = os.path.join(MODEL_DIR, "landmarks_scaler.pkl")
            
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
        
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        
        # Load class names
        mapping_path = os.path.join(DATA_DIR, "class_mapping.json")
        with open(mapping_path, "r") as f:
            mapping = json.load(f)
        self.class_names = mapping["class_names"]
        
        print(f"✅ Model loaded successfully!")
        print(f"   Classes: {len(self.class_names)}")
        print(f"   {', '.join(self.class_names)}\n")
    
    def predict(self, landmarks_array):
        """
        Predict gesture from landmarks.
        
        Args:
            landmarks_array: (63,) array of x,y,z coordinates
        
        Returns:
            class_name: predicted gesture name
            confidence: prediction confidence (probability)
        """
        if landmarks_array is None:
            return None, 0.0
        
        # Reshape for sklearn
        X = landmarks_array.reshape(1, -1)
        
        # Scale if MLP
        if self.scaler is not None:
            X = self.scaler.transform(X)
        
        # Get prediction probabilities
        probs = self.model.predict_proba(X)[0]
        
        # Get top prediction
        pred_idx = np.argmax(probs)
        confidence = probs[pred_idx]
        
        return self.class_names[pred_idx], confidence


class PredictionSmoother:
    """Smooth predictions over time to reduce flickering"""
    
    def __init__(self, window_size=5):
        self.window = deque(maxlen=window_size)
    
    def add(self, prediction):
        self.window.append(prediction)
    
    def get_smooth_prediction(self):
        if not self.window:
            return None
        
        # Most common prediction in window
        return max(set(self.window), key=self.window.count)
    
    def get_confidence(self, prediction):
        if not self.window:
            return 0.0
        return self.window.count(prediction) / len(self.window)


def extract_landmarks_from_frame(results):
    """Extract landmarks array from MediaPipe results"""
    if not results.multi_hand_landmarks:
        return None
    
    landmarks = results.multi_hand_landmarks[0]
    landmarks_array = []
    
    for lm in landmarks.landmark:
        landmarks_array.extend([lm.x, lm.y, lm.z])
    
    return np.array(landmarks_array, dtype=np.float32)


def draw_ui(frame, gesture, confidence, fps, show_stats=True, draw_landmarks=True):
    """Draw prediction overlay on frame"""
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 150), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    
    # Model indicator
    cv2.putText(frame, "MediaPipe Landmarks", (20, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
    
    # Main gesture text
    gesture_text = gesture if gesture else "No hand detected"
    color = (0, 255, 0) if confidence > 0.6 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)
    
    cv2.putText(frame, gesture_text, (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    
    # Confidence bar
    if confidence > 0:
        bar_width = int(300 * confidence)
        cv2.rectangle(frame, (20, 90), (320, 110), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, 90), (20 + bar_width, 110), color, -1)
        cv2.putText(frame, f"{confidence*100:.0f}%", (330, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    if show_stats:
        # FPS counter
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Instructions
        cv2.putText(frame, "q=quit | s=stats", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame


def run_realtime_inference(model_type="rf", camera_id=0):
    """Main inference loop"""
    
    # Load classifier
    classifier = LandmarksClassifier(model_type)
    
    # Setup MediaPipe
    hands = mp_hands.Hands(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
        max_num_hands=1
    )
    
    # Open webcam
    print(f"📹 Opening camera {camera_id}...")
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print("❌ Failed to open camera!")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("✅ Camera opened successfully!")
    print("\n🎥 Starting real-time inference...")
    print("   Press 'q' to quit")
    print("   Press 's' to toggle stats\n")
    
    show_stats = True
    smoother = PredictionSmoother(window_size=7)
    fps_counter = deque(maxlen=30)
    
    # Create window with native controls
    window_name = "MediaPipe Landmarks Classifier (q=quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)
    
    while True:
        start_time = time.time()
        
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame")
            break
        
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = hands.process(frame_rgb)
        
        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
        
        # Extract landmarks and predict
        landmarks_array = extract_landmarks_from_frame(results)
        
        if landmarks_array is not None:
            gesture, confidence = classifier.predict(landmarks_array)
            
            # Smooth prediction
            smoother.add(gesture)
            smooth_gesture = smoother.get_smooth_prediction()
            smooth_conf = smoother.get_confidence(smooth_gesture)
            
            # Apply confidence threshold
            if smooth_conf < CONFIDENCE_THRESHOLD:
                smooth_gesture = "no_gesture" if "no_gesture" in classifier.class_names else None
                smooth_conf = 0.0
        else:
            smooth_gesture = None
            smooth_conf = 0.0
        
        # Calculate FPS
        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        avg_fps = np.mean(fps_counter)
        
        # Draw UI
        frame = draw_ui(frame, smooth_gesture, smooth_conf, avg_fps, show_stats)
        
        # Display
        cv2.imshow(window_name, frame)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n👋 Quitting...")
            break
        elif key == ord('s'):
            show_stats = not show_stats
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("✅ Done!")


def main():
    parser = argparse.ArgumentParser(description="Real-time gesture recognition with landmarks")
    parser.add_argument(
        "--model",
        type=str,
        default="rf",
        choices=["rf", "mlp"],
        help="Model type: rf (Random Forest) or mlp (Neural Network)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera ID (default: 0)"
    )
    
    args = parser.parse_args()
    
    run_realtime_inference(args.model, args.camera)


if __name__ == "__main__":
    main()
