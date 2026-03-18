"""
xG Vision - Pitch Keypoint Tracker
===================================
Uses a YOLO-Pose (Keypoint) model to detect football pitch features 
(corners, D-arc, center circle) for jitter-free homography.

Author: Rishabh Vats
LinkedIn: linkedin.com/in/rishabhvats9
"""

import cv2
import numpy as np
import logging
from typing import Dict, Tuple, Optional

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("ultralytics not installed. Keypoint tracking disabled.")


class PitchKeypointDetector:
    """
    Wraps a YOLO-Pose model trained to detect football pitch keypoints.
    Outputs a dictionary mapping Keypoint ID -> (x, y) pixel coordinates.
    """
    def __init__(self, model_path: str = "models/football_pitch_keypoints.pt"):
        self.is_active = False
        if not YOLO_AVAILABLE:
            return
            
        import os
        if not os.path.exists(model_path):
            logger.warning(f"Keypoint model not found at {model_path}. Fallback to HoughLinesP.")
            return
            
        try:
            self.model = YOLO(model_path)
            self.is_active = True
            logger.info(f"Successfully loaded Pitch Keypoint model from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load Keypoint model: {e}")
            
        # GPU detection
        import torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.half = self.device == 'cuda'

    def detect_keypoints(self, frame: np.ndarray, conf_threshold: float = 0.5) -> Dict[int, Tuple[int, int]]:
        """
        Runs the frame through the YOLO-Pose model.
        Returns a dictionary: { keypoint_class_id: (x, y) }
        Only returns keypoints with confidence > conf_threshold.
        """
        if not self.is_active:
            return {}
            
        # Run inference
        results = self.model(
            frame, 
            conf=conf_threshold, 
            verbose=False,
            device=self.device,
            half=self.half
        )[0]
        
        detected_points = {}
        
        # Parse the keypoints object
        if hasattr(results, 'keypoints') and results.keypoints is not None:
            # keypoints.data shape is typically (num_persons/objects, num_keypoints, 3) 
            # where the 3 values are (x, y, confidence)
            data = results.keypoints.data
            if len(data) > 0:
                # Assuming index 0 is the pitch prediction (usually only 1 pitch per frame)
                kpts = data[0].cpu().numpy()
                
                for kpt_id, (x, y, conf) in enumerate(kpts):
                    if conf >= conf_threshold:
                        detected_points[kpt_id] = (int(x), int(y))
                        
        return detected_points

# =============================================================================
# REFERENCE PITCH GRID (Meters)
# =============================================================================
# A standard dictionary mapping Keypoint IDs to their real-world (x, y) coordinates
# on a 105m x 68m pitch. The exact IDs depend on the chosen Roboflow model.

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

# Example mapping (needs to be adjusted based on the specific Roboflow model used)
REFERENCE_KEYPOINTS_METERS = {
    0: (0.0, 0.0),                          # Top-Left Corner
    1: (0.0, PITCH_WIDTH),                  # Bottom-Left Corner
    2: (PITCH_LENGTH, 0.0),                 # Top-Right Corner
    3: (PITCH_LENGTH, PITCH_WIDTH),         # Bottom-Right Corner
    4: (PITCH_LENGTH / 2, 0.0),             # Top Halfway Line
    5: (PITCH_LENGTH / 2, PITCH_WIDTH),     # Bottom Halfway Line
    6: (PITCH_LENGTH / 2, PITCH_WIDTH / 2), # Center Spot
    7: (16.5, 13.84),                       # Left Pen Box Top-Left
    8: (16.5, 54.16),                       # Left Pen Box Bottom-Left
    9: (PITCH_LENGTH - 16.5, 13.84),        # Right Pen Box Top-Right
    10: (PITCH_LENGTH - 16.5, 54.16)        # Right Pen Box Bottom-Right
}
