"""
xG Vision - Computer Vision Integration
========================================

This module handles video processing with CV-based xG calculation:
1. YOLOv8 for player/ball detection
2. Homography for pitch coordinate mapping
3. Real-time xG calculation and overlay

Dependencies:
- ultralytics (YOLOv8)
- opencv-python
- numpy

Author: Rishabh Vats
LinkedIn: linkedin.com/in/rishabhvats9
"""

import numpy as np
import cv2
from pydantic import BaseModel, Field, field_validator
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict
from pathlib import Path
import logging
from src.config import settings
from src.keypoint_tracker import PitchKeypointDetector, REFERENCE_KEYPOINTS_METERS

logger = logging.getLogger(__name__)

# Try to import ultralytics (YOLOv8)
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: ultralytics not installed. Install with: pip install ultralytics")


# =============================================================================
# CONSTANTS
# =============================================================================

# Standard pitch dimensions from settings
PITCH_LENGTH = settings.PITCH_LENGTH
PITCH_WIDTH = settings.PITCH_WIDTH
GOAL_CENTER = (PITCH_LENGTH, PITCH_WIDTH / 2)

# Colors for visualization from settings
# We map any missing tactical colors to defaults
_BASE_COLORS = settings.COLORS
COLORS = {
    "player_home": _BASE_COLORS.get("home", (0, 0, 255)),
    "player_away": _BASE_COLORS.get("away", (255, 0, 0)),
    "goalkeeper": _BASE_COLORS.get("gk", (0, 255, 255)),
    "ball": _BASE_COLORS.get("ball", (0, 255, 0)),
    "referee": _BASE_COLORS.get("referee", (128, 128, 128)),
    "xg_box": (15, 15, 15),
    "xg_text": (255, 255, 255),
}

# Detection classes (for pre-trained football model)
DETECTION_CLASSES = {
    0: "ball",
    1: "player",
    2: "goalkeeper",
    3: "referee",
}


# =============================================================================
# DATA MODELS (PYDANTIC)
# =============================================================================

class Detection(BaseModel):
    """
    Represents a single object detection in a video frame.
    
    Attributes:
        class_id (int): The numeric ID of the detected class.
        class_name (str): The human-readable name of the class (e.g., 'player').
        confidence (float): Detection confidence score in [0, 1].
        bbox (Tuple[int, int, int, int]): Bounding box (x1, y1, x2, y2) in pixels.
        center (Tuple[int, int]): Center point (x, y) in pixels.
        track_id (Optional[int]): Unique tracking ID across frames.
        team (Optional[str]): Assigned team ('home' or 'away').
    """
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    track_id: Optional[int] = None
    team: Optional[str] = None
    
    @property
    def bottom_center(self) -> Tuple[int, int]:
        """
        Get the bottom-center point of the bounding box.
        
        Typically represents the feet of a player for better pitch mapping.
        
        Returns:
            Tuple[int, int]: (x, y) coordinates.
        """
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)


class PitchCoordinate(BaseModel):
    """
    Represents a real-world position on the football pitch.
    
    Attributes:
        x (float): The length-wise position (0-105m).
        y (float): The width-wise position (0-68m).
    """
    x: float = Field(default=0.0, ge=-10, le=115)  # Allow slight buffer outside
    y: float = Field(default=0.0, ge=-10, le=78)
    
    @field_validator('x')
    @classmethod
    def validate_x(cls, v: float) -> float:
        """Ensure x is within relative bounds."""
        return v
    
    def distance_to_goal(self) -> float:
        """
        Calculate Euclidean distance to the center of the attacking goal.
        
        Returns:
            float: Distance in meters.
        """
        return np.sqrt((PITCH_LENGTH - self.x)**2 + (PITCH_WIDTH/2 - self.y)**2)
    
    def angle_to_goal(self) -> float:
        """
        Calculate the visual angle to the goal face.
        
        Returns:
            float: Angle in degrees.
        """
        goal_left = (PITCH_LENGTH, PITCH_WIDTH/2 - 3.66)
        goal_right = (PITCH_LENGTH, PITCH_WIDTH/2 + 3.66)
        
        v1 = (goal_left[0] - self.x, goal_left[1] - self.y)
        v2 = (goal_right[0] - self.x, goal_right[1] - self.y)
        
        dot = v1[0]*v2[0] + v1[1]*v2[1]
        mag1 = np.sqrt(v1[0]**2 + v1[1]**2)
        mag2 = np.sqrt(v2[0]**2 + v2[1]**2)
        
        cos_angle = dot / (mag1 * mag2 + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))


# =============================================================================
# HOMOGRAPHY TRANSFORMER
# =============================================================================

class HomographyTransformer:
    """
    Transforms pixel coordinates to real-world pitch coordinates.
    
    Uses a homography matrix to map between camera view and 
    a top-down pitch template.
    """
    
    def __init__(self):
        self.H = None  # Homography matrix
        self.H_inv = None  # Inverse for reverse transformation
        
        # Pitch template dimensions (in pixels for visualization)
        self.template_width = 1050  # 10 pixels per meter
        self.template_height = 680
        
        # EMA Smoothing for Homography
        self.ema_alpha = 0.2  # Smoothing factor (0 = static, 1 = no smoothing)
        self._prev_H = None
    
    def calibrate_from_points(
        self,
        image_points: List[Tuple[int, int]],
        pitch_points: List[Tuple[float, float]],
    ):
        """
        Calibrate homography from corresponding point pairs.
        
        Args:
            image_points: Points in pixel coordinates [(x, y), ...]
            pitch_points: Corresponding points in meters [(x, y), ...]
        """
        if len(image_points) < 4:
            raise ValueError("Need at least 4 point pairs for homography")
        
        # Convert to numpy arrays
        src = np.array(image_points, dtype=np.float32)
        dst = np.array(pitch_points, dtype=np.float32)
        
        # Compute homography
        H, _ = cv2.findHomography(src, dst)
        
        # Apply EMA smoothing
        if self._prev_H is not None:
            H = self.ema_alpha * H + (1 - self.ema_alpha) * self._prev_H
            
        self.H = H
        self._prev_H = H
        self.H_inv = np.linalg.inv(self.H)
        
    def update_from_keypoints(self, detected_points: Dict[int, Tuple[int, int]]):
        """
        Update homography from detected pitch keypoints.
        
        Args:
            detected_points: Dict { keypoint_id: (x_pixel, y_pixel) }
        """
        image_pts = []
        pitch_pts = []
        
        for k_id, pixel_pos in detected_points.items():
            if k_id in REFERENCE_KEYPOINTS_METERS:
                image_pts.append(pixel_pos)
                pitch_pts.append(REFERENCE_KEYPOINTS_METERS[k_id])
                
        if len(image_pts) >= 4:
            self.calibrate_from_points(image_pts, pitch_pts)
            return True
            
        return False
    
    def pixel_to_pitch(self, pixel_point: Tuple[int, int]) -> PitchCoordinate:
        """Convert pixel coordinates to pitch coordinates."""
        if self.H is None:
            raise ValueError("Homography not calibrated")
        
        # Apply homography
        point = np.array([[pixel_point[0], pixel_point[1], 1]], dtype=np.float32).T
        transformed = self.H @ point
        transformed = transformed / transformed[2]  # Normalize
        
        return PitchCoordinate(
            x=float(transformed[0].item()),
            y=float(transformed[1].item())
        )
    
    def pitch_to_pixel(self, pitch_point: PitchCoordinate) -> Tuple[int, int]:
        """Convert pitch coordinates to pixel coordinates."""
        if self.H_inv is None:
            raise ValueError("Homography not calibrated")
        
        point = np.array([[pitch_point.x, pitch_point.y, 1]], dtype=np.float32).T
        transformed = self.H_inv @ point
        transformed = transformed / transformed[2]
        
        return (int(transformed[0]), int(transformed[1]))
    
    def create_demo_calibration(self, frame_width: int, frame_height: int):
        """
        Create a demonstration calibration for typical broadcast view.
        
        This assumes a standard broadcast camera angle showing ~60% of pitch.
        For production use, you'd want manual calibration or ML-based estimation.
        """
        # Approximate broadcast view points (typical main camera)
        # These are rough estimates - real implementation needs proper calibration
        image_points = [
            (frame_width * 0.1, frame_height * 0.9),   # Near corner (left)
            (frame_width * 0.9, frame_height * 0.9),   # Near corner (right)
            (frame_width * 0.3, frame_height * 0.3),   # Far corner (left)
            (frame_width * 0.7, frame_height * 0.3),   # Far corner (right)
        ]
        
        # Corresponding pitch points (assuming attacking half view)
        pitch_points = [
            (52.5, 0),      # Left touchline, halfway
            (52.5, 68),     # Right touchline, halfway
            (105, 13.84),   # Goal line, edge of box (left)
            (105, 54.16),   # Goal line, edge of box (right)
        ]
        
        self.calibrate_from_points(image_points, pitch_points)


# =============================================================================
# DETECTOR INTERFACES (OOP)
# =============================================================================

class BaseDetector(ABC):
    """
    Abstract Base Class for all football-related detection engines.
    """
    
    @abstractmethod
    def detect(self, frame: np.ndarray, conf_threshold: float = 0.5) -> List[Detection]:
        """Performs raw detection on a single frame."""
        pass
        
    @abstractmethod
    def detect_and_track(self, frame: np.ndarray, conf_threshold: float = 0.5) -> List[Detection]:
        """Performs detection and ID-tracking across frames."""
        pass


class FootballDetector(BaseDetector):
    """
    Detects players, ball, and goalkeeper using YOLOv8.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize detector.
        
        Args:
            model_path: Path to custom football model, or None to use COCO-trained
        """
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics not installed")
        
        if model_path and Path(model_path).exists():
            self.model = YOLO(model_path)
        else:
            # Use pre-trained COCO model (detects "person" class)
            self.model = YOLO("yolov8n.pt")
            self.using_coco = True
        
        self.track_history = {}
    
    def detect(self, frame: np.ndarray, conf_threshold: float = 0.5) -> List[Detection]:
        """
        Detect objects in a frame.
        
        Returns list of Detection objects.
        """
        results = self.model(frame, verbose=False)[0]
        detections = []
        
        for box in results.boxes:
            conf = float(box.conf)
            if conf < conf_threshold:
                continue
            
            class_id = int(box.cls)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            # Map COCO class to our classes
            if hasattr(self, 'using_coco') and self.using_coco:
                if class_id == 0:  # COCO "person" class
                    class_name = "player"
                elif class_id == 32:  # COCO "sports ball"
                    class_name = "ball"
                else:
                    continue
            else:
                class_name = DETECTION_CLASSES.get(class_id, "unknown")
            
            detections.append(Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                center=center,
            ))
        
        return detections
    
    def detect_and_track(
        self, 
        frame: np.ndarray, 
        conf_threshold: float = 0.5
    ) -> List[Detection]:
        """
        Detect and track objects across frames using ByteTrack.
        
        Args:
            frame (np.ndarray): The input video frame.
            conf_threshold (float): Confidence threshold for detections.
            
        Returns:
            List[Detection]: A list of tracked detections with consistent IDs.
        """
        results = self.model.track(frame, persist=True, verbose=False)[0]
        detections = []
        
        for box in results.boxes:
            conf = float(box.conf)
            if conf < conf_threshold:
                continue
            
            class_id = int(box.cls)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            track_id = int(box.id) if box.id is not None else None
            
            # Map COCO class
            if hasattr(self, 'using_coco') and self.using_coco:
                if class_id == 0:
                    class_name = "player"
                elif class_id == 32:
                    class_name = "ball"
                else:
                    continue
            else:
                class_name = DETECTION_CLASSES.get(class_id, "unknown")
            
            detections.append(Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                center=center,
                track_id=track_id
            ))
        
        return detections


# =============================================================================
# SIMPLE XG CALCULATOR (FOR CV DEMO)
# =============================================================================

class SimpleXGCalculator:
    """
    Simplified xG calculator for real-time CV demo.
    
    For full model, use the analytics module.
    """
    
    def calculate_standard_xg(
        self,
        shooter_pos: PitchCoordinate,
    ) -> float:
        """Calculate standard xG from position only."""
        distance = shooter_pos.distance_to_goal()
        angle = shooter_pos.angle_to_goal()
        
        # Simple logistic model
        log_odds = -2.5 - 0.12 * distance + 0.03 * angle
        xg = 1 / (1 + np.exp(-log_odds))
        
        return np.clip(xg, 0.01, 0.99)
    
    def calculate_xg_vision(
        self,
        shooter_pos: PitchCoordinate,
        gk_pos: Optional[PitchCoordinate] = None,
        defender_count: int = 2,
        is_counter: bool = False,
        player_multiplier: float = 1.0,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate xG Vision with context.
        
        Args:
            player_multiplier: Historical conversion rate multiplier for the
                               nearest player (1.0 = average, >1 = clinical, <1 = poor).
        
        Returns (xg_value, contributions_dict)
        """
        distance = shooter_pos.distance_to_goal()
        angle = shooter_pos.angle_to_goal()
        
        # Base calculation
        log_odds = -2.2 - 0.09 * distance + 0.025 * angle
        contributions = {
            "distance": -0.09 * distance,
            "angle": 0.025 * angle,
        }
        
        # GK positioning bonus
        if gk_pos:
            gk_off_line = PITCH_LENGTH - gk_pos.x
            gk_bonus = min(gk_off_line / 15.0, 1.0) * 0.6
            log_odds += gk_bonus
            contributions["gk_position"] = gk_bonus
        
        # Defender penalty
        defender_penalty = -0.25 * min(defender_count, 4)
        log_odds += defender_penalty
        contributions["defenders"] = defender_penalty
        
        # Counter-attack bonus
        if is_counter:
            log_odds += 0.25
            contributions["counter"] = 0.25
        
        # Player brilliance adjustment (historical conversion rate)
        # Applied as a log-scale shift so it interacts properly with the sigmoid
        if player_multiplier != 1.0:
            brilliance_bonus = np.log(max(player_multiplier, 0.3))  # clamp floor
            log_odds += brilliance_bonus
            contributions["player_brilliance"] = brilliance_bonus
        
        xg = 1 / (1 + np.exp(-log_odds))
        return np.clip(xg, 0.01, 0.99), contributions


# =============================================================================
# VIDEO PROCESSOR WITH XG OVERLAY
# =============================================================================

class XGVideoProcessor:
    """
    Process video with xG overlay.
    
    This is the main class for generating the demo videos.
    """
    
    def __init__(
        self,
        detector: Optional[FootballDetector] = None,
        homography: Optional[HomographyTransformer] = None,
        keypoint_detector: Optional[PitchKeypointDetector] = None,
    ):
        self.detector = detector
        self.homography = homography or HomographyTransformer()
        self.keypoint_detector = keypoint_detector or PitchKeypointDetector()
        self.xg_calc = SimpleXGCalculator()
        
        # State for tracking
        self.current_xg_standard = 0.0
        self.current_xg_vision = 0.0
        self.ball_position = None
        self.shooter_position = None
    
    def draw_detection(
        self,
        frame: np.ndarray,
        detection: Detection,
        show_conf: bool = True,
    ) -> np.ndarray:
        """Draw bounding box for a detection."""
        x1, y1, x2, y2 = detection.bbox
        
        # Choose color based on class
        if detection.class_name == "ball":
            color = COLORS["ball"]
        elif detection.class_name == "goalkeeper":
            color = COLORS["goalkeeper"]
        elif detection.team == "home":
            color = COLORS["player_home"]
        elif detection.team == "away":
            color = COLORS["player_away"]
        else:
            color = COLORS["player_home"]
        
        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = detection.class_name
        if detection.track_id:
            label += f" #{detection.track_id}"
        if show_conf:
            label += f" {detection.confidence:.2f}"
        
        # Label background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def draw_xg_overlay(
        self,
        frame: np.ndarray,
        standard_xg: float,
        vision_xg: float,
        contributions: Optional[Dict[str, float]] = None,
        position: Tuple[int, int] = (20, 30),
    ) -> np.ndarray:
        """Draw xG comparison overlay on frame."""
        
        # Semi-transparent background
        overlay = frame.copy()
        box_width = 300
        box_height = 150 if contributions else 80
        
        cv2.rectangle(
            overlay, 
            position, 
            (position[0] + box_width, position[1] + box_height),
            (0, 0, 0), 
            -1
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Title
        cv2.putText(
            frame, "xG COMPARISON", 
            (position[0] + 10, position[1] + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
        
        # Standard xG
        std_text = f"Standard xG: {standard_xg:.3f}"
        cv2.putText(
            frame, std_text,
            (position[0] + 10, position[1] + 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
        )
        
        # xG Vision (highlighted)
        vis_text = f"xG Vision:   {vision_xg:.3f}"
        diff_pct = (vision_xg - standard_xg) / standard_xg * 100 if standard_xg > 0 else 0
        
        if diff_pct > 10:
            color = (0, 255, 0)  # Green for higher
        elif diff_pct < -10:
            color = (0, 0, 255)  # Red for lower
        else:
            color = (255, 255, 255)
        
        cv2.putText(
            frame, vis_text,
            (position[0] + 10, position[1] + 75),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )
        
        # Difference
        diff_text = f"Diff: {diff_pct:+.1f}%"
        cv2.putText(
            frame, diff_text,
            (position[0] + 200, position[1] + 75),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )
        
        # Contributions
        if contributions:
            y_offset = 100
            for factor, value in list(contributions.items())[:3]:
                sign = "+" if value > 0 else ""
                factor_text = f"{factor}: {sign}{value:.3f}"
                cv2.putText(
                    frame, factor_text,
                    (position[0] + 10, position[1] + y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1
                )
                y_offset += 18
        
        return frame
    
    def process_frame(
        self,
        frame: np.ndarray,
        show_detections: bool = True,
        show_xg: bool = True,
    ) -> np.ndarray:
        """
        Process a single frame with detection and xG overlay.
        """
        output = frame.copy()
        
        # 1. Update Homography via Keypoints (Auto-Calibration)
        if self.keypoint_detector and self.keypoint_detector.is_active:
            kpts = self.keypoint_detector.detect_keypoints(frame)
            if len(kpts) >= 4:
                self.homography.update_from_keypoints(kpts)
        
        # 2. Detect objects
        if self.detector:
            detections = self.detector.detect(frame)
            
            # Find ball and closest player (potential shooter)
            ball = None
            players = []
            gk = None
            
            for det in detections:
                # Filter detections
                if det.class_name == "ball" and det.confidence < 0.12:
                    w = det.bbox[2] - det.bbox[0]
                    h = det.bbox[3] - det.bbox[1]
                    area = w * h
                    if area < 20 or area > 500:
                        continue
                elif det.class_name == "player" and det.confidence < 0.5:
                    continue
                elif det.class_name not in ["player", "ball"] and det.confidence < 0.5:
                    continue

                if det.class_name == "ball":
                    ball = det
                elif det.class_name == "goalkeeper":
                    gk = det
                elif det.class_name == "player":
                    players.append(det)
                
                if show_detections:
                    output = self.draw_detection(output, det)
            
            # Calculate xG if we have a ball
            if ball and show_xg:
                try:
                    ball_pitch = self.homography.pixel_to_pitch(ball.bottom_center)
                    
                    # Get GK position if available
                    gk_pitch = None
                    if gk:
                        gk_pitch = self.homography.pixel_to_pitch(gk.bottom_center)
                    
                    # Count nearby defenders (simplified)
                    defender_count = len([p for p in players if 
                        abs(p.center[0] - ball.center[0]) < 200])
                    
                    # Calculate both xG values
                    standard_xg = self.xg_calc.calculate_standard_xg(ball_pitch)
                    vision_xg, contribs = self.xg_calc.calculate_xg_vision(
                        ball_pitch, gk_pitch, defender_count
                    )
                    
                    # Draw overlay
                    output = self.draw_xg_overlay(
                        output, standard_xg, vision_xg, contribs
                    )
                    
                except Exception:
                    # Homography might fail for out-of-bounds points
                    pass
        
        return output
    
    def process_video(
        self,
        input_path: str,
        output_path: str,
        max_frames: Optional[int] = None,
        show_progress: bool = True,
    ):
        """
        Process entire video file.
        
        Args:
            input_path: Path to input video
            output_path: Path to output video
            max_frames: Maximum frames to process (None for all)
            show_progress: Print progress updates
        """
        cap = cv2.VideoCapture(input_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        # Initialize homography for this video
        self.homography.create_demo_calibration(width, height)
        
        # Setup output writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while cap.isOpened() and (max_frames is None or frame_count < max_frames):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed = self.process_frame(frame)
            out.write(processed)
            
            frame_count += 1
            if show_progress and frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames "
                      f"({frame_count/total_frames*100:.1f}%)")
        
        cap.release()
        out.release()
        
        if show_progress:
            print(f"Output saved to {output_path}")


# =============================================================================
# SIDE-BY-SIDE VIDEO GENERATOR
# =============================================================================

class SideBySideGenerator:
    """
    Generate side-by-side comparison videos.
    
    Left: Standard xG only
    Right: xG Vision with full context
    """
    
    def __init__(self):
        self.xg_calc = SimpleXGCalculator()
    
    def create_comparison_frame(
        self,
        frame: np.ndarray,
        shooter_pos: PitchCoordinate,
        gk_pos: Optional[PitchCoordinate] = None,
        defender_count: int = 2,
        is_counter: bool = False,
    ) -> np.ndarray:
        """
        Create a side-by-side comparison frame.
        """
        h, w = frame.shape[:2]
        
        # Create output canvas (2x width)
        output = np.zeros((h, w * 2, 3), dtype=np.uint8)
        
        # Left side: Standard xG
        left = frame.copy()
        std_xg = self.xg_calc.calculate_standard_xg(shooter_pos)
        
        # Draw standard xG overlay
        cv2.rectangle(left, (10, 10), (200, 80), (0, 0, 0), -1)
        cv2.putText(left, "STANDARD xG", (20, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(left, f"{std_xg:.3f}", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        
        # Right side: xG Vision
        right = frame.copy()
        vis_xg, contribs = self.xg_calc.calculate_xg_vision(
            shooter_pos, gk_pos, defender_count, is_counter
        )
        
        # Draw xG Vision overlay with more details
        cv2.rectangle(right, (10, 10), (280, 150), (0, 0, 0), -1)
        cv2.putText(right, "xG VISION", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(right, f"{vis_xg:.3f}", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Show contributions
        y = 90
        for factor, value in contribs.items():
            sign = "+" if value > 0 else ""
            text = f"{factor}: {sign}{value:.2f}"
            color = (0, 255, 0) if value > 0 else (0, 0, 255)
            cv2.putText(right, text, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            y += 18
        
        # Combine
        output[:, :w] = left
        output[:, w:] = right
        
        # Add center divider
        cv2.line(output, (w, 0), (w, h), (255, 255, 255), 2)
        
        # Add labels at top
        cv2.putText(output, "STANDARD", (w//2 - 50, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(output, "xG VISION", (w + w//2 - 50, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return output


# =============================================================================
# DEMO FUNCTIONS
# =============================================================================

def create_demo_overlay_image(output_path: str = "xg_overlay_demo.png"):
    """
    Create a static demo image showing xG overlay concept.
    
    This is for cases where video processing isn't available.
    """
    # Create a mock football pitch background
    width, height = 800, 500
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Green pitch
    img[:] = (34, 139, 34)  # Forest green
    
    # Draw pitch lines (simplified)
    cv2.rectangle(img, (50, 50), (750, 450), (255, 255, 255), 2)  # Pitch outline
    cv2.line(img, (400, 50), (400, 450), (255, 255, 255), 2)  # Halfway line
    cv2.rectangle(img, (650, 150), (750, 350), (255, 255, 255), 2)  # Penalty area
    
    # Draw goal
    cv2.rectangle(img, (745, 210), (755, 290), (255, 255, 255), -1)
    
    # Draw ball
    ball_pos = (550, 250)
    cv2.circle(img, ball_pos, 8, (255, 255, 255), -1)
    cv2.circle(img, ball_pos, 8, (0, 0, 0), 2)
    
    # Draw shooter
    shooter_pos = (520, 260)
    cv2.circle(img, shooter_pos, 15, (0, 0, 255), -1)  # Red player
    cv2.putText(img, "SHOOTER", (480, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Draw GK (out of position!)
    gk_pos = (700, 300)  # Off center
    cv2.circle(img, gk_pos, 15, (0, 255, 255), -1)  # Yellow GK
    cv2.putText(img, "GK", (690, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Draw defenders
    cv2.circle(img, (580, 230), 12, (255, 0, 0), -1)  # Blue defender
    cv2.circle(img, (600, 280), 12, (255, 0, 0), -1)  # Blue defender
    
    # Draw shooting triangle
    pts = np.array([[ball_pos[0], ball_pos[1]], 
                    [745, 210], 
                    [745, 290]], np.int32)
    cv2.polylines(img, [pts], True, (255, 255, 0), 1)
    
    # Add xG overlay
    cv2.rectangle(img, (20, 20), (320, 180), (0, 0, 0), -1)
    cv2.putText(img, "xG COMPARISON", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.putText(img, "Standard xG: 0.17", (30, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(img, "xG Vision:   0.52", (30, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(img, "+206% difference", (30, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    cv2.putText(img, "GK out of position: +0.18", (30, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # Add legend
    cv2.rectangle(img, (20, 400), (200, 480), (0, 0, 0), -1)
    cv2.putText(img, "LEGEND", (30, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.circle(img, (35, 440), 8, (0, 0, 255), -1)
    cv2.putText(img, "Shooter", (50, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.circle(img, (35, 460), 8, (0, 255, 255), -1)
    cv2.putText(img, "Goalkeeper", (50, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.circle(img, (120, 440), 8, (255, 0, 0), -1)
    cv2.putText(img, "Defender", (135, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Save
    cv2.imwrite(output_path, img)
    print(f"Demo image saved to {output_path}")
    
    return img


if __name__ == "__main__":
    print("xG Vision - CV Integration Module")
    print("=" * 50)
    
    # Create demo image
    create_demo_overlay_image("/home/claude/xg-vision/outputs/figures/xg_overlay_demo.png")
    
    print("\nModule loaded successfully!")
    print("For video processing, use:")
    print("  processor = XGVideoProcessor()")
    print("  processor.process_video('input.mp4', 'output.mp4')")
