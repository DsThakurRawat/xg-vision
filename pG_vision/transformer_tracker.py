"""
pG Vision — Roboflow Football AI Tracker
==========================================
Adopts the Roboflow Football AI notebook approach:

1. Detection: Roboflow football-players-detection model via HTTP API
   (served by the Roboflow Inference Windows app on localhost:9001)
   Fallback: RT-DETR / YOLOv8 via ultralytics

2. Team Classification: SigLIP embeddings + UMAP + KMeans
   (from the `sports` package — TeamClassifier)

3. Tracking: supervision.ByteTrack for stable, low-numbered IDs

4. Pitch Keypoints: Roboflow field-detection model via HTTP API

Author: Rishabh Vats
"""

import numpy as np
import cv2
import logging
import requests
import base64
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

logger = logging.getLogger(__name__)

import supervision as sv

# Try importing the sports TeamClassifier
try:
    from sports.common.team import TeamClassifier
    TEAM_CLASSIFIER_AVAILABLE = True
except ImportError:
    TEAM_CLASSIFIER_AVAILABLE = False
    logger.warning("sports package not installed. Team classification will use fallback.")

# Try importing ultralytics as fallback
try:
    from ultralytics import RTDETR, YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

from src.cv_integration import Detection, BaseDetector, PITCH_LENGTH, PITCH_WIDTH

# =============================================================================
# INFERENCE SERVER CLIENT
# =============================================================================

class RoboflowInferenceClient:
    """
    Calls the Roboflow Inference Server (Windows app) via HTTP.
    The server runs on localhost:9001 after installing the desktop app.
    """
    
    def __init__(self, api_url: str = "http://localhost:9001",
                 api_key: str = None,
                 player_model_id: str = "football-players-detection-3zvbc/11",
                 field_model_id: str = "football-field-detection-f07vi/14"):
        self.api_url = api_url
        self.api_key = api_key or ""
        self.player_model_id = player_model_id
        self.field_model_id = field_model_id
        self.is_active = False
        
        # Test connection
        try:
            r = requests.get(f"{api_url}/", timeout=2)
            if r.status_code == 200:
                self.is_active = True
                logger.info(f"Connected to Roboflow Inference Server at {api_url}")
            else:
                logger.warning(f"Inference server responded with {r.status_code}")
        except requests.ConnectionError:
            logger.warning(
                f"Roboflow Inference Server not running at {api_url}. "
                "Install from: https://github.com/roboflow/inference/releases "
                "Falling back to RT-DETR/YOLO."
            )
    
    def _encode_frame(self, frame: np.ndarray) -> str:
        """Encode an OpenCV frame to base64 for the API."""
        _, buffer = cv2.imencode('.jpg', frame)
        return base64.b64encode(buffer).decode('utf-8')
    
    def detect_players(self, frame: np.ndarray, confidence: float = 0.3) -> Optional[sv.Detections]:
        """
        Call the football detection model.
        Returns sv.Detections with class_ids: 0=ball, 1=goalkeeper, 2=player, 3=referee
        """
        if not self.is_active:
            return None
            
        try:
            img_b64 = self._encode_frame(frame)
            response = requests.post(
                f"{self.api_url}/{self.player_model_id}",
                params={"api_key": self.api_key, "confidence": confidence},
                json={"image": {"type": "base64", "value": img_b64}},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                return sv.Detections.from_inference(result)
            else:
                logger.warning(f"Detection API error: {response.status_code}")
                return None
        except Exception as e:
            logger.error(f"Inference server error: {e}")
            return None
    
    def detect_field_keypoints(self, frame: np.ndarray, confidence: float = 0.3) -> Optional[sv.KeyPoints]:
        """Call the field keypoint detection model."""
        if not self.is_active:
            return None
            
        try:
            img_b64 = self._encode_frame(frame)
            response = requests.post(
                f"{self.api_url}/{self.field_model_id}",
                params={"api_key": self.api_key, "confidence": confidence},
                json={"image": {"type": "base64", "value": img_b64}},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                return sv.KeyPoints.from_inference(result)
            else:
                return None
        except Exception as e:
            logger.error(f"Field detection error: {e}")
            return None


# =============================================================================
# TRACKED PLAYER STATE
# =============================================================================

@dataclass
class TrackedPlayer:
    track_id: int
    class_name: str
    last_center: Tuple[int, int]
    last_bbox: Tuple[int, int, int, int]
    assigned_team: str = "unknown"


# =============================================================================
# CONSTANTS
# =============================================================================

BALL_ID = 0
GOALKEEPER_ID = 1
PLAYER_ID = 2
REFEREE_ID = 3


# =============================================================================
# MAIN TRACKER
# =============================================================================

class TransformerTracker(BaseDetector):
    """
    Football AI tracker using the Roboflow approach:
    - Roboflow Inference Server for detection (with RT-DETR/YOLO fallback)
    - supervision.ByteTrack for stable tracking
    - SigLIP TeamClassifier for deep-learning team assignment
    """
    
    def __init__(self, model_path: str = "rtdetr-l.pt",
                 seed_home_bgr: Tuple = None, seed_away_bgr: Tuple = None,
                 roboflow_api_key: str = None):
        
        import torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.half = self.device == 'cuda'
        
        # 1. Try Roboflow Inference Server first
        self.inference_client = RoboflowInferenceClient(api_key=roboflow_api_key or "")
        self.use_roboflow = self.inference_client.is_active
        
        # 2. Fallback: RT-DETR / YOLO via ultralytics
        self.fallback_model = None
        if not self.use_roboflow and ULTRALYTICS_AVAILABLE:
            try:
                self.fallback_model = RTDETR(model_path)
                logger.info(f"Using RT-DETR fallback: {model_path}")
            except Exception as e:
                logger.warning(f"Could not load RT-DETR: {e}. Trying YOLOv8n.")
                self.fallback_model = YOLO("yolov8n.pt")
        
        # 3. ByteTrack tracker (from supervision)
        self.tracker = sv.ByteTrack()
        self.tracker.reset()
        
        # 4. Team classification
        self.team_classifier = None
        self.team_classifier_fitted = False
        self._crop_buffer = []  # Accumulate crops before fitting
        
        # Team color info for overlay
        self.team_colors = {
            'home': seed_home_bgr or (255, 255, 0),
            'away': seed_away_bgr or (0, 0, 255)
        }
        
        # For compatibility with the overlay system
        class _CE:
            def __init__(self, tc):
                self.team_colors = tc
                self.is_calibrated = True
        self.color_extractor = _CE(self.team_colors)
        
        # Track state
        self.active_tracks: Dict[int, TrackedPlayer] = {}
    
    @staticmethod
    def _is_valid_crop(crop) -> bool:
        """Check if a crop is valid for SigLIP processing."""
        if crop is None:
            return False
        if not hasattr(crop, 'shape'):
            return False
        if crop.size == 0:
            return False
        if len(crop.shape) < 2:
            return False
        h, w = crop.shape[:2]
        if h < 10 or w < 10:
            return False
        return True
    
    def _fit_team_classifier(self, crops: list):
        """Fit the SigLIP+UMAP+KMeans team classifier on accumulated crops."""
        if not TEAM_CLASSIFIER_AVAILABLE:
            logger.warning("TeamClassifier not available. Using position-based team guess.")
            return
        
        # Filter out invalid crops
        valid_crops = [c for c in crops if self._is_valid_crop(c)]
        
        if len(valid_crops) < 20:
            logger.info(f"Accumulating crops for team classifier ({len(valid_crops)}/20)...")
            return
            
        try:
            self.team_classifier = TeamClassifier(device=self.device)
            self.team_classifier.fit(valid_crops)
            self.team_classifier_fitted = True
            logger.info(f"TeamClassifier fitted on {len(valid_crops)} crops!")
        except Exception as e:
            logger.error(f"TeamClassifier fitting failed: {e}")
    
    def _resolve_gk_team(self, players_det: sv.Detections, 
                          gk_det: sv.Detections) -> np.ndarray:
        """Assign GK to the nearest team centroid (Roboflow approach)."""
        if len(players_det) == 0 or len(gk_det) == 0:
            return np.zeros(len(gk_det), dtype=int)
            
        gk_xy = gk_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        player_xy = players_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        
        team_0_mask = players_det.class_id == 0
        team_1_mask = players_det.class_id == 1
        
        if not np.any(team_0_mask) or not np.any(team_1_mask):
            return np.zeros(len(gk_det), dtype=int)
        
        team_0_centroid = player_xy[team_0_mask].mean(axis=0)
        team_1_centroid = player_xy[team_1_mask].mean(axis=0)
        
        result = []
        for gk_pos in gk_xy:
            d0 = np.linalg.norm(gk_pos - team_0_centroid)
            d1 = np.linalg.norm(gk_pos - team_1_centroid)
            result.append(0 if d0 < d1 else 1)
        
        return np.array(result)
    
    def detect(self, frame: np.ndarray, conf_threshold: float = 0.3) -> List[Detection]:
        """Perform raw detection without multi-frame tracking logic integration here."""
        # For this tracker, we usually want joint detection and tracking
        return self.detect_and_track(frame, conf_threshold)

    def detect_and_track(self, frame: np.ndarray, conf_threshold: float = 0.3) -> List[Detection]:
        """
        Run full detection + tracking + team assignment pipeline.
        Returns list of Detection objects compatible with the pG processor.
        """
        
        # ---- STEP 1: DETECT ----
        if self.use_roboflow:
            raw_detections = self.inference_client.detect_players(frame, confidence=conf_threshold)
            if raw_detections is None:
                return []
        elif self.fallback_model is not None:
            results = self.fallback_model(frame, conf=conf_threshold, verbose=False,
                                          device=self.device, half=self.half)[0]
            raw_detections = sv.Detections.from_ultralytics(results)
        else:
            return []
        
        if raw_detections is None or len(raw_detections) == 0:
            return []
        
        # ---- STEP 2: SPLIT DETECTIONS ----
        if self.use_roboflow:
            # Roboflow model: 0=ball, 1=goalkeeper, 2=player, 3=referee
            ball_det = raw_detections[raw_detections.class_id == BALL_ID]
            ball_det.xyxy = sv.pad_boxes(xyxy=ball_det.xyxy, px=10)
            
            non_ball = raw_detections[raw_detections.class_id != BALL_ID]
            non_ball = non_ball.with_nms(threshold=0.5, class_agnostic=True)
            non_ball = self.tracker.update_with_detections(detections=non_ball)
            
            gk_det = non_ball[non_ball.class_id == GOALKEEPER_ID]
            player_det = non_ball[non_ball.class_id == PLAYER_ID]
            referee_det = non_ball[non_ball.class_id == REFEREE_ID]
        else:
            # COCO model fallback: 0=person, 32=sports_ball
            person_mask = raw_detections.class_id == 0
            ball_mask = raw_detections.class_id == 32
            
            ball_det = raw_detections[ball_mask]
            if len(ball_det) > 0:
                ball_det.xyxy = sv.pad_boxes(xyxy=ball_det.xyxy, px=10)
            
            non_ball = raw_detections[person_mask]
            non_ball = non_ball.with_nms(threshold=0.5, class_agnostic=True)
            non_ball = self.tracker.update_with_detections(detections=non_ball)
            
            player_det = non_ball
            gk_det = sv.Detections.empty()
            referee_det = sv.Detections.empty()
        
        # ---- STEP 3: TEAM CLASSIFICATION ----
        if len(player_det) > 0:
            player_crops = [sv.crop_image(frame, xyxy) for xyxy in player_det.xyxy]
            
            # Filter valid crops for fitting
            if not self.team_classifier_fitted:
                valid_for_buffer = [c for c in player_crops if self._is_valid_crop(c)]
                self._crop_buffer.extend(valid_for_buffer)
                if len(self._crop_buffer) >= 20:
                    self._fit_team_classifier(self._crop_buffer)
            
            if self.team_classifier_fitted and self.team_classifier is not None:
                # Only predict on valid crops; assign fallback to invalid ones
                valid_mask = [self._is_valid_crop(c) for c in player_crops]
                valid_crops = [c for c, v in zip(player_crops, valid_mask) if v]
                
                if valid_crops:
                    try:
                        predictions = self.team_classifier.predict(valid_crops)
                        full_predictions = np.zeros(len(player_crops), dtype=int)
                        j = 0
                        for i, v in enumerate(valid_mask):
                            if v:
                                full_predictions[i] = predictions[j]
                                j += 1
                        player_det.class_id = full_predictions
                    except Exception as e:
                        logger.warning(f"Team prediction error: {e}")
                        centers = player_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                        median_x = np.median(centers[:, 0])
                        player_det.class_id = np.array(
                            [0 if c[0] < median_x else 1 for c in centers], dtype=int
                        )
                else:
                    centers = player_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                    median_x = np.median(centers[:, 0])
                    player_det.class_id = np.array(
                        [0 if c[0] < median_x else 1 for c in centers], dtype=int
                    )
            else:
                # Fallback: use x-position heuristic until classifier is ready
                centers = player_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                median_x = np.median(centers[:, 0])
                player_det.class_id = np.array(
                    [0 if c[0] < median_x else 1 for c in centers], dtype=int
                )
        
        # Assign GKs to nearest team
        if len(gk_det) > 0 and len(player_det) > 0:
            gk_det.class_id = self._resolve_gk_team(player_det, gk_det)
        
        # ---- STEP 4: CONVERT TO Detection OBJECTS ----
        output_detections = []
        
        # Ball
        for i in range(len(ball_det)):
            x1, y1, x2, y2 = map(int, ball_det.xyxy[i])
            center = ((x1+x2)//2, (y1+y2)//2)
            d = Detection(
                class_id=0, class_name="ball",
                confidence=float(ball_det.confidence[i]) if ball_det.confidence is not None else 0.5,
                bbox=(x1, y1, x2, y2), center=center, track_id=None
            )
            output_detections.append(d)
        
        # Players + GKs
        for det_group, cls_name in [(player_det, "player"), (gk_det, "player")]:
            for i in range(len(det_group)):
                x1, y1, x2, y2 = map(int, det_group.xyxy[i])
                center = ((x1+x2)//2, (y1+y2)//2)
                tid = int(det_group.tracker_id[i]) if det_group.tracker_id is not None else None
                team_id = int(det_group.class_id[i]) if det_group.class_id is not None else -1
                
                d = Detection(
                    class_id=team_id, class_name=cls_name,
                    confidence=float(det_group.confidence[i]) if det_group.confidence is not None else 0.5,
                    bbox=(x1, y1, x2, y2), center=center, track_id=tid
                )
                d.team = "home" if team_id == 0 else "away"
                output_detections.append(d)
        
        # Referees
        for i in range(len(referee_det)):
            x1, y1, x2, y2 = map(int, referee_det.xyxy[i])
            center = ((x1+x2)//2, (y1+y2)//2)
            tid = int(referee_det.tracker_id[i]) if referee_det.tracker_id is not None else None
            
            d = Detection(
                class_id=3, class_name="referee",
                confidence=float(referee_det.confidence[i]) if referee_det.confidence is not None else 0.5,
                bbox=(x1, y1, x2, y2), center=center, track_id=tid
            )
            d.team = "other"
            output_detections.append(d)
        
        return output_detections

    def detect_and_track_batch(self, frames: List[np.ndarray], conf_threshold: float = 0.3) -> List[List[Detection]]:
        """
        Batched implementation for ultra-fast processing using RT-DETR/YOLO batched inference.
        ByteTrack and TeamClassifier are still stateful and process sequentially over the batched detections.
        """
        import supervision as sv
        
        if self.use_roboflow or self.fallback_model is None:
            return [self.detect_and_track(f, conf_threshold) for f in frames]
            
        # 1. Batched GPU inference
        results = self.fallback_model(frames, conf=conf_threshold, verbose=False,
                                      device=self.device, half=self.half)
                                      
        batch_output = []
        for frame_idx, result in enumerate(results):
            raw_detections = sv.Detections.from_ultralytics(result)
            frame = frames[frame_idx]
            
            if raw_detections is None or len(raw_detections) == 0:
                batch_output.append([])
                continue
                
            # COCO model fallback: 0=person, 32=sports_ball
            person_mask = raw_detections.class_id == 0
            ball_mask = raw_detections.class_id == 32
            
            ball_det = raw_detections[ball_mask]
            if len(ball_det) > 0:
                ball_det.xyxy = sv.pad_boxes(xyxy=ball_det.xyxy, px=10)
            
            non_ball = raw_detections[person_mask]
            non_ball = non_ball.with_nms(threshold=0.5, class_agnostic=True)
            non_ball = self.tracker.update_with_detections(detections=non_ball)
            
            player_det = non_ball
            gk_det = sv.Detections.empty()
            referee_det = sv.Detections.empty()
            
            # Team classification
            if len(player_det) > 0:
                player_crops = [sv.crop_image(frame, xyxy) for xyxy in player_det.xyxy]
                if not self.team_classifier_fitted:
                    valid_for_buffer = [c for c in player_crops if self._is_valid_crop(c)]
                    self._crop_buffer.extend(valid_for_buffer)
                    if len(self._crop_buffer) >= 20:
                        self._fit_team_classifier(self._crop_buffer)
                
                if self.team_classifier_fitted and self.team_classifier is not None:
                    valid_mask = [self._is_valid_crop(c) for c in player_crops]
                    valid_crops = [c for c, v in zip(player_crops, valid_mask) if v]
                    
                    if valid_crops:
                        try:
                            predictions = self.team_classifier.predict(valid_crops)
                            full_predictions = np.zeros(len(player_crops), dtype=int)
                            j = 0
                            for i, v in enumerate(valid_mask):
                                if v:
                                    full_predictions[i] = predictions[j]
                                    j += 1
                            player_det.class_id = full_predictions
                        except Exception as e:
                            centers = player_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                            median_x = np.median(centers[:, 0])
                            player_det.class_id = np.array(
                                [0 if c[0] < median_x else 1 for c in centers], dtype=int
                            )
                    else:
                        centers = player_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                        median_x = np.median(centers[:, 0])
                        player_det.class_id = np.array(
                            [0 if c[0] < median_x else 1 for c in centers], dtype=int
                        )
                else:
                    centers = player_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                    median_x = np.median(centers[:, 0])
                    player_det.class_id = np.array(
                        [0 if c[0] < median_x else 1 for c in centers], dtype=int
                    )
            
            output_detections = []
            
            for i in range(len(ball_det)):
                x1, y1, x2, y2 = map(int, ball_det.xyxy[i])
                center = ((x1+x2)//2, (y1+y2)//2)
                d = Detection(
                    class_id=0, class_name="ball",
                    confidence=float(ball_det.confidence[i]) if ball_det.confidence is not None else 0.5,
                    bbox=(x1, y1, x2, y2), center=center, track_id=None
                )
                output_detections.append(d)
            
            for det_group, cls_name in [(player_det, "player"), (gk_det, "player")]:
                for i in range(len(det_group)):
                    x1, y1, x2, y2 = map(int, det_group.xyxy[i])
                    center = ((x1+x2)//2, (y1+y2)//2)
                    tid = int(det_group.tracker_id[i]) if det_group.tracker_id is not None else None
                    team_id = int(det_group.class_id[i]) if det_group.class_id is not None else -1
                    
                    d = Detection(
                        class_id=team_id, class_name=cls_name,
                        confidence=float(det_group.confidence[i]) if det_group.confidence is not None else 0.5,
                        bbox=(x1, y1, x2, y2), center=center, track_id=tid
                    )
                    d.team = "home" if team_id == 0 else "away"
                    output_detections.append(d)
                    
            batch_output.append(output_detections)
            
        return batch_output
