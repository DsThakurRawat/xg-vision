"""
xG Vision - Advanced CV Integration
====================================

This module extends cv_integration.py with advanced features:
1. K-Means Team Color Sorting
2. Player Re-Identification (Re-ID) with ByteTrack
3. Auto-Dynamic Pitch Calibration (Homography tracking)

Author: Rishabh Vats
LinkedIn: linkedin.com/in/rishabhvats9
"""

import numpy as np
import cv2
import json
import os
import logging
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from collections import deque
from pydantic import Field

from src.cv_integration import Detection, FootballDetector, HomographyTransformer, SimpleXGCalculator, PITCH_LENGTH, PITCH_WIDTH
from src.keypoint_tracker import PitchKeypointDetector, REFERENCE_KEYPOINTS_METERS
from src.analytics.reid_engine import ReIDFeatureExtractor
from src.config import settings

# =============================================================================
# DATA CLASSES & EXTENSIONS
# =============================================================================

@dataclass
class TrackedPlayer:
    """Maintains state for a persistently tracked player."""
    track_id: int
    class_name: str
    last_center: Tuple[int, int]
    last_bbox: Tuple[int, int, int, int]
    color_history: deque  # deque of dominant BGR colors
    assigned_team: Optional[str] = None  # "home", "away", "gk", "referee"
    confidence_score: float = 0.0
    
    embedding_buffer: deque = Field(default_factory=lambda: deque(maxlen=settings.REID_BUFFER_SIZE))
    
    def __post_init__(self):
        # Store last N colors to smooth out lighting changes/occlusions
        if not hasattr(self, 'color_history') or self.color_history is None:
            self.color_history = deque(maxlen=30)
        if not hasattr(self, 'embedding_buffer') or self.embedding_buffer is None:
            self.embedding_buffer = deque(maxlen=settings.REID_BUFFER_SIZE)
            
    def get_mean_embedding(self) -> Optional[np.ndarray]:
        """Calculate the average neural embedding for stable identification."""
        if not self.embedding_buffer:
            return None
        return np.mean(np.array(self.embedding_buffer), axis=0)
            
    def get_smoothed_color(self) -> Optional[Tuple[int, int, int]]:
        """Return the median color from history to avoid flicker."""
        if not self.color_history:
            return None
        colors_np = np.array(self.color_history)
        median_color = np.median(colors_np, axis=0).astype(int)
        return tuple(median_color)

# =============================================================================
# 1. TEAM COLOR EXTRACTOR (K-MEANS)
# =============================================================================

class TeamColorExtractor:
    """
    Extracts dominant jersey colors and classifies teams using K-Means.
    """
    def __init__(self, n_teams=3, seed_home_bgr: Optional[Tuple[int, int, int]] = None, seed_away_bgr: Optional[Tuple[int, int, int]] = None):
        self.n_teams = n_teams
        self.team_colors = {} # dict mapping team name to BGR color
        self.kmeans = None
        self.is_calibrated = False
        
        # Manually Seed the Algorithm if colors are provided
        if seed_home_bgr and seed_away_bgr:
            self.team_colors['home'] = seed_home_bgr
            self.team_colors['away'] = seed_away_bgr
            self.is_calibrated = True # Skip initial random guessing

    def _get_player_roi(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Extract the upper body of the player from the bounding box."""
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        # Typically, the jersey is in the upper half (excluding the head)
        # So we take 15% to 60% of the box height
        y1_shirt = y1 + int(h * 0.15)
        y2_shirt = y1 + int(h * 0.60)
        
        # Ensure within frame bounds
        x1, y1_shirt = max(0, x1), max(0, y1_shirt)
        x2, y2_shirt = min(frame.shape[1], x2), min(frame.shape[0], y2_shirt)
        
        return frame[y1_shirt:y2_shirt, x1:x2]

    def _mask_pitch_green(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Return pixels from ROI that are NOT pitch green."""
        if roi_bgr.size == 0:
            return np.array([])
            
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        # Define range for green grass
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        
        # Create mask for grass
        grass_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Invert mask to get player pixels
        player_mask = cv2.bitwise_not(grass_mask)
        
        # Apply mask
        player_pixels = roi_bgr[player_mask > 0]
        return player_pixels

    def extract_dominant_color(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[Tuple[int, int, int]]:
        """Find the dominant color inside the player's bounding box."""
        roi = self._get_player_roi(frame, bbox)
        pixels = self._mask_pitch_green(roi)
        
        if len(pixels) < 10:  # Not enough non-green pixels (e.g., highly occluded)
            return None
            
        # Reshape for K-Means
        pixels = np.float32(pixels)
        
        # Define criteria and apply kmeans (k=1 to find the single most dominant non-green color)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(pixels, 1, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        dominant_color = centers[0].astype(int)
        return tuple(dominant_color)
        
    def dynamic_team_update(self, active_colors: List[Tuple[int, int, int]]):
        """
        Dynamically updates team color centroids using Exponential Moving Average.
        Matches each player's color to the closest existing team seed, then updates
        that team's centroid. This completely prevents drift if only one team 
        is visible on the camera (the missing team's color will remain pristine).
        """
        if not self.is_calibrated:
            return False
            
        old_h = np.array(self.team_colors['home'])
        old_a = np.array(self.team_colors['away'])
        
        home_pixels = []
        away_pixels = []
        
        # Sort each active player into their respective team buckets
        for color in active_colors:
            c = np.array(color)
            dist_h = np.linalg.norm(c - old_h)
            dist_a = np.linalg.norm(c - old_a)
            
            # Reject outliers (e.g. Referee in yellow, Keeper in neon green)
            if min(dist_h, dist_a) > 90:
                continue
                
            if dist_h < dist_a:
                home_pixels.append(c)
            else:
                away_pixels.append(c)
                
        # Gentle EMA update (5% shift per frame) to accommodate lighting changes
        alpha = 0.05
        
        # Only update the Home color if Home players were actually seen
        if home_pixels:
            avg_h = np.mean(home_pixels, axis=0)
            new_h = (1 - alpha) * old_h + alpha * avg_h
            self.team_colors['home'] = tuple(new_h.astype(int))
            
        # Only update the Away color if Away players were actually seen
        if away_pixels:
            avg_a = np.mean(away_pixels, axis=0)
            new_a = (1 - alpha) * old_a + alpha * avg_a
            self.team_colors['away'] = tuple(new_a.astype(int))
            
        return True
        
    def predict_team(self, color: Tuple[int, int, int]) -> str:
        """Calculates distance to known team colors to assign a team."""
        if not self.is_calibrated:
            return "unknown"
            
        c = np.array(color)
        dist_home = np.linalg.norm(c - np.array(self.team_colors['home']))
        dist_away = np.linalg.norm(c - np.array(self.team_colors['away']))
        
        # Outlier Detection for Goalkeepers and Referees (Yellow/Black kits usually far from Home/Away)
        if min(dist_home, dist_away) > 90:
            return "other"
                
        if dist_home < dist_away:
            return "home"
        return "away"

# =============================================================================
# 2. PLAYER RE-IDENTIFICATION TRACKER
# =============================================================================

class PlayerTracker(FootballDetector):
    """
    Wraps FootballDetector to add persistent tracking and team assignments.
    """
    def __init__(self, model_path: Optional[str] = None, seed_home_bgr: Optional[Tuple[int, int, int]] = None, seed_away_bgr: Optional[Tuple[int, int, int]] = None):
        super().__init__(model_path)
        self.color_extractor = TeamColorExtractor(n_teams=2, seed_home_bgr=seed_home_bgr, seed_away_bgr=seed_away_bgr) 
        self.reid_engine = ReIDFeatureExtractor()
        self.active_tracks: Dict[int, TrackedPlayer] = {}
        self.gallery: Dict[int, TrackedPlayer] = {} # Lost tracks for Re-ID recovery
        self.track_age: Dict[int, int] = {} # Keep track of how long a track has been lost
        
    def is_on_pitch(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """Check if the bottom of the bounding box (the feet) is standing on or near green grass."""
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        frame_h, frame_w = frame.shape[:2]
        
        # Look at the area strictly around the feet: 10% above the bottom edge, 20% below
        y_start = max(0, y2 - int(h * 0.1))
        y_end = min(frame_h, y2 + int(h * 0.2))
        x_start = max(0, x1)
        x_end = min(frame_w, x2)
        
        roi = frame[y_start:y_end, x_start:x_end]
        if roi.size == 0:
            return False
            
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        grass_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Calculate percentage of green pixels around the feet
        green_ratio = cv2.countNonZero(grass_mask) / (roi.shape[0] * roi.shape[1] + 1e-6)
        
        # If less than 5% of the area around the feet is green grass, they are off the pitch
        return green_ratio > 0.05
        
    def detect_and_track_advanced(self, frame: np.ndarray, conf_threshold: float = 0.3) -> List[Detection]:
        """
        Detects, tracks, extracts colors, and assigns teams.
        Overrides base detector to use high-resolution inference and specific confidence bounds.
        """
        # Overriding base call to directly use imgsz=1280 (crucial for wide-angle broadcast matches)
        # GPU + FP16 auto-detection is handled at the AdvancedXGVideoProcessor level.
        import torch
        use_gpu = torch.cuda.is_available()
        results = self.model.track(
            frame, persist=True, conf=0.1, imgsz=1280, verbose=False,
            device='cuda' if use_gpu else 'cpu',
            half=use_gpu  # FP16 half-precision on GPU only
        )[0]
        
        advanced_detections = []
        
        # 1. Gather all raw detections from tracking
        for box in results.boxes:
            conf = float(box.conf)
            class_id = int(box.cls)
            
            # Map COCO or custom classes
            if hasattr(self, 'using_coco') and self.using_coco:
                if class_id == 0:
                    class_name = "player"
                elif class_id == 32:
                    class_name = "ball"
                else:
                    continue
            else:
                det_classes = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
                class_name = det_classes.get(class_id, "unknown")
                
            # Precision thresholds (Balls are tiny - need lower conf threshold and size filter)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            if class_name == "ball" and conf < 0.12:
                # Approximate area from bbox width*height; ignore unrealistic sizes
                w = x2 - x1
                h = y2 - y1
                area = w * h
                if area < 20 or area > 500:
                    continue
            elif class_name == "player" and conf < conf_threshold:
                continue
            elif class_name != "player" and class_name != "ball" and conf < conf_threshold:
                continue
            
            # Filter non-pitch people (cameramen, substitutes behind ad boards)
            if class_name == "player":
                if not self.is_on_pitch(frame, (x1, y1, x2, y2)):
                    continue
                    
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            tid = int(box.id) if box.id is not None else None
            
            # --- Deep Re-ID Global ID Linking ---
            # If tracking lost ID but we have a new detection, try to recover from Gallery
            if tid is None and class_name == "player":
                img_h, img_w = frame.shape[:2]
                crop = frame[max(0, y1):min(img_h, y2), max(0, x1):min(img_w, x2)]
                new_emb = self.reid_engine.extract(crop)
                
                best_sim = -1
                best_tid = None
                
                for gid, gplayer in self.gallery.items():
                    g_emb = gplayer.get_mean_embedding()
                    if g_emb is not None:
                        sim = self.reid_engine.compute_similarity(new_emb, g_emb)
                        if sim > best_sim:
                            best_sim = sim
                            best_tid = gid
                
                if best_tid is not None and best_sim > settings.REID_SIMILARITY_THRESHOLD:
                    tid = best_tid
                    # Move from Gallery back to Active
                    self.active_tracks[tid] = self.gallery.pop(tid)
                    self.track_age.pop(tid, None)
                    import logging
                    logging.info(f"✨ Deep Re-ID Recovered Track ID: {tid} (Sim: {best_sim:.2f})")
            # ------------------------------------

            det = Detection(
                class_id=class_id, class_name=class_name, confidence=conf,
                bbox=(x1, y1, x2, y2), center=center, track_id=tid
            )
            
            # Update history queues
            if det.class_name == "player" and tid is not None:
                color = self.color_extractor.extract_dominant_color(frame, det.bbox)
                
                if tid not in self.active_tracks:
                    self.active_tracks[tid] = TrackedPlayer(
                        track_id=tid, class_name=det.class_name,
                        last_center=det.center, last_bbox=det.bbox,
                        color_history=deque(maxlen=30)
                    )
                
                track_info = self.active_tracks[tid]
                track_info.last_center = det.center
                track_info.last_bbox = det.bbox
                if color:
                    track_info.color_history.append(color)
                
                # Update Embedding Buffer
                img_h, img_w = frame.shape[:2]
                crop = frame[max(0, y1):min(img_h, y2), max(0, x1):min(img_w, x2)]
                emb = self.reid_engine.extract(crop)
                track_info.embedding_buffer.append(emb)
                    
            advanced_detections.append(det)
            
        # 4. Gallery Maintenance (Move lost ids to Gallery, cleanup old ones)
        curr_tids = {d.track_id for d in advanced_detections if d.track_id is not None}
        lost_tids = [tid for tid in self.active_tracks if tid not in curr_tids]
        
        for tid in lost_tids:
            self.gallery[tid] = self.active_tracks.pop(tid)
            self.track_age[tid] = 0
            
        # Age gallery tracks and remove stale ones
        stale_tids = []
        for tid in self.gallery:
            self.track_age[tid] += 1
            if self.track_age[tid] > settings.GALLERY_MAX_AGE:
                stale_tids.append(tid)
        
        for tid in stale_tids:
            self.gallery.pop(tid)
            self.track_age.pop(tid)

        # 2. Dynamic Team Calibration (Updates K-Means centroids using CURRENT active players)
        active_tids = [d.track_id for d in advanced_detections if d.class_name == "player" and d.track_id is not None]
        active_colors = []
        for tid in active_tids:
            col = self.active_tracks[tid].get_smoothed_color()
            if col: active_colors.append(col)
            
        # Dynamically evaluate the active pitch
        self.color_extractor.dynamic_team_update(active_colors)
            
        # 3. Assign Teams Post-Calibration
        for det in advanced_detections:
            if det.class_name == "player" and det.track_id is not None:
                col = self.active_tracks[det.track_id].get_smoothed_color()
                if col and self.color_extractor.is_calibrated:
                    det.team = self.color_extractor.predict_team(col)
                    self.active_tracks[det.track_id].assigned_team = det.team
                        
        return advanced_detections

# =============================================================================
# 3. AUTO-DYNAMIC PITCH CALIBRATION
# =============================================================================

class DynamicHomography(HomographyTransformer):
    """
    Automatically calculates homography matrix dynamically per frame
    using a Neural Network Keypoint Tracker (YOLO-Pose) mapped directly 
    to a perfect 2D reference pitch.
    """
    def __init__(self):
        super().__init__()
        self.smoothing_factor = 0.2  # Alpha for EMA to smooth camera shake
        self.keypoint_model = PitchKeypointDetector()
        
    def update_calibration_from_frame(self, frame: np.ndarray):
        """
        Uses the Neural Network to detect 2D physical pitch landmarks on the current frame.
        Computes the Homography mapping from Screen Pixels -> Math Pitch.
        """
        if not self.keypoint_model.is_active:
            return

        # 1. Ask Neural Network for pitch landmarks
        detected_screen_pts = self.keypoint_model.detect_keypoints(frame, conf_threshold=0.5)
        
        # We need at least 4 coplanar points to calculate a perspective transform
        if len(detected_screen_pts) >= 4:
            src_pts = []
            dst_pts = []
            
            for kpt_id, screen_xy in detected_screen_pts.items():
                if kpt_id in REFERENCE_KEYPOINTS_METERS:
                    src_pts.append(screen_xy)
                    # Convert reference meters to internal padding scale for drawing
                    real_math_x, real_math_y = REFERENCE_KEYPOINTS_METERS[kpt_id]
                    # We map this to the exact coordinate space our HomographyTransformer uses
                    # Note: HomographyTransformer has its own internal PADDING variables, 
                    # but for raw mathematical mapping to xG, the raw meters work.
                    dst_pts.append((real_math_x, real_math_y))
            
            if len(src_pts) >= 4:
                src_pts = np.array(src_pts, dtype=np.float32)
                dst_pts = np.array(dst_pts, dtype=np.float32)
                
                # 2. Calculate the robust mathematical map (RANSAC rejects bad AI guesses)
                new_H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                
                if new_H is not None:
                    # 3. Smooth the map over time (EMA) to prevent visual jitter on the markers
                    if self.H is not None:
                        self.H = (self.smoothing_factor * new_H) + ((1 - self.smoothing_factor) * self.H)
                    else:
                        self.H = new_H
                        self.is_calibrated = True

    def draw_pitch_lines_demo(self, frame: np.ndarray) -> np.ndarray:
        """Helper visualizer to show the Neural Network Keypoints."""
        out_frame = frame.copy()
        
        if self.keypoint_model.is_active:
            kpts = self.keypoint_model.detect_keypoints(frame, conf_threshold=0.5)
            for kpt_id, (x, y) in kpts.items():
                # Draw neon dots on the pitch landmarks chosen by the AI
                cv2.circle(out_frame, (x, y), 8, (0, 255, 255), -1)
                cv2.putText(out_frame, f"ID:{kpt_id}", (x + 10, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                
        return out_frame

# =============================================================================
# MAIN PROCESSOR EXTENSION
# =============================================================================

class AdvancedXGVideoProcessor:
    """Uses PlayerTracker and DynamicHomography."""
    def __init__(self):
        # =====================================================================
        # MANUAL TEAM COLOR SEEDING (BGR Format)
        # =====================================================================
        # Edit these variables to hard-lock the AI tracker to specific clubs.
        # BGR (Blue, Green, Red) - Not perfectly accurate RGB, OpenCV uses BGR.
        # Examples: Pure Red = (0, 0, 255), Pure Blue = (255, 0, 0), White = (255, 255, 255)
        # For Barcelona (Red/Blue mix) vs Getafe (White):
        
        SEED_HOME = (255, 255, 0)   # Light Blue (City) in BGR
        SEED_AWAY = (0, 0, 255)   # Red (Brentford) in BGR
        # =====================================================================
        
        self.detector = PlayerTracker(seed_home_bgr=SEED_HOME, seed_away_bgr=SEED_AWAY)
        self.homography = DynamicHomography()
        self.xg_calc = SimpleXGCalculator()
        
        # =====================================================================
        # PERFORMANCE TUNING
        # =====================================================================
        # Frame Skipping: only run YOLO every N-th frame.
        # Skipped frames reuse the previous overlay (detection boxes + xG text).
        # 1 = process every frame (slowest, best quality)
        # 2 = process every other frame (~2× faster, barely noticeable)
        # 3 = process every 3rd frame  (~3× faster, slight jitter)
        self.frame_skip_interval = 2
        self.last_drawn_frame = None  # cached overlay for skipped frames
        
        # GPU: auto-detect CUDA and use half-precision (FP16) for speed
        import torch
        self.use_gpu = torch.cuda.is_available()
        self.device = 'cuda' if self.use_gpu else 'cpu'
        if self.use_gpu:
            gpu_name = torch.cuda.get_device_name(0)
            import logging
            logging.info(f"🚀 GPU detected: {gpu_name}. Using CUDA + FP16 half-precision.")
        # =====================================================================
        
        # State for Persistent xG Banner and Cumulative Stats
        self.last_xg_text = None
        self.last_xg_pos = None
        self.xg_display_frames = 0
        self.max_display_frames = 75  # ~2.5 secs at 30 fps
        
        self.cumulative_xg = {"home": 0.0, "away": 0.0}
        self.cumulative_vision_xg = {"home": 0.0, "away": 0.0}
        self.shot_cooldown = 0
        
        # ---------------------------------------------------------------
        # EMA Ball Position Fallback
        # ---------------------------------------------------------------
        self.prev_ball_center = None
        self.ball_miss_frames = 0
        self.ball_miss_max = 8
        
        # ---------------------------------------------------------------
        # Player Brilliance Multipliers (loaded from JSON)
        # ---------------------------------------------------------------
        # File: data/player_multipliers.json
        # Contains per-player historical conversion rates for the 2024 season.
        # To change the match, edit that JSON file.
        self.player_multipliers = {"home": {}, "away": {}, "default": 1.0}
        multiplier_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "player_multipliers.json")
        if os.path.exists(multiplier_path):
            try:
                with open(multiplier_path, "r") as f:
                    data = json.load(f)
                for side in ["home", "away"]:
                    if side in data and "players" in data[side]:
                        # Build a flat lookup:  { track_id_placeholder -> multiplier }
                        # Since we can't match by name at runtime, we store the
                        # AVERAGE multiplier per team and use it as the team-level factor.
                        mults = [p["multiplier"] for p in data[side]["players"].values()]
                        self.player_multipliers[side]["_avg"] = sum(mults) / len(mults) if mults else 1.0
                        # Also store individual values for future jersey-number matching
                        for name, info in data[side]["players"].items():
                            self.player_multipliers[side][name.lower()] = info["multiplier"]
                self.player_multipliers["default"] = data.get("default_multiplier", 1.0)
                import logging
                logging.info(f"Loaded player multipliers for {data.get('home', {}).get('team_name', '?')} vs {data.get('away', {}).get('team_name', '?')}")
            except Exception as e:
                import logging
                logging.warning(f"Could not load player multipliers: {e}")

    def load_video(self, input_path: str, output_path: str, max_frames: Optional[int] = None):
        cap = cv2.VideoCapture(input_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Init base homography assumption
        self.homography.create_demo_calibration(width, height)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        return cap, out, width, height

    def draw_sleek_overlay(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        out_frame = frame.copy()
        
        # Dynamically pull the exact team colors from the Extractor so the 
        # bounding boxes perfectly match the team jerseys (e.g. City = Light Blue, Brentford = Red)
        team_colors = self.detector.color_extractor.team_colors
        base_home_color = team_colors.get('home', (255, 255, 255))
        base_away_color = team_colors.get('away', (200, 200, 200))
        
        # BGR format for OpenCV
        palette = {
            "home": base_home_color,
            "away": base_away_color,
            "other": (50, 255, 255),   # Neon Yellow (Ref/GK)
            "referee": (50, 255, 255), # Neon Yellow
            "gk": (50, 255, 255),      # Neon Yellow
            "ball": (0, 165, 255),     # Neon Orange
            "unknown": (150, 150, 150) # Gray
        }
        
        ball_det = None
        
        for det in detections:
            # === STRICT PITCH CONFINES FILTER ===
            # Do not mark or label anything outside the white lines of the pitch.
            try:
                pitch_coord = self.homography.pixel_to_pitch(det.bottom_center)
                if not (0 <= pitch_coord.x <= PITCH_LENGTH and 0 <= pitch_coord.y <= PITCH_WIDTH):
                    continue  # Object is physically mapping out of bounds, skip drawing
            except ValueError:
                # If homography isn't calibrated yet, we fallback to drawing them
                pass
            # ====================================
            
            x1, y1, x2, y2 = det.bbox
            w = x2 - x1
            h = y2 - y1
            
            if det.class_name == "ball":
                color = palette["ball"]
                ball_det = det
                # Update EMA state: we have a real detection
                self.prev_ball_center = det.center
                self.ball_miss_frames = 0
            else:
                color = palette.get(det.team if det.team else "unknown", palette["unknown"])
                
            # Draw sleek bounding box (corners only)
            corner_len = max(5, int(min(w, h) * 0.25))
            t = 2 # thickness
            
            # Top-left
            cv2.line(out_frame, (x1, y1), (x1 + corner_len, y1), color, t)
            cv2.line(out_frame, (x1, y1), (x1, y1 + corner_len), color, t)
            # Top-right
            cv2.line(out_frame, (x2, y1), (x2 - corner_len, y1), color, t)
            cv2.line(out_frame, (x2, y1), (x2, y1 + corner_len), color, t)
            # Bottom-left
            cv2.line(out_frame, (x1, y2), (x1 + corner_len, y2), color, t)
            cv2.line(out_frame, (x1, y2), (x1, y2 - corner_len), color, t)
            # Bottom-right
            cv2.line(out_frame, (x2, y2), (x2 - corner_len, y2), color, t)
            cv2.line(out_frame, (x2, y2), (x2, y2 - corner_len), color, t)
            
            # Draw semi-transparent label tag
            label = ""
            if det.class_name == "player" and det.track_id is not None:
                team_str = det.team.upper() if det.team else "UNK"
                label = f"ID:{det.track_id} {team_str}"
            elif det.class_name != "player":
                label = det.class_name.upper()
                
            if label:
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
                
                # Text box background with alpha blending
                overlay = out_frame.copy()
                cv2.rectangle(overlay, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1)
                alpha = 0.6
                cv2.addWeighted(overlay, alpha, out_frame, 1 - alpha, 0, out_frame)
                
                # Dark Text for contrast
                cv2.putText(out_frame, label, (x1 + 5, y1 - 5), font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
                
        # --- EMA Ball Fallback: use last known position if detection missed ---
        if ball_det is None and self.prev_ball_center is not None and self.ball_miss_frames < self.ball_miss_max:
            self.ball_miss_frames += 1
            # Create a lightweight dummy detection at the last known centre
            class _FallbackBall:
                def __init__(self, center):
                    self.center = center
                    self.bottom_center = center
                    self.class_name = "ball"
            ball_det = _FallbackBall(self.prev_ball_center)
        elif ball_det is None:
            # Exceeded miss window — reset
            self.prev_ball_center = None
            self.ball_miss_frames = 0
            
        # --- Handle Cumulative and Persistent xG ---
        if self.shot_cooldown > 0:
            self.shot_cooldown -= 1
        if self.xg_display_frames > 0:
            self.xg_display_frames -= 1
            
        # Find nearest player to the ball to assign the xG
        closest_player_team = None
        if ball_det:
            min_dist = float('inf')
            for det in detections:
                if det.class_name == "player" and det.team in ["home", "away"]:
                    px, py = det.center
                    bx, by = ball_det.center
                    dist = ((px - bx)**2 + (py - by)**2)**0.5
                    if dist < min_dist:
                        min_dist = dist
                        closest_player_team = det.team
            try:
                # Convert pixel coordinate to pitch coordinate
                pitch_coord = self.homography.pixel_to_pitch(ball_det.bottom_center)
                # Calculate metrics
                std_xg = self.xg_calc.calculate_standard_xg(pitch_coord)
                
                # Look up brilliance multiplier for the nearest player's team
                brilliance = self.player_multipliers["default"]
                if closest_player_team and closest_player_team in self.player_multipliers:
                    brilliance = self.player_multipliers[closest_player_team].get("_avg", 1.0)
                
                vision_xg_val, _ = self.xg_calc.calculate_xg_vision(pitch_coord, player_multiplier=brilliance)
                
                # We only consider it a meaningful action (shot/pass calculation) if xG > 0.02
                if std_xg > 0.02:
                    self.last_xg_text = f"xG: {std_xg:.2f} | Vision: {vision_xg_val:.2f}"
                    self.last_xg_pos = ball_det.center
                    self.xg_display_frames = self.max_display_frames
                    
                    # Accumulate if off cooldown
                    if self.shot_cooldown == 0 and closest_player_team:
                        self.cumulative_xg[closest_player_team] += std_xg
                        self.cumulative_vision_xg[closest_player_team] += vision_xg_val
                        self.shot_cooldown = 150 # 5 seconds cooldown
            except ValueError:
                pass # Homography not mapped yet, skip xG overlay
                
        # Draw floating persistent xG banner
        if self.xg_display_frames > 0 and self.last_xg_text and self.last_xg_pos:
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.6
            (w, h), _ = cv2.getTextSize(self.last_xg_text, font, font_scale, 1)
            
            bx, by = self.last_xg_pos
            ox, oy = bx - w // 2, by - 40 # offset above the ball
            
            # Draw dark sleek pill background
            cv2.rectangle(out_frame, (ox - 10, oy - h - 10), (ox + w + 10, oy + 10), (20, 20, 20), -1)
            # Draw xG difference colored text
            cv2.putText(out_frame, self.last_xg_text, (ox, oy), font, font_scale, (0, 255, 255), 1, cv2.LINE_AA)
            
        # --- Draw Header/Footer for Cumulative Stats ---
        frame_h, frame_w = out_frame.shape[:2]
        header_h = 50
        
        # Draw sleek dark top bar
        overlay = out_frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame_w, header_h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.8, out_frame, 0.2, 0, out_frame)
        
        home_text = f"HOME CUMULATIVE  xG: {self.cumulative_xg['home']:.2f} | Vision: {self.cumulative_vision_xg['home']:.2f}"
        away_text = f"AWAY CUMULATIVE  xG: {self.cumulative_xg['away']:.2f} | Vision: {self.cumulative_vision_xg['away']:.2f}"
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Home (Left)
        cv2.putText(out_frame, home_text, (20, 32), font, 0.7, palette["home"], 2, cv2.LINE_AA)
        
        # Away (Right)
        (aw, ah), _ = cv2.getTextSize(away_text, font, 0.7, 2)
        cv2.putText(out_frame, away_text, (frame_w - aw - 20, 32), font, 0.7, palette["away"], 2, cv2.LINE_AA)
        
        return out_frame

# --------------------------------------------------------------
# CLI entry‑point – run the advanced pipeline on any MP4 file
# --------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import os
    import logging
    from tqdm import tqdm
    
    # Set up basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(
        description="Run the advanced CV pipeline (Team‑Color Sorting, Player Re‑ID, Dynamic Homography) on a football video."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to input MP4 video")
    parser.add_argument("-o", "--output", required=True, help="Path to write the output video")
    parser.add_argument("-n", "--max-frames", type=int, default=None,
                        help="Optional limit on processed frames (useful for quick tests)")
    args = parser.parse_args()

    # Validate input
    if not os.path.isfile(args.input):
        logger.error(f"Input video not found: {args.input}")
        raise FileNotFoundError(f"Input video not found: {args.input}")

    logger.info(f"Initializing Advanced CV Pipeline for: {args.input}")
    try:
        processor = AdvancedXGVideoProcessor()
        cap, out, w, h = processor.load_video(args.input, args.output, max_frames=args.max_frames)
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.max_frames:
            total_frames = min(total_frames, args.max_frames)
            
        logger.info(f"Video loaded. Resolution: {w}x{h}. Total frames to process: {total_frames}")

        frame_idx = 0
        
        # Wrap the loop with tqdm for a beautiful progress bar
        with tqdm(total=total_frames, desc="Processing Video", unit="frame") as pbar:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                try:
                    # Frame skipping: only run full inference on key frames
                    if frame_idx % processor.frame_skip_interval == 0:
                        # KEY FRAME: run detection + tracking
                        detections = processor.detector.detect_and_track_advanced(frame)
                        drawn_frame = processor.draw_sleek_overlay(frame, detections)
                        processor.last_drawn_frame = drawn_frame  # cache for skipped frames
                    else:
                        # SKIPPED FRAME: reuse previous overlay
                        if processor.last_drawn_frame is not None:
                            drawn_frame = processor.last_drawn_frame
                        else:
                            drawn_frame = frame  # fallback for very first frame
                    
                    out.write(drawn_frame)
                except Exception as e:
                    logger.error(f"Error processing frame {frame_idx}: {str(e)}")
                    raise e
                    
                frame_idx += 1
                pbar.update(1)
                
                if args.max_frames and frame_idx >= args.max_frames:
                    break

        cap.release()
        out.release()
        logger.info(f"✅ Successfully processed {frame_idx} frames. Output saved to {args.output}")

    except Exception as e:
        logger.critical(f"Pipeline failed: {str(e)}", exc_info=True)
        if 'cap' in locals() and cap is not None:
            cap.release()
        if 'out' in locals() and out is not None:
            out.release()
