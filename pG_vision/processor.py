"""
pG Vision — Video Processor
==============================
Main video processing pipeline using RT-DETR Transformer tracker.
Preserves ALL features from the original xG Vision pipeline:
- Team color seeding
- EMA ball position fallback
- Player brilliance multipliers
- Cumulative xG header bar
- Persistent xG banner
- Frame skipping
- Strict pitch confines filter
- Dynamic jersey-color bounding boxes
"""

import numpy as np
import cv2
import json
import os
import logging
from typing import List, Optional

from src.cv_integration import (
    Detection, SimpleXGCalculator,
    HomographyTransformer
)
from src.config import settings
from src.keypoint_tracker import PitchKeypointDetector

import time
import threading
from queue import Queue, Empty

logger = logging.getLogger(__name__)

class ThreadedVideoReader:
    def __init__(self, cap, max_queue=64):
        self.cap = cap
        self.q = Queue(maxsize=max_queue)
        self.stopped = False
        self.t = threading.Thread(target=self._update, daemon=True)
        self.t.start()
        
    def _update(self):
        while not self.stopped:
            if not self.q.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.stopped = True
                    break
                self.q.put(frame)
            else:
                time.sleep(0.01)
                
    def read(self):
        try:
            return True, self.q.get(timeout=2.0)
        except Empty:
            if self.stopped:
                return False, None
            else:
                return True, self.q.get()
                
    def release(self):
        self.stopped = True
        self.t.join()

class ThreadedVideoWriter:
    def __init__(self, out, max_queue=64):
        self.out = out
        self.q = Queue(maxsize=max_queue)
        self.stopped = False
        self.t = threading.Thread(target=self._write_loop, daemon=True)
        self.t.start()
        
    def _write_loop(self):
        while not self.stopped or not self.q.empty():
            try:
                frame = self.q.get(timeout=0.1)
                self.out.write(frame)
            except Empty:
                pass
                
    def write(self, frame):
        self.q.put(frame)
        
    def release(self):
        self.stopped = True
        self.t.join()


class PGVideoProcessor:
    """
    Posterior Goals Video Processor.
    Uses RT-DETR Transformer for detection while keeping all xG Vision features.
    """
    
    def __init__(self, model_type: str = "rtdetr"):
        # =====================================================================
        # MANUAL TEAM COLOR SEEDING (BGR Format)
        # =====================================================================
        SEED_HOME = (255, 255, 0)    # Light Blue (City) in BGR
        SEED_AWAY = (0, 0, 255)      # Red (Brentford) in BGR
        # =====================================================================
        
        # Choose detection engine
        self.model_type = model_type
        if model_type == "rtdetr":
            from pG_vision.transformer_tracker import TransformerTracker
            self.detector = TransformerTracker(
                model_path=settings.RTDETR_MODEL,
                seed_home_bgr=SEED_HOME or settings.COLORS["home"],
                seed_away_bgr=SEED_AWAY or settings.COLORS["away"]
            )
            logger.info(f"Using RT-DETR Transformer tracker ({settings.RTDETR_MODEL})")
        else:
            # Fallback to YOLO-based tracker from existing pipeline
            from src.cv_advanced import PlayerTracker
            self.detector = PlayerTracker(
                seed_home_bgr=SEED_HOME,
                seed_away_bgr=SEED_AWAY
            )
            logger.info("Using YOLOv8 tracker (fallback)")
        
        self.homography = HomographyTransformer()
        self.keypoint_detector = PitchKeypointDetector()
        self.xg_calc = SimpleXGCalculator()
        
        # Performance tuning from config
        self.frame_skip_interval = settings.FRAME_SKIP_INTERVAL
        self.last_drawn_frame = None
        
        import torch
        self.use_gpu = torch.cuda.is_available()
        self.device = 'cuda' if self.use_gpu else 'cpu'
        if self.use_gpu:
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"🚀 GPU detected: {gpu_name}. FP16 half-precision enabled.")
        
        # Persistent xG State
        self.last_xg_text = None
        self.last_xg_pos = None
        self.xg_display_frames = 0
        self.max_display_frames = 75
        
        self.cumulative_xg = {"home": 0.0, "away": 0.0}
        self.cumulative_vision_xg = {"home": 0.0, "away": 0.0}
        self.shot_cooldown = 0
        
        # EMA Ball Fallback
        self.prev_ball_center = None
        self.ball_miss_frames = 0
        self.ball_miss_max = 8
        
        # Player Multipliers
        self.player_multipliers = {"home": {}, "away": {}, "default": 1.0}
        multiplier_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "player_multipliers.json"
        )
        if os.path.exists(multiplier_path):
            try:
                with open(multiplier_path, "r") as f:
                    data = json.load(f)
                for side in ["home", "away"]:
                    if side in data and "players" in data[side]:
                        mults = [p["multiplier"] for p in data[side]["players"].values()]
                        self.player_multipliers[side]["_avg"] = sum(mults) / len(mults) if mults else 1.0
                        for name, info in data[side]["players"].items():
                            self.player_multipliers[side][name.lower()] = info["multiplier"]
                self.player_multipliers["default"] = data.get("default_multiplier", 1.0)
                logger.info(f"Loaded player multipliers for {data.get('home', {}).get('team_name', '?')} vs {data.get('away', {}).get('team_name', '?')}")
            except Exception as e:
                logger.warning(f"Could not load player multipliers: {e}")
        
        # GNN Tactical (lazy loaded)
        self.gnn_engine = None
        self._gnn_scores = {"defensive_shape": 0, "pressing": 0, "passing_lanes": 0}
    
    def init_gnn(self):
        """Initialize the GNN tactical engine (call after first frame)."""
        try:
            from pG_vision.gnn_tactical import TacticalGNN
            self.gnn_engine = TacticalGNN()
            logger.info("GNN Tactical Engine initialized")
        except Exception as e:
            logger.warning(f"GNN unavailable: {e}. Tactical analysis disabled.")
    
    def load_video(self, input_path: str, output_path: str, max_frames: Optional[int] = None):
        """Load video and prepare writer."""
        cap = cv2.VideoCapture(input_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Init homography
        self.homography.create_demo_calibration(width, height)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        return cap, out, width, height

    def draw_overlay(self, frame: np.ndarray, detections: List[Detection],
                     show_tactics: bool = False) -> np.ndarray:
        """
        Draw the full sleek analytics overlay with all features.
        
        Args:
            frame (np.ndarray): The raw video frame.
            detections (List[Detection]): List of Pydantic Detection objects.
            show_tactics (bool): Whether to draw the tactical GNN visualization.
            
        Returns:
            np.ndarray: The frame with overlays drawn.
        """
        out_frame = frame.copy()
        
        # 1. Update Homography (Auto-Calibration)
        if hasattr(self, 'keypoint_detector') and self.keypoint_detector and self.keypoint_detector.is_active:
            kpts = self.keypoint_detector.detect_keypoints(frame)
            if len(kpts) >= 4:
                self.homography.update_from_keypoints(kpts)
        
        # 2. Dynamic team colors from extractor
        team_colors = self.detector.color_extractor.team_colors
        base_home = team_colors.get('home', (255, 255, 255))
        base_away = team_colors.get('away', (200, 200, 200))
        
        palette = {
            "home": base_home,
            "away": base_away,
            "other": (50, 255, 255),
            "referee": (50, 255, 255),
            "gk": (50, 255, 255),
            "ball": (0, 165, 255),
            "unknown": (150, 150, 150),
        }
        
        ball_det = None
        
        for det in detections:
            # Strict pitch confines filter
            try:
                pitch_coord = self.homography.pixel_to_pitch(det.bottom_center)
                if not (0 <= pitch_coord.x <= settings.PITCH_LENGTH and 0 <= pitch_coord.y <= settings.PITCH_WIDTH):
                    continue
            except (ValueError, AttributeError):
                pass
            
            x1, y1, x2, y2 = det.bbox
            w = x2 - x1
            h = y2 - y1
            
            if det.class_name == "ball":
                color = palette["ball"]
                ball_det = det
                self.prev_ball_center = det.center
                self.ball_miss_frames = 0
            else:
                color = palette.get(det.team if det.team else "unknown", palette["unknown"])
            
            # Sleek corner-only bounding box
            corner_len = max(5, int(min(w, h) * 0.25))
            t = 2
            cv2.line(out_frame, (x1, y1), (x1 + corner_len, y1), color, t)
            cv2.line(out_frame, (x1, y1), (x1, y1 + corner_len), color, t)
            cv2.line(out_frame, (x2, y1), (x2 - corner_len, y1), color, t)
            cv2.line(out_frame, (x2, y1), (x2, y1 + corner_len), color, t)
            cv2.line(out_frame, (x1, y2), (x1 + corner_len, y2), color, t)
            cv2.line(out_frame, (x1, y2), (x1, y2 - corner_len), color, t)
            cv2.line(out_frame, (x2, y2), (x2 - corner_len, y2), color, t)
            cv2.line(out_frame, (x2, y2), (x2, y2 - corner_len), color, t)
            
            # Label
            label = ""
            if det.class_name == "player" and det.track_id is not None:
                team_str = det.team.upper() if det.team else "UNK"
                label = f"ID:{det.track_id} {team_str}"
            elif det.class_name != "player":
                label = det.class_name.upper()
                
            if label:
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, 1)
                overlay = out_frame.copy()
                cv2.rectangle(overlay, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1)
                cv2.addWeighted(overlay, 0.6, out_frame, 0.4, 0, out_frame)
                cv2.putText(out_frame, label, (x1 + 5, y1 - 5), font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
        
        # EMA Ball Fallback
        if ball_det is None and self.prev_ball_center is not None and self.ball_miss_frames < self.ball_miss_max:
            self.ball_miss_frames += 1
            class _FB:
                def __init__(self, c):
                    self.center = c
                    self.bottom_center = c
                    self.class_name = "ball"
            ball_det = _FB(self.prev_ball_center)
        elif ball_det is None:
            self.prev_ball_center = None
            self.ball_miss_frames = 0
        
        # xG Calculation
        if self.shot_cooldown > 0:
            self.shot_cooldown -= 1
        if self.xg_display_frames > 0:
            self.xg_display_frames -= 1
            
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
                pitch_coord = self.homography.pixel_to_pitch(ball_det.bottom_center)
                std_xg = self.xg_calc.calculate_standard_xg(pitch_coord)
                
                brilliance = self.player_multipliers["default"]
                if closest_player_team and closest_player_team in self.player_multipliers:
                    brilliance = self.player_multipliers[closest_player_team].get("_avg", 1.0)
                
                vision_xg_val, _ = self.xg_calc.calculate_xg_vision(pitch_coord, player_multiplier=brilliance)
                
                if std_xg > 0.02:
                    self.last_xg_text = f"xG: {std_xg:.2f} | pG: {vision_xg_val:.2f}"
                    self.last_xg_pos = ball_det.center
                    self.xg_display_frames = self.max_display_frames
                    
                    if self.shot_cooldown == 0 and closest_player_team:
                        self.cumulative_xg[closest_player_team] += std_xg
                        self.cumulative_vision_xg[closest_player_team] += vision_xg_val
                        self.shot_cooldown = 150
            except (ValueError, AttributeError):
                pass
        
        # Draw persistent xG banner
        if self.xg_display_frames > 0 and self.last_xg_text and self.last_xg_pos:
            font = cv2.FONT_HERSHEY_DUPLEX
            (w, h), _ = cv2.getTextSize(self.last_xg_text, font, 0.6, 1)
            bx, by = self.last_xg_pos
            ox, oy = bx - w // 2, by - 40
            cv2.rectangle(out_frame, (ox - 10, oy - h - 10), (ox + w + 10, oy + 10), (20, 20, 20), -1)
            cv2.putText(out_frame, self.last_xg_text, (ox, oy), font, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        
        # Header bar with cumulative stats
        frame_h, frame_w = out_frame.shape[:2]
        header_h = 50
        overlay = out_frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame_w, header_h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.8, out_frame, 0.2, 0, out_frame)
        
        home_text = f"HOME  xG: {self.cumulative_xg['home']:.2f} | pG: {self.cumulative_vision_xg['home']:.2f}"
        away_text = f"AWAY  xG: {self.cumulative_xg['away']:.2f} | pG: {self.cumulative_vision_xg['away']:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(out_frame, home_text, (20, 32), font, 0.7, palette["home"], 2, cv2.LINE_AA)
        (aw, _), _ = cv2.getTextSize(away_text, font, 0.7, 2)
        cv2.putText(out_frame, away_text, (frame_w - aw - 20, 32), font, 0.7, palette["away"], 2, cv2.LINE_AA)
        
        # GNN Tactical HUD (bottom bar)
        if show_tactics and self.gnn_engine:
            self._draw_tactical_hud(out_frame, detections)
        
        return out_frame
    
    def _draw_tactical_hud(self, frame: np.ndarray, detections: List[Detection]):
        """Draw the GNN tactical analysis as a persistent bottom bar."""
        h, w = frame.shape[:2]
        bar_h = 60
        y_start = h - bar_h
        
        # Run GNN inference
        try:
            scores = self.gnn_engine.analyze_frame(detections)
            self._gnn_scores = scores
        except Exception:
            scores = self._gnn_scores
        
        # Dark bottom bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, y_start), (w, h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Three metric pills
        metrics = [
            ("DEF SHAPE", scores.get("defensive_shape", 0), (0, 120, 255)),   # Red
            ("PRESSING",  scores.get("pressing", 0),        (0, 165, 255)),   # Orange
            ("PASS LANES", scores.get("passing_lanes", 0),  (0, 255, 200)),   # Teal
        ]
        
        pill_w = w // 3
        for i, (name, value, color) in enumerate(metrics):
            x_center = pill_w * i + pill_w // 2
            
            # Progress bar background
            bar_x1 = pill_w * i + 20
            bar_x2 = pill_w * (i + 1) - 20
            bar_y = y_start + 35
            
            cv2.rectangle(frame, (bar_x1, bar_y), (bar_x2, bar_y + 12), (40, 40, 40), -1)
            fill_w = int((bar_x2 - bar_x1) * min(value, 100) / 100)
            cv2.rectangle(frame, (bar_x1, bar_y), (bar_x1 + fill_w, bar_y + 12), color, -1)
            
            # Label
            label = f"{name}: {value:.0f}"
            (tw, _), _ = cv2.getTextSize(label, font, 0.5, 1)
            cv2.putText(frame, label, (x_center - tw // 2, y_start + 25),
                        font, 0.5, (220, 220, 220), 1, cv2.LINE_AA)


# =============================================================================
# CLI ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    import argparse
    import os
    import json
    import logging
    from tqdm import tqdm
    from src.config import settings
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    parser = argparse.ArgumentParser(
        description="pG Vision — Posterior Goals Video Processor"
    )
    parser.add_argument("-i", "--input", required=True, help="Input video path")
    parser.add_argument("-o", "--output", required=True, help="Output video path")
    parser.add_argument("-n", "--max-frames", type=int, default=None)
    parser.add_argument("-m", "--model", choices=["rtdetr", "yolo"], default="rtdetr",
                        help="Detection model: rtdetr (Transformer) or yolo (CNN)")
    parser.add_argument("--show-tactics", action="store_true",
                        help="Enable GNN tactical analysis overlay")
    args = parser.parse_args()
    
    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input video not found: {args.input}")
    
    logger.info(f"Initializing pG Vision ({args.model.upper()}) for: {args.input}")
    
    processor = PGVideoProcessor(model_type=args.model)
    
    if args.show_tactics:
        processor.init_gnn()
    
    cap, out, w, h = processor.load_video(args.input, args.output, max_frames=args.max_frames)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        total_frames = min(total_frames, args.max_frames)
    
    logger.info(f"Video: {w}x{h}, {total_frames} frames")
    
    # Init background threads
    reader = ThreadedVideoReader(cap, max_queue=64)
    writer = ThreadedVideoWriter(out, max_queue=64)
    
    frame_idx = 0
    batch_size = 8
    
    with tqdm(total=total_frames, desc="pG Vision Processing", unit="frame") as pbar:
        while True:
            # Gather batch
            frames = []
            for _ in range(batch_size):
                ret, frame = reader.read()
                if not ret or frame is None:
                    break
                frames.append(frame)
                
            if not frames:
                break
                
            actual_batch_size = len(frames)
            
            # Predict batch
            try:
                if args.model == "rtdetr":
                    if hasattr(processor.detector, 'detect_and_track_batch'):
                        batch_detections = processor.detector.detect_and_track_batch(frames)
                    else:
                        batch_detections = [processor.detector.detect_and_track(f) for f in frames]
                else:
                    batch_detections = [processor.detector.detect_and_track_advanced(f) for f in frames]
                    
                for i in range(actual_batch_size):
                    det = batch_detections[i]
                    frame = frames[i]
                    if frame_idx % processor.frame_skip_interval == 0:
                        drawn = processor.draw_overlay(frame, det, show_tactics=args.show_tactics)
                        processor.last_drawn_frame = drawn
                    else:
                        drawn = processor.last_drawn_frame if processor.last_drawn_frame is not None else frame
                    
                    writer.write(drawn)
                    frame_idx += 1
                    pbar.update(1)
                    
            except Exception as e:
                logger.error(f"Batch processing error around frame {frame_idx}: {e}")
                raise
                
            if args.max_frames and frame_idx >= args.max_frames:
                break
    
    reader.release()
    writer.release()
    cap.release()
    out.release()
    logger.info(f"✅ Processed {frame_idx} frames → {args.output}")
