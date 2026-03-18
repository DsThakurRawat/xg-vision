import cv2
import sys
import os
import numpy as np

# Add parent directory to path to import src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cv_advanced import AdvancedXGVideoProcessor, PlayerTracker, TrackedPlayer

def test_advanced_pipeline():
    print("Testing Advanced CV Pipeline...")
    
    processor = AdvancedXGVideoProcessor()
    
    input_video = "tests/synthetic_match.mp4"
    output_video = "outputs/advanced_cv_test_output.mp4"
    
    # Ensure outputs directory exists
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    
    if not os.path.exists(input_video):
        print(f"Error: Could not find {input_video}. Run generate_synthetic_video.py first.")
        return
        
    cap, out, width, height = processor.load_video(input_video, output_video)
    
    # Since we use synthetic video, YOLO might not recognize our synthetic rectangles as "players" perfectly
    # if using real model weights. We will mock the YOLO detector inside the PlayerTracker for this specific test
    # by overriding the detect_and_track method to return mocked bounding boxes based on contour detection 
    # of the non-green areas.
    
    class MockYOLOTracker(PlayerTracker):
        def __init__(self):
            super().__init__()
            self.mock_track_id = 1
            self._mock_tracks = {} # centroid -> track_id
            
        def _get_mock_detections(self, frame):
            # Find non-green objects
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_green = np.array([35, 40, 40])
            upper_green = np.array([85, 255, 255])
            grass_mask = cv2.inRange(hsv, lower_green, upper_green)
            
            # Mask out white lines (saturation < 30, value > 200)
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([180, 30, 255])
            white_mask = cv2.inRange(hsv, lower_white, upper_white)
            
            # Combine masks
            ignore_mask = cv2.bitwise_or(grass_mask, white_mask)
            entities_mask = cv2.bitwise_not(ignore_mask)
            
            # Find contours
            contours, _ = cv2.findContours(entities_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            from src.cv_integration import Detection
            
            detections = []
            new_mock_tracks = {}
            
            for cnt in contours:
                if cv2.contourArea(cnt) < 100:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                center = (x + w//2, y + h//2)
                
                # Simple distance-based tracking logic for the mock
                best_id = None
                best_dist = float('inf')
                for old_center, old_id in self._mock_tracks.items():
                    dist = np.linalg.norm(np.array(center) - np.array(old_center))
                    if dist < 50 and dist < best_dist:
                        best_dist = dist
                        best_id = old_id
                        
                if best_id is None:
                    best_id = self.mock_track_id
                    self.mock_track_id += 1
                    
                new_mock_tracks[center] = best_id
                
                # Identify ball vs player based on size
                class_name = "player" if w > 15 else "ball"
                
                detections.append(Detection(
                    class_id=1 if class_name=="player" else 0,
                    class_name=class_name,
                    confidence=0.99,
                    bbox=(x, y, x+w, y+h),
                    center=center,
                    track_id=best_id if class_name=="player" else None
                ))
                
            self._mock_tracks = new_mock_tracks
            return detections
            
        def detect_and_track(self, frame, conf_threshold=0.5):
            return self._get_mock_detections(frame)
            
    # Swap out the real detector for our synthetic-friendly mock detector
    processor.detector = MockYOLOTracker()
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing {total_frames} frames...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        output = frame.copy()
        
        # 1. Advanced Detections (Color sorting + tracking)
        detections = processor.detector.detect_and_track_advanced(frame)
        
        # 2. Dynamic Homography Update
        processor.homography.update_calibration_from_frame(frame)
        
        # Visualize dynamic homography lines for debugging
        output = processor.homography.draw_pitch_lines_demo(output)
        
        # Visualization
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            
            # Draw bbox
            if det.class_name == "player":
                if det.team == "home":
                    color = (0, 0, 255) # Red
                elif det.team == "away":
                    color = (255, 0, 0) # Blue
                else:
                    color = (128, 128, 128) # Gray (Unknown)
                    
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                
                # Label
                label = f"T:{det.track_id} {det.team}"
                cv2.putText(output, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
            elif det.class_name == "ball":
                cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(output, "Ball", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Draw processing UI box
        cv2.rectangle(output, (10, 10), (350, 100), (0, 0, 0), -1)
        cv2.putText(output, "ADVANCED CV PIPELINE", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(output, f"K-Means Team Calc: {processor.detector.color_extractor.is_calibrated}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(output, f"Active Tracks: {len(processor.detector.active_tracks)}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out.write(output)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processed {frame_count}/{total_frames} frames")
            
    cap.release()
    out.release()
    print(f"✅ Advanced CV Test complete! Video saved to {output_video}")

if __name__ == '__main__':
    test_advanced_pipeline()
