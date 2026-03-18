"""
pG Vision — Test Suite
========================
Tests for the RT-DETR Transformer tracker and GNN tactical engine.
"""

import numpy as np
import sys
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def test_transformer_tracker_init():
    """Test that RT-DETR model loads correctly."""
    from pG_vision.transformer_tracker import TransformerTracker
    
    tracker = TransformerTracker(
        model_path="rtdetr-l.pt",
        seed_home_bgr=(255, 255, 0),
        seed_away_bgr=(0, 0, 255)
    )
    
    assert tracker.color_extractor.is_calibrated, "Color extractor should be calibrated with seeds"
    assert tracker.device in ['cuda', 'cpu'], f"Unknown device: {tracker.device}"
    logger.info(f"✅ TransformerTracker initialized (device={tracker.device})")


def test_transformer_detection():
    """Test RT-DETR detection on a synthetic frame."""
    from pG_vision.transformer_tracker import TransformerTracker
    
    tracker = TransformerTracker(
        model_path="rtdetr-l.pt",
        seed_home_bgr=(255, 255, 0),
        seed_away_bgr=(0, 0, 255)
    )
    
    # Create a synthetic green frame (pitch)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = (34, 139, 34)  # Green pitch
    
    detections = tracker.detect_and_track(frame, conf_threshold=0.3)
    
    # On a blank green frame, we expect few or no detections
    logger.info(f"✅ RT-DETR detection returned {len(detections)} detections on synthetic frame")


def test_gnn_graph_builder():
    """Test spatial graph construction."""
    from pG_vision.gnn_tactical import SpatialGraphBuilder
    from src.cv_integration import Detection
    
    builder = SpatialGraphBuilder(edge_radius=200.0)
    
    # Create mock detections
    detections = []
    for i in range(6):
        d = Detection(
            class_id=0, class_name="player", confidence=0.9,
            bbox=(100*i, 200, 100*i+50, 350),
            center=(100*i + 25, 275), track_id=i
        )
        d.team = "home" if i < 3 else "away"
        detections.append(d)
    
    graph = builder.build_graph(detections, ball_pos=(300, 300))
    
    assert graph['node_features'].shape[0] == 6, f"Expected 6 nodes, got {graph['node_features'].shape[0]}"
    assert graph['node_features'].shape[1] == 6, f"Expected 6 features, got {graph['node_features'].shape[1]}"
    assert len(graph['team_labels']) == 6
    
    logger.info(f"✅ Graph built: {graph['node_features'].shape[0]} nodes, {graph['edge_index'].shape[1]} edges")


def test_gnn_tactical():
    """Test GNN tactical analysis."""
    from pG_vision.gnn_tactical import TacticalGNN
    from src.cv_integration import Detection
    
    engine = TacticalGNN()
    
    # Create mock detections for a match scenario
    detections = []
    # Home team (attacking, clustered near goal)
    for i, (x, y) in enumerate([(600, 300), (650, 350), (700, 280), (500, 320), (550, 360)]):
        d = Detection(class_id=0, class_name="player", confidence=0.9,
                      bbox=(x-25, y-60, x+25, y+60), center=(x, y), track_id=i)
        d.team = "home"
        detections.append(d)
    
    # Away team (defending, spread across)
    for i, (x, y) in enumerate([(800, 250), (850, 350), (750, 400), (900, 300)], start=5):
        d = Detection(class_id=0, class_name="player", confidence=0.9,
                      bbox=(x-25, y-60, x+25, y+60), center=(x, y), track_id=i)
        d.team = "away"
        detections.append(d)
    
    # Ball
    ball = Detection(class_id=32, class_name="ball", confidence=0.8,
                     bbox=(590, 290, 610, 310), center=(600, 300), track_id=None)
    detections.append(ball)
    
    scores = engine.analyze_frame(detections)
    
    assert 0 <= scores['defensive_shape'] <= 100
    assert 0 <= scores['pressing'] <= 100
    assert 0 <= scores['passing_lanes'] <= 100
    
    logger.info(f"✅ GNN Tactical: shape={scores['defensive_shape']:.0f}, "
                f"pressing={scores['pressing']:.0f}, lanes={scores['passing_lanes']:.0f}")


def test_processor_init():
    """Test PGVideoProcessor initialization."""
    from pG_vision.processor import PGVideoProcessor
    
    processor = PGVideoProcessor(model_type="rtdetr")
    
    assert processor.model_type == "rtdetr"
    assert processor.frame_skip_interval == 2
    assert processor.use_gpu in [True, False]
    
    logger.info(f"✅ PGVideoProcessor initialized (GPU={processor.use_gpu})")


def test_full_pipeline():
    """End-to-end test: process a short video clip."""
    from pG_vision.processor import PGVideoProcessor
    import cv2
    
    input_path = "data/Barca_Joan.mp4"
    output_path = "outputs/pg_test_e2e.mp4"
    
    if not os.path.exists(input_path):
        logger.warning(f"⚠️ Test video not found: {input_path}. Skipping E2E test.")
        return
    
    processor = PGVideoProcessor(model_type="rtdetr")
    processor.init_gnn()
    
    cap, out, w, h = processor.load_video(input_path, output_path, max_frames=10)
    
    frame_count = 0
    while cap.isOpened() and frame_count < 10:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % processor.frame_skip_interval == 0:
            detections = processor.detector.detect_and_track(frame)
            drawn = processor.draw_overlay(frame, detections, show_tactics=True)
            processor.last_drawn_frame = drawn
        else:
            drawn = processor.last_drawn_frame if processor.last_drawn_frame is not None else frame
        
        out.write(drawn)
        frame_count += 1
    
    cap.release()
    out.release()
    
    assert frame_count == 10, f"Expected 10 frames, processed {frame_count}"
    assert os.path.exists(output_path), f"Output file not created: {output_path}"
    
    logger.info(f"✅ E2E pipeline: {frame_count} frames → {output_path}")


if __name__ == "__main__":
    tests = [
        ("RT-DETR Init", test_transformer_tracker_init),
        ("RT-DETR Detection", test_transformer_detection),
        ("GNN Graph Builder", test_gnn_graph_builder),
        ("GNN Tactical", test_gnn_tactical),
        ("Processor Init", test_processor_init),
        ("Full Pipeline E2E", test_full_pipeline),
    ]
    
    passed = 0
    failed = 0
    
    print("\n" + "=" * 60)
    print("  pG Vision — Test Suite")
    print("=" * 60 + "\n")
    
    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            logger.error(f"❌ {name}: {e}")
            failed += 1
    
    print(f"\n{'=' * 60}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'=' * 60}\n")
