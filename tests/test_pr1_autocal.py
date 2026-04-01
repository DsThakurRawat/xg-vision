import numpy as np
import pytest
from src.cv_integration import HomographyTransformer
from src.keypoint_tracker import REFERENCE_KEYPOINTS_METERS

def test_homography_calc_accuracy():
    """Test that homography correctly maps known points."""
    transformer = HomographyTransformer()
    
    # Mock detected points (pixels) for a 1280x720 frame
    # Mapping corners to pitch corners
    mock_detected = {
        0: (100, 100),   # Top-Left
        1: (100, 620),   # Bottom-Left
        2: (1180, 100),  # Top-Right
        3: (1180, 620)   # Bottom-Right
    }
    
    success = transformer.update_from_keypoints(mock_detected)
    assert success is True
    assert transformer.H is not None
    
    # Verify mapping of a point
    # Center spot (id 6) should be midway
    from src.cv_integration import PitchCoordinate
    pixel_center = (640, 360)
    # If the corners are (100,100) to (1180,620), the center in pixels is indeed (640, 360)
    # The pitch center is (52.5, 34)
    
    pitch_coord = transformer.pixel_to_pitch(pixel_center)
    assert pytest.approx(pitch_coord.x, abs=0.1) == 52.5
    assert pytest.approx(pitch_coord.y, abs=0.1) == 34.0

def test_ema_smoothing():
    """Test that EMA smoothing prevents sudden jumps."""
    transformer = HomographyTransformer()
    transformer.ema_alpha = 0.5 # 50% blend
    
    # Initial calibration
    points1 = {0: (100, 100), 1: (100, 620), 2: (1180, 100), 3: (1180, 620)}
    transformer.update_from_keypoints(points1)
    h1 = transformer.H.copy()
    
    # Sudden jump in one point
    points2 = {0: (200, 100), 1: (100, 620), 2: (1180, 100), 3: (1180, 620)}
    transformer.update_from_keypoints(points2)
    h2 = transformer.H.copy()
    
    # Resulting H should be different from h1 but not as extreme as a reset would be
    assert not np.array_equal(h1, h2)
    # With EMA, the change is gradual
    
    # Resetting without EMA just for comparison (manually)
    transformer._prev_H = None
    transformer.update_from_keypoints(points2)
    h_no_ema = transformer.H.copy()
    
    # The EMA version (h2) should be between h1 and h_no_ema
    assert np.mean(np.abs(h2 - h1)) < np.mean(np.abs(h_no_ema - h1))

def test_insufficient_points():
    """Test that calibration doesn't run with < 4 points."""
    transformer = HomographyTransformer()
    mock_detected = {
        0: (100, 100),
        1: (100, 620),
        2: (1180, 100)
    }
    success = transformer.update_from_keypoints(mock_detected)
    assert success is False
    assert transformer.H is None

if __name__ == "__main__":
    # If run directly, execute tests
    try:
        test_homography_calc_accuracy()
        test_ema_smoothing()
        test_insufficient_points()
        print("✅ All unit tests for PR #1 passed!")
    except Exception as e:
        print(f"❌ Tests failed: {e}")
        exit(1)
