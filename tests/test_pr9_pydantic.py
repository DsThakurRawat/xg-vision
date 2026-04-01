import pytest
from pydantic import ValidationError
from src.cv_integration import Detection, PitchCoordinate, FootballDetector, BaseDetector
from pG_vision.transformer_tracker import TransformerTracker

def test_pitch_coordinate_validation():
    """Test that PitchCoordinate validates out-of-bounds values."""
    # Valid coordinate
    coord = PitchCoordinate(x=52.5, y=34.0)
    assert coord.x == 52.5
    
    # Invalid coordinate (too far out)
    with pytest.raises(ValidationError):
        PitchCoordinate(x=200, y=34.0)
        
    with pytest.raises(ValidationError):
        PitchCoordinate(x=52.5, y=-20)

def test_detection_validation():
    """Test that Detection validates confidence scores."""
    # Valid detection
    det = Detection(
        class_id=0,
        class_name="player",
        confidence=0.8,
        bbox=(100, 100, 200, 200),
        center=(150, 150)
    )
    assert det.class_name == "player"
    
    # Invalid confidence
    with pytest.raises(ValidationError):
        Detection(
            class_id=0,
            class_name="player",
            confidence=1.5,
            bbox=(100, 100, 200, 200),
            center=(150, 150)
        )

def test_detector_inheritance():
    """Test that detectors correctly implement the BaseDetector interface."""
    assert issubclass(FootballDetector, BaseDetector)
    assert issubclass(TransformerTracker, BaseDetector)
    
    # Verify method presence
    assert hasattr(FootballDetector, "detect")
    assert hasattr(FootballDetector, "detect_and_track")
    assert hasattr(TransformerTracker, "detect")
    assert hasattr(TransformerTracker, "detect_and_track")

if __name__ == "__main__":
    # If run directly, execute tests
    try:
        test_pitch_coordinate_validation()
        test_detection_validation()
        test_detector_inheritance()
        print("✅ All best practice unit tests passed!")
    except Exception as e:
        print(f"❌ Tests failed: {e}")
        exit(1)
