"""
xG Vision - Configuration Management
====================================

Production-grade configuration using Pydantic Settings.
Supports environment variables and .env files.
"""

from typing import Tuple, Dict
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    """
    Global application settings and hyperparameters.
    """
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Project Paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    MODEL_DIR: Path = PROJECT_ROOT / "models"
    
    # Computer Vision Settings
    YOLO_MODEL: str = "yolov8n.pt"
    RTDETR_MODEL: str = "rtdetr-l.pt"
    REID_MODEL: str = "mobilenet_v3_small"
    
    CONFIDENCE_THRESHOLD: float = Field(default=0.3, ge=0.0, le=1.0)
    IOU_THRESHOLD: float = Field(default=0.45, ge=0.0, le=1.0)
    FRAME_SKIP_INTERVAL: int = Field(default=2, ge=1)
    
    # Re-ID Hyperparameters
    REID_BUFFER_SIZE: int = 5
    REID_SIMILARITY_THRESHOLD: float = 0.88
    GALLERY_MAX_AGE: int = 100  # Frames to keep a lost track in gallery
    
    # Pitch Dimensions (meters)
    PITCH_LENGTH: float = 105.0
    PITCH_WIDTH: float = 68.0
    
    # Visualization Colors (BGR)
    COLORS: Dict[str, Tuple[int, int, int]] = {
        "home": (255, 255, 0),      # Cyan/Light Blue
        "away": (0, 0, 255),        # Red
        "ball": (0, 165, 255),      # Orange
        "referee": (50, 255, 255),  # Yellow
        "gk": (50, 255, 255),       # Yellow
        "unknown": (150, 150, 150)  # Gray
    }


# Singleton instance for global access
settings = Settings()
