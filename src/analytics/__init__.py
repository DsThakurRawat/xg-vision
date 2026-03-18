"""
xG Vision - Analytics Module
============================

Core analytics engine for the xG Vision project.

Components:
- features: Feature engineering for shot data
- player_profiler: Player-specific skill calibration
- xg_models: Standard xG and xG Vision models
"""

from .features import (
    XGFeatureExtractor,
    ShotLocation,
    DefensiveContext,
    ShotContext,
    GameState,
    SequenceContext,
    BodyPart,
    ShotTechnique,
    PlayPattern,
    AssistType,
)

from .player_profiler import (
    PlayerSkillProfile,
    PlayerSkillDatabase,
    ShotTypeStats,
    SHOT_TYPES,
    create_example_profiles,
)

from .xg_models import (
    StandardXGModel,
    XGVisionModel,
    XGComparison,
    XGComparisonEngine,
    run_example_scenarios,
)

__all__ = [
    # Feature engineering
    "XGFeatureExtractor",
    "ShotLocation",
    "DefensiveContext",
    "ShotContext",
    "GameState",
    "SequenceContext",
    "BodyPart",
    "ShotTechnique",
    "PlayPattern",
    "AssistType",
    
    # Player profiling
    "PlayerSkillProfile",
    "PlayerSkillDatabase",
    "ShotTypeStats",
    "SHOT_TYPES",
    "create_example_profiles",
    
    # Models
    "StandardXGModel",
    "XGVisionModel",
    "XGComparison",
    "XGComparisonEngine",
    "run_example_scenarios",
]

__version__ = "1.0.0"
__author__ = "Rishabh Vats"
