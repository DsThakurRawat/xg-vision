"""
xG Vision - Feature Engineering Module
======================================

This module handles all feature engineering for the xG Vision model.
Features are organized into categories:
1. Spatial Features (distance, angle, location)
2. Defensive Context (pressure, blockers, GK position)
3. Shot Context (body part, technique, assist type)
4. Game State (score, minute, home/away)
5. Sequence Features (counter-attack, buildup speed)

Author: Rishabh Vats
LinkedIn: linkedin.com/in/rishabhvats9
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
from enum import Enum


# =============================================================================
# CONSTANTS
# =============================================================================

# Standard pitch dimensions (in meters)
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32
GOAL_CENTER = (PITCH_LENGTH, PITCH_WIDTH / 2)
GOAL_LEFT_POST = (PITCH_LENGTH, (PITCH_WIDTH / 2) - (GOAL_WIDTH / 2))
GOAL_RIGHT_POST = (PITCH_LENGTH, (PITCH_WIDTH / 2) + (GOAL_WIDTH / 2))
PENALTY_SPOT = (PITCH_LENGTH - 11.0, PITCH_WIDTH / 2)


# =============================================================================
# ENUMS FOR CATEGORICAL FEATURES
# =============================================================================

class BodyPart(Enum):
    RIGHT_FOOT = "right_foot"
    LEFT_FOOT = "left_foot"
    HEAD = "head"
    OTHER = "other"  # chest, shoulder, etc.


class ShotTechnique(Enum):
    NORMAL = "normal"
    VOLLEY = "volley"
    HALF_VOLLEY = "half_volley"
    LOB = "lob"
    CHIP = "chip"
    BACKHEEL = "backheel"
    DIVING_HEADER = "diving_header"
    OVERHEAD_KICK = "overhead_kick"


class PlayPattern(Enum):
    REGULAR_PLAY = "regular_play"
    COUNTER_ATTACK = "counter_attack"
    SET_PIECE = "set_piece"
    FREE_KICK = "free_kick"
    CORNER = "corner"
    PENALTY = "penalty"
    THROW_IN = "throw_in"
    GOAL_KICK = "goal_kick"


class AssistType(Enum):
    PASS = "pass"
    THROUGH_BALL = "through_ball"
    CROSS = "cross"
    CUTBACK = "cutback"
    LONG_BALL = "long_ball"
    HEADED_PASS = "headed_pass"
    NO_ASSIST = "no_assist"  # solo run, rebound, etc.


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ShotLocation:
    """Represents the location of a shot on the pitch."""
    x: float  # meters from own goal line
    y: float  # meters from left touchline
    
    def to_attacking_coords(self) -> Tuple[float, float]:
        """Convert to coordinates where (105, 34) is center of opponent's goal."""
        return (self.x, self.y)
    
    def distance_to_goal(self) -> float:
        """Calculate Euclidean distance to center of goal."""
        return np.sqrt((PITCH_LENGTH - self.x)**2 + (PITCH_WIDTH/2 - self.y)**2)
    
    def angle_to_goal(self) -> float:
        """Calculate angle to goal (in degrees) - the visible goal width."""
        # Vector to left post
        dx_left = GOAL_LEFT_POST[0] - self.x
        dy_left = GOAL_LEFT_POST[1] - self.y
        
        # Vector to right post
        dx_right = GOAL_RIGHT_POST[0] - self.x
        dy_right = GOAL_RIGHT_POST[1] - self.y
        
        # Angle between vectors (visible goal angle)
        dot_product = dx_left * dx_right + dy_left * dy_right
        mag_left = np.sqrt(dx_left**2 + dy_left**2)
        mag_right = np.sqrt(dx_right**2 + dy_right**2)
        
        cos_angle = dot_product / (mag_left * mag_right + 1e-6)
        angle_rad = np.arccos(np.clip(cos_angle, -1, 1))
        
        return np.degrees(angle_rad)


@dataclass
class DefensiveContext:
    """Represents the defensive situation at the moment of the shot."""
    gk_x: float  # GK x position
    gk_y: float  # GK y position
    defenders_in_triangle: int  # defenders between shooter and goal
    nearest_defender_distance: float  # meters
    pressure_score: float  # 0-1, based on defender density
    is_one_on_one: bool  # True if only GK to beat
    
    def gk_distance_to_goal_line(self) -> float:
        """How far the GK is from the goal line (0 = on line)."""
        return PITCH_LENGTH - self.gk_x
    
    def gk_off_line_score(self) -> float:
        """Score indicating how far GK is off their line (0-1)."""
        max_off_line = 15.0  # meters
        return min(self.gk_distance_to_goal_line() / max_off_line, 1.0)


@dataclass
class ShotContext:
    """Context around the shot itself."""
    body_part: BodyPart
    technique: ShotTechnique
    play_pattern: PlayPattern
    assist_type: AssistType
    is_first_time: bool  # one-touch finish
    is_big_chance: bool  # as classified by data provider
    touches_before_shot: int


@dataclass 
class GameState:
    """Match situation at the time of the shot."""
    minute: int
    second: int
    goal_difference: int  # from shooter's team perspective (+ve = winning)
    is_home: bool
    is_extra_time: bool
    
    def normalized_minute(self) -> float:
        """Minute normalized to 0-1 range (90 min = 1.0)."""
        total_seconds = self.minute * 60 + self.second
        return min(total_seconds / (90 * 60), 1.5)  # cap at 135 min for ET
    
    def game_phase(self) -> str:
        """Categorize game phase."""
        if self.minute <= 15:
            return "early"
        elif self.minute <= 30:
            return "mid_first"
        elif self.minute <= 45:
            return "late_first"
        elif self.minute <= 60:
            return "early_second"
        elif self.minute <= 75:
            return "mid_second"
        else:
            return "late_game"


@dataclass
class SequenceContext:
    """Information about the build-up to the shot."""
    sequence_length: int  # number of passes in sequence
    sequence_duration: float  # seconds
    is_counter_attack: bool
    is_fast_break: bool  # very fast counter
    distance_covered_in_sequence: float  # meters
    
    def buildup_speed(self) -> float:
        """Speed of buildup in meters per second."""
        if self.sequence_duration > 0:
            return self.distance_covered_in_sequence / self.sequence_duration
        return 0.0


# =============================================================================
# MAIN FEATURE EXTRACTOR
# =============================================================================

class XGFeatureExtractor:
    """
    Extracts and engineers features for xG modeling.
    
    This class handles the transformation of raw shot data into
    model-ready features for both standard xG and xG Vision.
    """
    
    def __init__(self):
        self.feature_names = []
    
    def extract_spatial_features(self, location: ShotLocation) -> Dict[str, float]:
        """Extract spatial/geometric features from shot location."""
        
        distance = location.distance_to_goal()
        angle = location.angle_to_goal()
        
        # Central position (how centered is the shot)
        y_from_center = abs(location.y - PITCH_WIDTH / 2)
        centrality = 1 - (y_from_center / (PITCH_WIDTH / 2))
        
        # Zone classification
        is_six_yard_box = (location.x >= PITCH_LENGTH - 5.5) and (
            abs(location.y - PITCH_WIDTH/2) <= 9.16
        )
        is_penalty_area = (location.x >= PITCH_LENGTH - 16.5) and (
            abs(location.y - PITCH_WIDTH/2) <= 20.16
        )
        
        return {
            "distance_to_goal": distance,
            "distance_squared": distance ** 2,  # non-linear effect
            "angle_to_goal": angle,
            "angle_squared": angle ** 2,
            "log_distance": np.log(distance + 1),
            "centrality": centrality,
            "x_position": location.x,
            "y_position": location.y,
            "is_six_yard_box": float(is_six_yard_box),
            "is_penalty_area": float(is_penalty_area),
            "is_outside_box": float(not is_penalty_area),
            # Interaction terms
            "distance_x_angle": distance * angle,
            "distance_x_centrality": distance * centrality,
        }
    
    def extract_defensive_features(
        self, 
        defense: DefensiveContext,
        location: ShotLocation
    ) -> Dict[str, float]:
        """Extract defensive context features."""
        
        # GK positioning
        gk_off_line = defense.gk_distance_to_goal_line()
        
        # Angle to GK (is GK covering the shot?)
        gk_angle = np.degrees(np.arctan2(
            defense.gk_y - location.y,
            defense.gk_x - location.x
        ))
        
        # Goal angle to GK angle difference (is GK well positioned?)
        goal_angle = np.degrees(np.arctan2(
            PITCH_WIDTH/2 - location.y,
            PITCH_LENGTH - location.x
        ))
        gk_positioning_error = abs(gk_angle - goal_angle)
        
        # Shooting triangle blockage
        triangle_blockage = min(defense.defenders_in_triangle / 3.0, 1.0)
        
        return {
            "defenders_in_triangle": defense.defenders_in_triangle,
            "triangle_blockage": triangle_blockage,
            "nearest_defender_distance": defense.nearest_defender_distance,
            "pressure_score": defense.pressure_score,
            "is_one_on_one": float(defense.is_one_on_one),
            "gk_off_line_distance": gk_off_line,
            "gk_off_line_score": defense.gk_off_line_score(),
            "gk_positioning_error": gk_positioning_error,
            # Interaction: open goal situation
            "open_goal_factor": gk_off_line * (1 - triangle_blockage),
            # Pressure interaction with distance
            "pressure_x_distance": defense.pressure_score * location.distance_to_goal(),
        }
    
    def extract_shot_context_features(self, context: ShotContext) -> Dict[str, float]:
        """Extract shot context features."""
        
        features = {
            # Body part (one-hot)
            "is_right_foot": float(context.body_part == BodyPart.RIGHT_FOOT),
            "is_left_foot": float(context.body_part == BodyPart.LEFT_FOOT),
            "is_header": float(context.body_part == BodyPart.HEAD),
            
            # Technique difficulty
            "is_volley": float(context.technique in [
                ShotTechnique.VOLLEY, 
                ShotTechnique.HALF_VOLLEY
            ]),
            "is_difficult_technique": float(context.technique in [
                ShotTechnique.OVERHEAD_KICK,
                ShotTechnique.BACKHEEL,
                ShotTechnique.DIVING_HEADER
            ]),
            
            # Play pattern
            "is_counter_attack": float(context.play_pattern == PlayPattern.COUNTER_ATTACK),
            "is_set_piece": float(context.play_pattern in [
                PlayPattern.SET_PIECE,
                PlayPattern.FREE_KICK,
                PlayPattern.CORNER
            ]),
            "is_penalty": float(context.play_pattern == PlayPattern.PENALTY),
            
            # Assist type
            "is_through_ball_assist": float(context.assist_type == AssistType.THROUGH_BALL),
            "is_cross_assist": float(context.assist_type == AssistType.CROSS),
            "is_cutback_assist": float(context.assist_type == AssistType.CUTBACK),
            
            # Other context
            "is_first_time": float(context.is_first_time),
            "is_big_chance": float(context.is_big_chance),
            "touches_before_shot": min(context.touches_before_shot, 5),
        }
        
        return features
    
    def extract_game_state_features(self, state: GameState) -> Dict[str, float]:
        """Extract game state features."""
        
        return {
            "minute": state.minute,
            "normalized_minute": state.normalized_minute(),
            "is_late_game": float(state.minute >= 75),
            "is_early_game": float(state.minute <= 15),
            "goal_difference": np.clip(state.goal_difference, -3, 3),
            "is_winning": float(state.goal_difference > 0),
            "is_losing": float(state.goal_difference < 0),
            "is_drawing": float(state.goal_difference == 0),
            "is_home": float(state.is_home),
            # Pressure situations
            "chasing_game": float(state.goal_difference < 0 and state.minute >= 60),
            "protecting_lead": float(state.goal_difference > 0 and state.minute >= 75),
        }
    
    def extract_sequence_features(self, sequence: SequenceContext) -> Dict[str, float]:
        """Extract build-up sequence features."""
        
        buildup_speed = sequence.buildup_speed()
        
        return {
            "sequence_length": min(sequence.sequence_length, 15),
            "sequence_duration": min(sequence.sequence_duration, 30),
            "is_counter_attack": float(sequence.is_counter_attack),
            "is_fast_break": float(sequence.is_fast_break),
            "buildup_speed": buildup_speed,
            "is_quick_attack": float(buildup_speed > 10),  # >10 m/s
            "is_patient_buildup": float(
                sequence.sequence_length > 8 and 
                sequence.sequence_duration > 15
            ),
        }
    
    def extract_all_features(
        self,
        location: ShotLocation,
        defense: DefensiveContext,
        shot_context: ShotContext,
        game_state: GameState,
        sequence: SequenceContext
    ) -> Dict[str, float]:
        """
        Extract all features for a single shot.
        
        Returns a dictionary of feature_name -> feature_value
        """
        
        features = {}
        
        # Combine all feature groups
        features.update(self.extract_spatial_features(location))
        features.update(self.extract_defensive_features(defense, location))
        features.update(self.extract_shot_context_features(shot_context))
        features.update(self.extract_game_state_features(game_state))
        features.update(self.extract_sequence_features(sequence))
        
        # Store feature names for reference
        self.feature_names = list(features.keys())
        
        return features
    
    def features_to_dataframe(
        self, 
        shots: List[Dict[str, float]]
    ) -> pd.DataFrame:
        """Convert list of shot feature dicts to DataFrame."""
        return pd.DataFrame(shots)
    
    @staticmethod
    def categorize_shot_type(
        location: ShotLocation,
        defense: DefensiveContext,
        shot_context: ShotContext
    ) -> str:
        """
        Categorize shot into types for player skill profiling.
        
        This is crucial for the player-calibrated xG model.
        """
        
        distance = location.distance_to_goal()
        
        # Priority order for classification
        if shot_context.play_pattern == PlayPattern.PENALTY:
            return "penalty"
        
        if shot_context.play_pattern == PlayPattern.FREE_KICK:
            return "free_kick"
        
        if shot_context.body_part == BodyPart.HEAD:
            return "header"
        
        if defense.is_one_on_one:
            return "one_on_one"
        
        if distance > 20:
            return "long_range"
        
        if location.angle_to_goal() < 20:
            return "tight_angle"
        
        if shot_context.is_big_chance:
            return "big_chance"
        
        return "regular"


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def create_shot_from_statsbomb(event: Dict) -> Tuple[
    ShotLocation, DefensiveContext, ShotContext, GameState, SequenceContext
]:
    """
    Create shot feature objects from StatsBomb event data.
    
    This function translates StatsBomb's data format to our internal
    representation.
    """
    
    # Location (StatsBomb uses 120x80 yard pitch)
    sb_x, sb_y = event.get('location', [60, 40])
    # Convert to meters (105x68)
    x = sb_x * (105 / 120)
    y = sb_y * (68 / 80)
    location = ShotLocation(x=x, y=y)
    
    # Defensive context from freeze frame
    freeze_frame = event.get('shot', {}).get('freeze_frame', [])
    gk_data = next(
        (p for p in freeze_frame if p.get('position', {}).get('name') == 'Goalkeeper'),
        {'location': [105, 34]}
    )
    gk_loc = gk_data.get('location', [105, 34])
    gk_x = gk_loc[0] * (105 / 120)
    gk_y = gk_loc[1] * (68 / 80)
    
    # Count defenders in triangle
    defenders = [p for p in freeze_frame if not p.get('teammate', True)]
    defenders_in_triangle = sum(
        1 for d in defenders 
        if d.get('location', [0, 0])[0] > x
    )
    
    # Nearest defender
    defender_distances = [
        np.sqrt((d['location'][0] * 105/120 - x)**2 + 
                (d['location'][1] * 68/80 - y)**2)
        for d in defenders if 'location' in d
    ]
    nearest_defender = min(defender_distances) if defender_distances else 10.0
    
    defense = DefensiveContext(
        gk_x=gk_x,
        gk_y=gk_y,
        defenders_in_triangle=defenders_in_triangle,
        nearest_defender_distance=nearest_defender,
        pressure_score=min(len([d for d in defenders if 
            np.sqrt((d.get('location', [0,0])[0]*105/120 - x)**2 + 
                    (d.get('location', [0,0])[1]*68/80 - y)**2) < 5
        ]) / 3, 1.0),
        is_one_on_one=defenders_in_triangle <= 1 and nearest_defender > 3
    )
    
    # Shot context
    shot_data = event.get('shot', {})
    body_part_map = {
        'Right Foot': BodyPart.RIGHT_FOOT,
        'Left Foot': BodyPart.LEFT_FOOT,
        'Head': BodyPart.HEAD,
    }
    
    shot_context = ShotContext(
        body_part=body_part_map.get(
            shot_data.get('body_part', {}).get('name', 'Right Foot'),
            BodyPart.OTHER
        ),
        technique=ShotTechnique.NORMAL,  # Simplified
        play_pattern=PlayPattern.REGULAR_PLAY,  # Would need more data
        assist_type=AssistType.PASS,  # Simplified
        is_first_time=shot_data.get('first_time', False),
        is_big_chance=shot_data.get('type', {}).get('name') == 'Open Play',
        touches_before_shot=1
    )
    
    # Game state
    game_state = GameState(
        minute=event.get('minute', 45),
        second=event.get('second', 0),
        goal_difference=0,  # Would need match context
        is_home=True,  # Would need match context
        is_extra_time=event.get('minute', 0) > 90
    )
    
    # Sequence (simplified)
    sequence = SequenceContext(
        sequence_length=5,
        sequence_duration=10.0,
        is_counter_attack=False,
        is_fast_break=False,
        distance_covered_in_sequence=30.0
    )
    
    return location, defense, shot_context, game_state, sequence


# =============================================================================
# FEATURE IMPORTANCE REFERENCE
# =============================================================================

FEATURE_IMPORTANCE_REFERENCE = """
Expected Feature Importance (Based on Literature):

STANDARD xG MODELS:
1. distance_to_goal       ~25-35%
2. angle_to_goal          ~15-25%
3. is_header              ~10-15%
4. is_penalty             ~5-10%
5. is_big_chance          ~5-10%
6. Other                  ~20-30%

xG VISION (WITH CONTEXT):
1. distance_to_goal       ~15-20%
2. angle_to_goal          ~10-15%
3. gk_off_line_score      ~12-18%  ← NEW
4. defenders_in_triangle  ~10-15%  ← ENHANCED
5. pressure_score         ~8-12%   ← ENHANCED
6. is_counter_attack      ~5-10%   ← NEW
7. is_one_on_one          ~5-8%    ← NEW
8. game_state_features    ~5-8%    ← NEW
9. Other                  ~15-25%

Key insight: Context features should redistribute importance
away from pure spatial features, giving a more nuanced picture.
"""

if __name__ == "__main__":
    # Example usage
    extractor = XGFeatureExtractor()
    
    # Create sample shot
    location = ShotLocation(x=95, y=34)
    defense = DefensiveContext(
        gk_x=103, gk_y=34,
        defenders_in_triangle=1,
        nearest_defender_distance=3.5,
        pressure_score=0.3,
        is_one_on_one=True
    )
    shot_context = ShotContext(
        body_part=BodyPart.RIGHT_FOOT,
        technique=ShotTechnique.NORMAL,
        play_pattern=PlayPattern.COUNTER_ATTACK,
        assist_type=AssistType.THROUGH_BALL,
        is_first_time=False,
        is_big_chance=True,
        touches_before_shot=2
    )
    game_state = GameState(
        minute=78, second=30,
        goal_difference=-1,
        is_home=False,
        is_extra_time=False
    )
    sequence = SequenceContext(
        sequence_length=3,
        sequence_duration=5.0,
        is_counter_attack=True,
        is_fast_break=True,
        distance_covered_in_sequence=60.0
    )
    
    features = extractor.extract_all_features(
        location, defense, shot_context, game_state, sequence
    )
    
    print("Extracted Features:")
    print("=" * 50)
    for name, value in features.items():
        print(f"{name:35s}: {value:.4f}")
    
    print("\n" + "=" * 50)
    print(f"Shot type: {extractor.categorize_shot_type(location, defense, shot_context)}")
    print(f"Distance to goal: {location.distance_to_goal():.2f}m")
    print(f"Angle to goal: {location.angle_to_goal():.2f}°")
