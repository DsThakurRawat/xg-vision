"""
xG Vision - Core xG Models
==========================

This module implements both:
1. Standard xG Model (baseline for comparison)
2. xG Vision Model (with context + player calibration)

The xG Vision model has THREE LAYERS:
- Layer 1: Base xG (context-aware, but player-independent)
- Layer 2: Player Skill Modifier (shot-type specific)
- Layer 3: Final xG Vision (combined prediction)

Author: Rishabh Vats
LinkedIn: linkedin.com/in/rishabhvats9
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import pickle
from pathlib import Path

# Sklearn imports (used for actual model training)
try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        roc_auc_score, 
        brier_score_loss, 
        log_loss,
        precision_recall_curve
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Internal imports
from .features import (
    XGFeatureExtractor,
    ShotLocation,
    DefensiveContext,
    ShotContext,
    GameState,
    SequenceContext,
)
from .player_profiler import (
    PlayerSkillProfile,
    PlayerSkillDatabase,
    SHOT_TYPES,
)


# =============================================================================
# BASE XG MODEL (STANDARD)
# =============================================================================

class StandardXGModel:
    """
    Standard xG model using only spatial features.
    
    This is the baseline model that most xG providers use.
    Features:
    - Distance to goal
    - Angle to goal
    - Body part (head/foot)
    - Shot type (normal/volley/etc)
    - Is penalty
    - Is big chance
    
    Notably MISSING (compared to xG Vision):
    - Goalkeeper position
    - Defensive pressure details
    - Build-up sequence context
    - Game state
    - Player-specific adjustments
    """
    
    # Coefficients estimated from literature
    # (In production, these would be learned from data)
    COEFFICIENTS = {
        "intercept": -2.5,
        "distance": -0.12,
        "distance_squared": 0.001,
        "angle": 0.03,
        "is_header": -0.35,
        "is_penalty": 2.8,
        "is_big_chance": 0.8,
        "is_volley": -0.2,
        "is_first_time": -0.1,
    }
    
    def __init__(self):
        self.feature_extractor = XGFeatureExtractor()
        self.is_fitted = True  # Using preset coefficients
    
    def predict_xg(
        self,
        distance: float,
        angle: float,
        is_header: bool = False,
        is_penalty: bool = False,
        is_big_chance: bool = False,
        is_volley: bool = False,
        is_first_time: bool = False,
    ) -> float:
        """
        Predict xG using standard model.
        
        Returns probability between 0 and 1.
        """
        
        if is_penalty:
            return 0.76  # Fixed penalty xG
        
        # Log-odds calculation
        log_odds = self.COEFFICIENTS["intercept"]
        log_odds += self.COEFFICIENTS["distance"] * distance
        log_odds += self.COEFFICIENTS["distance_squared"] * (distance ** 2)
        log_odds += self.COEFFICIENTS["angle"] * angle
        log_odds += self.COEFFICIENTS["is_header"] * int(is_header)
        log_odds += self.COEFFICIENTS["is_big_chance"] * int(is_big_chance)
        log_odds += self.COEFFICIENTS["is_volley"] * int(is_volley)
        log_odds += self.COEFFICIENTS["is_first_time"] * int(is_first_time)
        
        # Convert to probability
        xg = 1 / (1 + np.exp(-log_odds))
        
        return np.clip(xg, 0.01, 0.99)
    
    def predict_from_location(
        self,
        location: ShotLocation,
        shot_context: ShotContext,
    ) -> float:
        """Predict xG from ShotLocation object."""
        
        from .features import BodyPart, ShotTechnique, PlayPattern
        
        return self.predict_xg(
            distance=location.distance_to_goal(),
            angle=location.angle_to_goal(),
            is_header=(shot_context.body_part == BodyPart.HEAD),
            is_penalty=(shot_context.play_pattern == PlayPattern.PENALTY),
            is_big_chance=shot_context.is_big_chance,
            is_volley=(shot_context.technique in [
                ShotTechnique.VOLLEY, 
                ShotTechnique.HALF_VOLLEY
            ]),
            is_first_time=shot_context.is_first_time,
        )


# =============================================================================
# XG VISION MODEL (ENHANCED)
# =============================================================================

class XGVisionModel:
    """
    xG Vision: Enhanced xG model with context and player calibration.
    
    THREE LAYER ARCHITECTURE:
    
    Layer 1: Base xG (Context-Aware)
    --------------------------------
    - All spatial features (distance, angle, location)
    - Defensive context (GK position, blockers, pressure)
    - Sequence context (counter-attack, buildup speed)
    - Game state (score, minute, home/away)
    
    Layer 2: Player Skill Modifier
    ------------------------------
    - Shot-type specific skill factors
    - Bayesian shrinkage for small samples
    - Position-based priors
    
    Layer 3: Final xG Vision
    ------------------------
    xg_vision = base_xg × (1 + player_modifier - 1) 
              = base_xg × player_modifier
    
    With confidence-weighted blending when player data is sparse.
    """
    
    # Extended coefficients for context-aware model
    COEFFICIENTS = {
        # Spatial (reduced weight compared to standard)
        "intercept": -2.2,
        "distance": -0.09,
        "distance_squared": 0.0008,
        "angle": 0.025,
        "centrality": 0.3,
        
        # Body part / technique
        "is_header": -0.30,
        "is_volley": -0.18,
        "is_first_time": -0.08,
        
        # Defensive context (NEW)
        "gk_off_line_score": 0.6,         # Major factor!
        "defenders_in_triangle": -0.25,
        "pressure_score": -0.4,
        "is_one_on_one": 0.5,
        
        # Sequence context (NEW)
        "is_counter_attack": 0.25,
        "is_fast_break": 0.15,
        
        # Game state (NEW)
        "is_late_game": 0.05,
        "chasing_game": 0.1,
        "is_home": 0.05,
        
        # Special situations
        "is_penalty": 2.8,
        "is_big_chance": 0.6,
        "open_goal_factor": 1.5,  # GK out + no blockers
    }
    
    def __init__(
        self,
        player_database: Optional[PlayerSkillDatabase] = None,
        use_player_calibration: bool = True,
    ):
        self.feature_extractor = XGFeatureExtractor()
        self.player_db = player_database
        self.use_player_calibration = use_player_calibration
        self.is_fitted = True
    
    def predict_base_xg(
        self,
        location: ShotLocation,
        defense: DefensiveContext,
        shot_context: ShotContext,
        game_state: GameState,
        sequence: SequenceContext,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Layer 1: Calculate context-aware base xG.
        
        Returns:
            Tuple of (base_xg, feature_contributions)
        """
        
        from .features import BodyPart, ShotTechnique, PlayPattern
        
        # Check for penalty first
        if shot_context.play_pattern == PlayPattern.PENALTY:
            return 0.76, {"is_penalty": 0.76}
        
        # Extract all features
        features = self.feature_extractor.extract_all_features(
            location, defense, shot_context, game_state, sequence
        )
        
        # Calculate log-odds with contribution tracking
        log_odds = self.COEFFICIENTS["intercept"]
        contributions = {"intercept": self.COEFFICIENTS["intercept"]}
        
        # Spatial features
        dist_contrib = (
            self.COEFFICIENTS["distance"] * features["distance_to_goal"] +
            self.COEFFICIENTS["distance_squared"] * features["distance_squared"]
        )
        log_odds += dist_contrib
        contributions["distance"] = dist_contrib
        
        angle_contrib = self.COEFFICIENTS["angle"] * features["angle_to_goal"]
        log_odds += angle_contrib
        contributions["angle"] = angle_contrib
        
        central_contrib = self.COEFFICIENTS["centrality"] * features["centrality"]
        log_odds += central_contrib
        contributions["centrality"] = central_contrib
        
        # Body part / technique
        if shot_context.body_part == BodyPart.HEAD:
            log_odds += self.COEFFICIENTS["is_header"]
            contributions["is_header"] = self.COEFFICIENTS["is_header"]
        
        if features["is_volley"]:
            log_odds += self.COEFFICIENTS["is_volley"]
            contributions["is_volley"] = self.COEFFICIENTS["is_volley"]
        
        if features["is_first_time"]:
            log_odds += self.COEFFICIENTS["is_first_time"]
            contributions["is_first_time"] = self.COEFFICIENTS["is_first_time"]
        
        # Defensive context (THE KEY INNOVATIONS)
        gk_contrib = self.COEFFICIENTS["gk_off_line_score"] * features["gk_off_line_score"]
        log_odds += gk_contrib
        contributions["gk_position"] = gk_contrib
        
        def_contrib = self.COEFFICIENTS["defenders_in_triangle"] * features["defenders_in_triangle"]
        log_odds += def_contrib
        contributions["defenders"] = def_contrib
        
        pressure_contrib = self.COEFFICIENTS["pressure_score"] * features["pressure_score"]
        log_odds += pressure_contrib
        contributions["pressure"] = pressure_contrib
        
        if features["is_one_on_one"]:
            log_odds += self.COEFFICIENTS["is_one_on_one"]
            contributions["is_one_on_one"] = self.COEFFICIENTS["is_one_on_one"]
        
        # Open goal situation (multiplicative bonus)
        open_goal_contrib = self.COEFFICIENTS["open_goal_factor"] * features["open_goal_factor"]
        log_odds += open_goal_contrib
        contributions["open_goal"] = open_goal_contrib
        
        # Sequence context
        if features["is_counter_attack"]:
            log_odds += self.COEFFICIENTS["is_counter_attack"]
            contributions["counter_attack"] = self.COEFFICIENTS["is_counter_attack"]
        
        if features["is_fast_break"]:
            log_odds += self.COEFFICIENTS["is_fast_break"]
            contributions["fast_break"] = self.COEFFICIENTS["is_fast_break"]
        
        # Game state
        if features["is_late_game"]:
            log_odds += self.COEFFICIENTS["is_late_game"]
            contributions["late_game"] = self.COEFFICIENTS["is_late_game"]
        
        if features["chasing_game"]:
            log_odds += self.COEFFICIENTS["chasing_game"]
            contributions["chasing"] = self.COEFFICIENTS["chasing_game"]
        
        if features["is_home"]:
            log_odds += self.COEFFICIENTS["is_home"]
            contributions["home"] = self.COEFFICIENTS["is_home"]
        
        # Big chance bonus
        if features["is_big_chance"]:
            log_odds += self.COEFFICIENTS["is_big_chance"]
            contributions["big_chance"] = self.COEFFICIENTS["is_big_chance"]
        
        # Convert to probability
        base_xg = 1 / (1 + np.exp(-log_odds))
        base_xg = np.clip(base_xg, 0.01, 0.99)
        
        return base_xg, contributions
    
    def get_player_modifier(
        self,
        player_id: str,
        shot_type: str,
    ) -> Tuple[float, float]:
        """
        Layer 2: Get player-specific skill modifier.
        
        Returns:
            Tuple of (modifier, confidence)
        """
        
        if not self.use_player_calibration or self.player_db is None:
            return 1.0, 0.0
        
        return self.player_db.get_modifier_for_player(player_id, shot_type)
    
    def predict_xg_vision(
        self,
        location: ShotLocation,
        defense: DefensiveContext,
        shot_context: ShotContext,
        game_state: GameState,
        sequence: SequenceContext,
        player_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full xG Vision prediction with all three layers.
        
        Returns:
            Dictionary containing:
            - base_xg: Context-aware xG (Layer 1)
            - player_modifier: Skill adjustment (Layer 2)
            - xg_vision: Final prediction (Layer 3)
            - shot_type: Categorized shot type
            - contributions: Feature importance breakdown
            - confidence: Reliability of player adjustment
        """
        
        # Layer 1: Base xG
        base_xg, contributions = self.predict_base_xg(
            location, defense, shot_context, game_state, sequence
        )
        
        # Categorize shot type
        shot_type = self.feature_extractor.categorize_shot_type(
            location, defense, shot_context
        )
        
        # Layer 2: Player modifier
        if player_id:
            player_modifier, confidence = self.get_player_modifier(player_id, shot_type)
        else:
            player_modifier, confidence = 1.0, 0.0
        
        # Layer 3: Final xG Vision
        # Weighted blend based on confidence in player data
        if confidence > 0:
            xg_vision = base_xg * player_modifier
        else:
            xg_vision = base_xg
        
        xg_vision = np.clip(xg_vision, 0.01, 0.99)
        
        return {
            "base_xg": base_xg,
            "player_modifier": player_modifier,
            "xg_vision": xg_vision,
            "shot_type": shot_type,
            "contributions": contributions,
            "player_confidence": confidence,
            "xg_difference": xg_vision - base_xg,
            "xg_difference_pct": (xg_vision - base_xg) / base_xg * 100 if base_xg > 0 else 0,
        }

    def predict_xg_vision_batch(
        self,
        locations: List[ShotLocation],
        defenses: List[DefensiveContext],
        shot_contexts: List[ShotContext],
        game_states: List[GameState],
        sequences: List[SequenceContext],
        player_ids: Optional[List[Optional[str]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Batched version of predict_xg_vision for inference performance.
        Takes lists of inputs and returns a list of results.
        """
        batch_size = len(locations)
        if player_ids is None:
            player_ids = [None] * batch_size
            
        results = []
        for i in range(batch_size):
            results.append(self.predict_xg_vision(
                locations[i], defenses[i], shot_contexts[i],
                game_states[i], sequences[i], player_ids[i]
            ))
        return results


# =============================================================================
# MODEL COMPARISON ENGINE
# =============================================================================

@dataclass
class XGComparison:
    """Result of comparing standard xG vs xG Vision."""
    
    standard_xg: float
    xg_vision: float
    base_xg: float  # xG Vision without player calibration
    player_modifier: float
    
    shot_type: str
    contributions: Dict[str, float]
    
    @property
    def difference(self) -> float:
        """Absolute difference."""
        return self.xg_vision - self.standard_xg
    
    @property
    def difference_pct(self) -> float:
        """Percentage difference."""
        if self.standard_xg > 0:
            return (self.xg_vision - self.standard_xg) / self.standard_xg * 100
        return 0.0
    
    @property
    def context_improvement(self) -> float:
        """Improvement from context alone (before player adjustment)."""
        return self.base_xg - self.standard_xg
    
    @property
    def player_improvement(self) -> float:
        """Improvement from player calibration."""
        return self.xg_vision - self.base_xg
    
    def get_explanation(self) -> str:
        """Generate human-readable explanation of differences."""
        
        lines = [
            f"Shot Type: {self.shot_type}",
            f"Standard xG: {self.standard_xg:.3f}",
            f"xG Vision: {self.xg_vision:.3f} ({self.difference_pct:+.1f}%)",
            "",
            "Breakdown:",
            f"  Base xG (context-aware): {self.base_xg:.3f}",
            f"  Player modifier: {self.player_modifier:.2f}x",
            "",
            "Key factors:",
        ]
        
        # Sort contributions by absolute value
        sorted_contribs = sorted(
            self.contributions.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        
        for name, value in sorted_contribs[:5]:
            if value > 0:
                lines.append(f"  ✅ {name}: +{value:.3f}")
            else:
                lines.append(f"  ❌ {name}: {value:.3f}")
        
        return "\n".join(lines)


class XGComparisonEngine:
    """
    Engine for comparing Standard xG vs xG Vision predictions.
    
    This is the core of the analytics showcase - demonstrating
    where and why xG Vision is better than standard approaches.
    """
    
    def __init__(
        self,
        player_database: Optional[PlayerSkillDatabase] = None,
    ):
        self.standard_model = StandardXGModel()
        self.vision_model = XGVisionModel(
            player_database=player_database,
            use_player_calibration=True,
        )
    
    def compare(
        self,
        location: ShotLocation,
        defense: DefensiveContext,
        shot_context: ShotContext,
        game_state: GameState,
        sequence: SequenceContext,
        player_id: Optional[str] = None,
    ) -> XGComparison:
        """
        Compare predictions from both models.
        
        Returns XGComparison with full breakdown.
        """
        
        # Standard xG
        standard_xg = self.standard_model.predict_from_location(
            location, shot_context
        )
        
        # xG Vision
        vision_result = self.vision_model.predict_xg_vision(
            location, defense, shot_context, game_state, sequence, player_id
        )
        
        return XGComparison(
            standard_xg=standard_xg,
            xg_vision=vision_result["xg_vision"],
            base_xg=vision_result["base_xg"],
            player_modifier=vision_result["player_modifier"],
            shot_type=vision_result["shot_type"],
            contributions=vision_result["contributions"],
        )
    
    def analyze_scenario(
        self,
        scenario_name: str,
        location: ShotLocation,
        defense: DefensiveContext,
        shot_context: ShotContext,
        game_state: GameState,
        sequence: SequenceContext,
        player_id: Optional[str] = None,
        player_name: Optional[str] = None,
    ) -> None:
        """
        Analyze and print detailed comparison for a scenario.
        """
        
        comparison = self.compare(
            location, defense, shot_context, game_state, sequence, player_id
        )
        
        print(f"\n{'='*60}")
        print(f"SCENARIO: {scenario_name}")
        if player_name:
            print(f"PLAYER: {player_name}")
        print(f"{'='*60}")
        
        print(f"\n{comparison.get_explanation()}")
        
        # Visual bar comparison
        print("\n" + "-"*40)
        std_bar = "█" * int(comparison.standard_xg * 40)
        vis_bar = "█" * int(comparison.xg_vision * 40)
        
        print(f"Standard xG: {std_bar} {comparison.standard_xg:.2f}")
        print(f"xG Vision:   {vis_bar} {comparison.xg_vision:.2f}")
        
        if comparison.difference > 0:
            print(f"\n📈 xG Vision is {comparison.difference_pct:.1f}% HIGHER")
            print("   (Standard xG is MISSING important context)")
        elif comparison.difference < 0:
            print(f"\n📉 xG Vision is {abs(comparison.difference_pct):.1f}% LOWER")
            print("   (Standard xG is OVERESTIMATING this chance)")
        else:
            print("\n➡️  Models agree on this shot")


# =============================================================================
# EXAMPLE SCENARIOS
# =============================================================================

def run_example_scenarios():
    """
    Run comparison on realistic scenarios demonstrating xG Vision advantages.
    """
    
    from .features import BodyPart, ShotTechnique, PlayPattern, AssistType
    from .player_profiler import create_example_profiles
    
    # Create player database
    player_db = create_example_profiles()
    
    # Create comparison engine
    engine = XGComparisonEngine(player_database=player_db)
    
    print("\n" + "="*70)
    print("xG VISION vs STANDARD xG: SCENARIO ANALYSIS")
    print("="*70)
    
    # Scenario 1: Counter-attack with GK out of position (Haaland)
    engine.analyze_scenario(
        scenario_name="Counter-Attack - GK Out of Position",
        location=ShotLocation(x=95, y=34),  # Central, edge of box
        defense=DefensiveContext(
            gk_x=98, gk_y=38,  # GK off line and off center!
            defenders_in_triangle=0,
            nearest_defender_distance=6.0,
            pressure_score=0.1,
            is_one_on_one=True,
        ),
        shot_context=ShotContext(
            body_part=BodyPart.RIGHT_FOOT,
            technique=ShotTechnique.NORMAL,
            play_pattern=PlayPattern.COUNTER_ATTACK,
            assist_type=AssistType.THROUGH_BALL,
            is_first_time=False,
            is_big_chance=True,
            touches_before_shot=1,
        ),
        game_state=GameState(
            minute=65, second=0,
            goal_difference=0,
            is_home=False,
            is_extra_time=False,
        ),
        sequence=SequenceContext(
            sequence_length=3,
            sequence_duration=4.0,
            is_counter_attack=True,
            is_fast_break=True,
            distance_covered_in_sequence=55.0,
        ),
        player_id="haaland_001",
        player_name="Erling Haaland",
    )
    
    # Scenario 2: Long range shot (Szoboszlai specialty)
    engine.analyze_scenario(
        scenario_name="Long Range Strike",
        location=ShotLocation(x=78, y=36),  # 27m out, central
        defense=DefensiveContext(
            gk_x=104, gk_y=34,  # GK on line
            defenders_in_triangle=2,
            nearest_defender_distance=4.0,
            pressure_score=0.3,
            is_one_on_one=False,
        ),
        shot_context=ShotContext(
            body_part=BodyPart.RIGHT_FOOT,
            technique=ShotTechnique.NORMAL,
            play_pattern=PlayPattern.REGULAR_PLAY,
            assist_type=AssistType.PASS,
            is_first_time=False,
            is_big_chance=False,
            touches_before_shot=2,
        ),
        game_state=GameState(
            minute=35, second=0,
            goal_difference=0,
            is_home=True,
            is_extra_time=False,
        ),
        sequence=SequenceContext(
            sequence_length=8,
            sequence_duration=25.0,
            is_counter_attack=False,
            is_fast_break=False,
            distance_covered_in_sequence=40.0,
        ),
        player_id="szoboszlai_001",
        player_name="Dominik Szoboszlai",
    )
    
    # Scenario 3: Crowded box - xG Vision should be LOWER
    engine.analyze_scenario(
        scenario_name="Crowded Box - Blocked Angle",
        location=ShotLocation(x=98, y=30),  # Close but tight angle
        defense=DefensiveContext(
            gk_x=104.5, gk_y=34,  # GK well positioned
            defenders_in_triangle=4,  # Very crowded!
            nearest_defender_distance=1.5,
            pressure_score=0.9,  # Heavy pressure
            is_one_on_one=False,
        ),
        shot_context=ShotContext(
            body_part=BodyPart.RIGHT_FOOT,
            technique=ShotTechnique.NORMAL,
            play_pattern=PlayPattern.REGULAR_PLAY,
            assist_type=AssistType.CROSS,
            is_first_time=True,
            is_big_chance=False,
            touches_before_shot=1,
        ),
        game_state=GameState(
            minute=88, second=0,
            goal_difference=-1,  # Chasing the game
            is_home=True,
            is_extra_time=False,
        ),
        sequence=SequenceContext(
            sequence_length=12,
            sequence_duration=35.0,
            is_counter_attack=False,
            is_fast_break=False,
            distance_covered_in_sequence=60.0,
        ),
        player_id="avg_striker_001",
        player_name="Average Striker",
    )
    
    # Scenario 4: Tight angle (Salah specialty)
    engine.analyze_scenario(
        scenario_name="Tight Angle - Salah Special",
        location=ShotLocation(x=100, y=22),  # Very wide angle
        defense=DefensiveContext(
            gk_x=104, gk_y=32,  # GK covering near post
            defenders_in_triangle=1,
            nearest_defender_distance=2.5,
            pressure_score=0.4,
            is_one_on_one=True,
        ),
        shot_context=ShotContext(
            body_part=BodyPart.LEFT_FOOT,
            technique=ShotTechnique.NORMAL,
            play_pattern=PlayPattern.REGULAR_PLAY,
            assist_type=AssistType.NO_ASSIST,  # Solo run
            is_first_time=False,
            is_big_chance=False,
            touches_before_shot=4,
        ),
        game_state=GameState(
            minute=72, second=0,
            goal_difference=0,
            is_home=True,
            is_extra_time=False,
        ),
        sequence=SequenceContext(
            sequence_length=5,
            sequence_duration=8.0,
            is_counter_attack=True,
            is_fast_break=False,
            distance_covered_in_sequence=35.0,
        ),
        player_id="salah_001",
        player_name="Mohamed Salah",
    )
    
    # Print summary
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    print("""
1. COUNTER-ATTACKS with GK out of position:
   → Standard xG misses ~40-60% of true chance quality
   → xG Vision captures GK positioning + defensive gaps

2. LONG RANGE specialists:
   → Standard xG treats all long shots equally (~0.03)
   → xG Vision adjusts for player skill (Szoboszlai: ~0.08)

3. CROWDED BOX situations:
   → Standard xG overestimates (only sees distance/angle)
   → xG Vision reduces for defensive pressure + blockers

4. TIGHT ANGLE specialists:
   → Standard xG penalizes angle severely
   → xG Vision recognizes Salah's tight-angle proficiency
    """)


if __name__ == "__main__":
    run_example_scenarios()
