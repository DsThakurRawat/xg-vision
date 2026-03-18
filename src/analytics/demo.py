#!/usr/bin/env python3
"""
xG Vision - Analytics Demo Script
=================================

This script demonstrates the full analytics pipeline:
1. Feature extraction
2. Player skill profiling
3. Model comparison (Standard xG vs xG Vision)

Run with: python -m src.analytics.demo
"""

import sys
sys.path.insert(0, '/home/claude/xg-vision')

from src.analytics.features import (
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
from src.analytics.player_profiler import (
    create_example_profiles,
    print_player_skill_report,
)
from src.analytics.xg_models import (
    StandardXGModel,
    XGVisionModel,
    XGComparisonEngine,
    run_example_scenarios,
)


def demo_feature_extraction():
    """Demonstrate feature extraction."""
    
    print("\n" + "="*70)
    print("DEMO 1: FEATURE EXTRACTION")
    print("="*70)
    
    extractor = XGFeatureExtractor()
    
    # Create a sample shot scenario
    location = ShotLocation(x=92, y=40)
    defense = DefensiveContext(
        gk_x=103, gk_y=34,
        defenders_in_triangle=2,
        nearest_defender_distance=3.0,
        pressure_score=0.4,
        is_one_on_one=False,
    )
    shot_context = ShotContext(
        body_part=BodyPart.RIGHT_FOOT,
        technique=ShotTechnique.NORMAL,
        play_pattern=PlayPattern.COUNTER_ATTACK,
        assist_type=AssistType.THROUGH_BALL,
        is_first_time=False,
        is_big_chance=True,
        touches_before_shot=2,
    )
    game_state = GameState(
        minute=78, second=30,
        goal_difference=-1,
        is_home=False,
        is_extra_time=False,
    )
    sequence = SequenceContext(
        sequence_length=4,
        sequence_duration=6.0,
        is_counter_attack=True,
        is_fast_break=True,
        distance_covered_in_sequence=55.0,
    )
    
    features = extractor.extract_all_features(
        location, defense, shot_context, game_state, sequence
    )
    
    print(f"\nShot Location: ({location.x:.1f}m, {location.y:.1f}m)")
    print(f"Distance to goal: {location.distance_to_goal():.2f}m")
    print(f"Angle to goal: {location.angle_to_goal():.2f}°")
    print(f"Shot type: {extractor.categorize_shot_type(location, defense, shot_context)}")
    
    print(f"\nExtracted {len(features)} features:")
    print("-" * 40)
    
    # Group features by category
    spatial = ['distance_to_goal', 'angle_to_goal', 'centrality', 'is_penalty_area']
    defensive = ['defenders_in_triangle', 'pressure_score', 'gk_off_line_score', 'is_one_on_one']
    context = ['is_counter_attack', 'is_fast_break', 'is_late_game', 'chasing_game']
    
    print("\nSpatial Features:")
    for f in spatial:
        if f in features:
            print(f"  {f}: {features[f]:.4f}")
    
    print("\nDefensive Features:")
    for f in defensive:
        if f in features:
            print(f"  {f}: {features[f]:.4f}")
    
    print("\nContext Features:")
    for f in context:
        if f in features:
            print(f"  {f}: {features[f]:.4f}")


def demo_player_profiling():
    """Demonstrate player skill profiling."""
    
    print("\n" + "="*70)
    print("DEMO 2: PLAYER SKILL PROFILING")
    print("="*70)
    
    # Create database with example players
    db = create_example_profiles()
    
    # Print skill reports for key players
    for player_id in ["haaland_001", "szoboszlai_001"]:
        profile = db.get_player(player_id)
        if profile:
            print_player_skill_report(profile)
    
    # Show top specialists
    print("\n" + "-"*50)
    print("TOP SPECIALISTS BY SHOT TYPE")
    print("-"*50)
    
    for shot_type in ["one_on_one", "long_range", "free_kick"]:
        specialists = db.get_top_specialists(shot_type, min_attempts=10)
        print(f"\n{shot_type.upper()}:")
        for name, mod, att in specialists[:3]:
            print(f"  {name}: {mod:.2f}x modifier ({att} attempts)")


def demo_model_comparison():
    """Demonstrate model comparison."""
    
    print("\n" + "="*70)
    print("DEMO 3: MODEL COMPARISON")
    print("="*70)
    
    # Create player database
    db = create_example_profiles()
    
    # Create models
    standard_model = StandardXGModel()
    vision_model = XGVisionModel(player_database=db)
    
    # Test scenarios
    scenarios = [
        {
            "name": "Easy 1v1 (Haaland)",
            "location": ShotLocation(x=95, y=34),
            "defense": DefensiveContext(
                gk_x=100, gk_y=34,
                defenders_in_triangle=0,
                nearest_defender_distance=8.0,
                pressure_score=0.1,
                is_one_on_one=True,
            ),
            "shot_context": ShotContext(
                body_part=BodyPart.RIGHT_FOOT,
                technique=ShotTechnique.NORMAL,
                play_pattern=PlayPattern.COUNTER_ATTACK,
                assist_type=AssistType.THROUGH_BALL,
                is_first_time=False,
                is_big_chance=True,
                touches_before_shot=1,
            ),
            "player_id": "haaland_001",
        },
        {
            "name": "Long Range (Szoboszlai)",
            "location": ShotLocation(x=78, y=34),
            "defense": DefensiveContext(
                gk_x=104, gk_y=34,
                defenders_in_triangle=2,
                nearest_defender_distance=3.0,
                pressure_score=0.3,
                is_one_on_one=False,
            ),
            "shot_context": ShotContext(
                body_part=BodyPart.RIGHT_FOOT,
                technique=ShotTechnique.NORMAL,
                play_pattern=PlayPattern.REGULAR_PLAY,
                assist_type=AssistType.PASS,
                is_first_time=False,
                is_big_chance=False,
                touches_before_shot=2,
            ),
            "player_id": "szoboszlai_001",
        },
        {
            "name": "Crowded Box (Average)",
            "location": ShotLocation(x=98, y=30),
            "defense": DefensiveContext(
                gk_x=104, gk_y=34,
                defenders_in_triangle=4,
                nearest_defender_distance=1.5,
                pressure_score=0.9,
                is_one_on_one=False,
            ),
            "shot_context": ShotContext(
                body_part=BodyPart.RIGHT_FOOT,
                technique=ShotTechnique.NORMAL,
                play_pattern=PlayPattern.REGULAR_PLAY,
                assist_type=AssistType.CROSS,
                is_first_time=True,
                is_big_chance=False,
                touches_before_shot=1,
            ),
            "player_id": "avg_striker_001",
        },
    ]
    
    game_state = GameState(minute=60, second=0, goal_difference=0, is_home=True, is_extra_time=False)
    sequence = SequenceContext(sequence_length=5, sequence_duration=10.0, is_counter_attack=False, is_fast_break=False, distance_covered_in_sequence=30.0)
    
    print(f"\n{'Scenario':<30} {'Standard':>10} {'xG Vision':>10} {'Diff':>10}")
    print("-" * 60)
    
    for s in scenarios:
        # Standard xG
        std_xg = standard_model.predict_from_location(s["location"], s["shot_context"])
        
        # xG Vision
        vision_result = vision_model.predict_xg_vision(
            s["location"], s["defense"], s["shot_context"],
            game_state, sequence, s["player_id"]
        )
        
        diff = vision_result["xg_vision"] - std_xg
        diff_pct = diff / std_xg * 100 if std_xg > 0 else 0
        
        print(f"{s['name']:<30} {std_xg:>10.3f} {vision_result['xg_vision']:>10.3f} {diff_pct:>+9.1f}%")
    
    print("\n" + "-" * 60)
    print("Positive diff = Standard xG underestimates")
    print("Negative diff = Standard xG overestimates")


def main():
    """Run all demos."""
    
    print("\n" + "="*70)
    print("╔═══════════════════════════════════════════════════════════════════╗")
    print("║               xG VISION - ANALYTICS ENGINE DEMO                   ║")
    print("║                                                                   ║")
    print("║   Author: Rishabh Vats                                            ║")
    print("║   LinkedIn: linkedin.com/in/rishabhvats9                          ║")
    print("╚═══════════════════════════════════════════════════════════════════╝")
    
    demo_feature_extraction()
    demo_player_profiling()
    demo_model_comparison()
    
    print("\n" + "="*70)
    print("RUNNING FULL SCENARIO ANALYSIS...")
    print("="*70)
    
    run_example_scenarios()
    
    print("\n" + "="*70)
    print("DEMO COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
