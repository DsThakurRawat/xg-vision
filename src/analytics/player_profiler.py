"""
xG Vision - Player Skill Profiler
=================================

This module implements player-specific skill calibration for xG.
This is the KEY INNOVATION that addresses the limitation of standard xG:
"Why should Haaland's 1v1 have the same xG as an average striker's?"

The approach:
1. Track each player's historical performance by shot type
2. Calculate skill modifiers using Bayesian shrinkage
3. Apply modifiers to base xG for personalized predictions

Shot Types Tracked:
- Long range (>20m)
- One-on-one (only GK to beat)
- Headers
- Free kicks
- Penalties
- Tight angles (<20°)
- Big chances (high xG situations)
- Regular shots

Author: Rishabh Vats
LinkedIn: linkedin.com/in/rishabhvats9
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import json
from pathlib import Path


# =============================================================================
# SHOT TYPE DEFINITIONS
# =============================================================================

SHOT_TYPES = [
    "long_range",      # >20m from goal
    "one_on_one",      # Only GK to beat
    "header",          # Headed attempts
    "free_kick",       # Direct free kicks
    "penalty",         # Penalty kicks
    "tight_angle",     # <20° angle to goal
    "big_chance",      # High xG opportunity
    "regular",         # Everything else
]

# Position-based prior strengths (how much to trust position average)
POSITION_PRIORS = {
    "striker": {
        "long_range": 0.03,
        "one_on_one": 0.70,
        "header": 0.45,
        "free_kick": 0.10,
        "penalty": 0.78,
        "tight_angle": 0.35,
        "big_chance": 0.75,
        "regular": 0.12,
    },
    "attacking_midfielder": {
        "long_range": 0.05,
        "one_on_one": 0.55,
        "header": 0.35,
        "free_kick": 0.12,
        "penalty": 0.76,
        "tight_angle": 0.30,
        "big_chance": 0.65,
        "regular": 0.10,
    },
    "winger": {
        "long_range": 0.04,
        "one_on_one": 0.60,
        "header": 0.30,
        "free_kick": 0.08,
        "penalty": 0.75,
        "tight_angle": 0.35,
        "big_chance": 0.68,
        "regular": 0.09,
    },
    "midfielder": {
        "long_range": 0.04,
        "one_on_one": 0.45,
        "header": 0.30,
        "free_kick": 0.10,
        "penalty": 0.74,
        "tight_angle": 0.25,
        "big_chance": 0.55,
        "regular": 0.08,
    },
    "defender": {
        "long_range": 0.02,
        "one_on_one": 0.35,
        "header": 0.35,  # Set piece headers
        "free_kick": 0.05,
        "penalty": 0.70,
        "tight_angle": 0.20,
        "big_chance": 0.45,
        "regular": 0.06,
    },
    "goalkeeper": {
        "long_range": 0.01,
        "one_on_one": 0.20,
        "header": 0.15,
        "free_kick": 0.02,
        "penalty": 0.65,
        "tight_angle": 0.15,
        "big_chance": 0.30,
        "regular": 0.03,
    },
}

# Population averages (used as baseline)
POPULATION_AVERAGES = {
    "long_range": 0.035,
    "one_on_one": 0.55,
    "header": 0.35,
    "free_kick": 0.08,
    "penalty": 0.76,
    "tight_angle": 0.28,
    "big_chance": 0.65,
    "regular": 0.09,
}


# =============================================================================
# PLAYER SKILL PROFILE
# =============================================================================

@dataclass
class ShotTypeStats:
    """Statistics for a specific shot type."""
    attempts: int = 0
    goals: int = 0
    total_xg: float = 0.0
    
    @property
    def conversion_rate(self) -> float:
        """Actual conversion rate."""
        if self.attempts == 0:
            return 0.0
        return self.goals / self.attempts
    
    @property
    def average_xg(self) -> float:
        """Average xG of attempts."""
        if self.attempts == 0:
            return 0.0
        return self.total_xg / self.attempts
    
    @property
    def xg_overperformance(self) -> float:
        """Goals - xG (positive = overperforming)."""
        return self.goals - self.total_xg
    
    @property
    def xg_overperformance_rate(self) -> float:
        """Overperformance as a ratio."""
        if self.total_xg == 0:
            return 0.0
        return (self.goals - self.total_xg) / self.total_xg


@dataclass
class PlayerSkillProfile:
    """
    Complete skill profile for a player.
    
    Tracks performance across all shot types and calculates
    skill modifiers for xG adjustment.
    """
    
    player_id: str
    player_name: str
    position: str
    
    # Shot type statistics
    shot_stats: Dict[str, ShotTypeStats] = field(default_factory=dict)
    
    # Metadata
    seasons_tracked: List[str] = field(default_factory=list)
    total_minutes: int = 0
    
    def __post_init__(self):
        # Initialize stats for all shot types
        if not self.shot_stats:
            self.shot_stats = {st: ShotTypeStats() for st in SHOT_TYPES}
    
    def add_shot(
        self, 
        shot_type: str, 
        is_goal: bool, 
        base_xg: float
    ):
        """Record a new shot for this player."""
        if shot_type not in self.shot_stats:
            self.shot_stats[shot_type] = ShotTypeStats()
        
        self.shot_stats[shot_type].attempts += 1
        self.shot_stats[shot_type].goals += int(is_goal)
        self.shot_stats[shot_type].total_xg += base_xg
    
    def get_skill_modifier(
        self, 
        shot_type: str,
        min_samples: int = 10,
        shrinkage_strength: float = 0.5
    ) -> Tuple[float, float]:
        """
        Calculate skill modifier for a shot type using Bayesian shrinkage.
        
        Returns:
            Tuple of (modifier, confidence)
            - modifier: multiplicative factor (1.0 = average, 1.2 = 20% better)
            - confidence: 0-1 indicating reliability of estimate
        """
        
        stats = self.shot_stats.get(shot_type, ShotTypeStats())
        
        # Get position prior
        position_key = self._normalize_position()
        position_prior = POSITION_PRIORS.get(position_key, POSITION_PRIORS["midfielder"])
        prior_rate = position_prior.get(shot_type, POPULATION_AVERAGES[shot_type])
        
        # Calculate confidence based on sample size
        # More samples = less shrinkage toward prior
        confidence = min(stats.attempts / (min_samples * 3), 1.0)
        
        if stats.attempts < min_samples:
            # Heavy shrinkage toward position prior
            shrinkage = shrinkage_strength * (1 - stats.attempts / min_samples)
            if stats.average_xg > 0:
                observed_skill = stats.conversion_rate / stats.average_xg
            else:
                observed_skill = 1.0
            
            # Blend observed with prior
            modifier = (1 - shrinkage) * observed_skill + shrinkage * 1.0
            
        else:
            # Enough samples - use observed rate with mild shrinkage
            if stats.average_xg > 0:
                observed_skill = stats.conversion_rate / stats.average_xg
            else:
                observed_skill = stats.conversion_rate / POPULATION_AVERAGES[shot_type]
            
            # Light shrinkage based on sample size
            samples_factor = min(stats.attempts / 50, 1.0)
            shrinkage = shrinkage_strength * (1 - samples_factor)
            
            modifier = (1 - shrinkage) * observed_skill + shrinkage * 1.0
        
        # Clamp modifier to reasonable range
        modifier = np.clip(modifier, 0.5, 2.0)
        
        return modifier, confidence
    
    def get_all_modifiers(self) -> Dict[str, Dict[str, float]]:
        """Get skill modifiers for all shot types."""
        modifiers = {}
        for shot_type in SHOT_TYPES:
            mod, conf = self.get_skill_modifier(shot_type)
            modifiers[shot_type] = {
                "modifier": mod,
                "confidence": conf,
                "attempts": self.shot_stats[shot_type].attempts,
                "goals": self.shot_stats[shot_type].goals,
                "conversion_rate": self.shot_stats[shot_type].conversion_rate,
            }
        return modifiers
    
    def _normalize_position(self) -> str:
        """Map detailed position to broad category."""
        pos_lower = self.position.lower()
        
        if any(x in pos_lower for x in ['striker', 'forward', 'cf', 'st']):
            return "striker"
        elif any(x in pos_lower for x in ['winger', 'wing', 'lw', 'rw', 'lm', 'rm']):
            return "winger"
        elif any(x in pos_lower for x in ['cam', 'attacking mid', 'no.10', 'second striker']):
            return "attacking_midfielder"
        elif any(x in pos_lower for x in ['midfielder', 'mid', 'cm', 'cdm', 'dm']):
            return "midfielder"
        elif any(x in pos_lower for x in ['defender', 'back', 'cb', 'lb', 'rb', 'fb']):
            return "defender"
        elif any(x in pos_lower for x in ['goalkeeper', 'keeper', 'gk']):
            return "goalkeeper"
        else:
            return "midfielder"  # default
    
    def to_dict(self) -> Dict:
        """Serialize profile to dictionary."""
        return {
            "player_id": self.player_id,
            "player_name": self.player_name,
            "position": self.position,
            "shot_stats": {
                st: {
                    "attempts": stats.attempts,
                    "goals": stats.goals,
                    "total_xg": stats.total_xg,
                }
                for st, stats in self.shot_stats.items()
            },
            "seasons_tracked": self.seasons_tracked,
            "total_minutes": self.total_minutes,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "PlayerSkillProfile":
        """Deserialize profile from dictionary."""
        profile = cls(
            player_id=data["player_id"],
            player_name=data["player_name"],
            position=data["position"],
            seasons_tracked=data.get("seasons_tracked", []),
            total_minutes=data.get("total_minutes", 0),
        )
        
        for st, stats_data in data.get("shot_stats", {}).items():
            profile.shot_stats[st] = ShotTypeStats(
                attempts=stats_data["attempts"],
                goals=stats_data["goals"],
                total_xg=stats_data["total_xg"],
            )
        
        return profile


# =============================================================================
# PLAYER DATABASE
# =============================================================================

class PlayerSkillDatabase:
    """
    Database of player skill profiles.
    
    Handles loading, saving, and querying player profiles.
    """
    
    def __init__(self, storage_path: Optional[Path] = None):
        self.profiles: Dict[str, PlayerSkillProfile] = {}
        self.storage_path = storage_path
        
        if storage_path and storage_path.exists():
            self.load()
    
    def add_player(self, profile: PlayerSkillProfile):
        """Add or update a player profile."""
        self.profiles[profile.player_id] = profile
    
    def get_player(self, player_id: str) -> Optional[PlayerSkillProfile]:
        """Get a player profile by ID."""
        return self.profiles.get(player_id)
    
    def get_player_by_name(self, name: str) -> Optional[PlayerSkillProfile]:
        """Get a player profile by name (fuzzy match)."""
        name_lower = name.lower()
        for profile in self.profiles.values():
            if name_lower in profile.player_name.lower():
                return profile
        return None
    
    def record_shot(
        self,
        player_id: str,
        player_name: str,
        position: str,
        shot_type: str,
        is_goal: bool,
        base_xg: float
    ):
        """Record a shot for a player, creating profile if needed."""
        
        if player_id not in self.profiles:
            self.profiles[player_id] = PlayerSkillProfile(
                player_id=player_id,
                player_name=player_name,
                position=position,
            )
        
        self.profiles[player_id].add_shot(shot_type, is_goal, base_xg)
    
    def get_modifier_for_player(
        self,
        player_id: str,
        shot_type: str
    ) -> Tuple[float, float]:
        """Get skill modifier for a specific player and shot type."""
        
        profile = self.profiles.get(player_id)
        if profile is None:
            return 1.0, 0.0  # No data, use baseline
        
        return profile.get_skill_modifier(shot_type)
    
    def save(self):
        """Save database to disk."""
        if self.storage_path is None:
            return
        
        data = {
            pid: profile.to_dict()
            for pid, profile in self.profiles.items()
        }
        
        with open(self.storage_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self):
        """Load database from disk."""
        if self.storage_path is None or not self.storage_path.exists():
            return
        
        with open(self.storage_path, 'r') as f:
            data = json.load(f)
        
        self.profiles = {
            pid: PlayerSkillProfile.from_dict(pdata)
            for pid, pdata in data.items()
        }
    
    def get_top_specialists(
        self, 
        shot_type: str, 
        min_attempts: int = 20,
        top_n: int = 10
    ) -> List[Tuple[str, float, int]]:
        """
        Get top performers for a specific shot type.
        
        Returns list of (player_name, modifier, attempts)
        """
        
        specialists = []
        
        for profile in self.profiles.values():
            stats = profile.shot_stats.get(shot_type, ShotTypeStats())
            if stats.attempts >= min_attempts:
                modifier, _ = profile.get_skill_modifier(shot_type)
                specialists.append((
                    profile.player_name,
                    modifier,
                    stats.attempts
                ))
        
        # Sort by modifier descending
        specialists.sort(key=lambda x: x[1], reverse=True)
        
        return specialists[:top_n]


# =============================================================================
# EXAMPLE ELITE PLAYER PROFILES
# =============================================================================

def create_example_profiles() -> PlayerSkillDatabase:
    """
    Create example profiles for elite players to demonstrate the system.
    
    Data is illustrative - in production, this would be calculated from
    actual historical shot data.
    """
    
    db = PlayerSkillDatabase()
    
    # Erling Haaland - Elite 1v1 finisher, big chance converter
    haaland = PlayerSkillProfile(
        player_id="haaland_001",
        player_name="Erling Haaland",
        position="Striker",
    )
    haaland.shot_stats = {
        "long_range": ShotTypeStats(attempts=45, goals=3, total_xg=1.6),
        "one_on_one": ShotTypeStats(attempts=85, goals=68, total_xg=47.0),  # Elite!
        "header": ShotTypeStats(attempts=95, goals=38, total_xg=33.0),
        "free_kick": ShotTypeStats(attempts=5, goals=0, total_xg=0.4),
        "penalty": ShotTypeStats(attempts=28, goals=25, total_xg=21.3),
        "tight_angle": ShotTypeStats(attempts=30, goals=8, total_xg=8.4),
        "big_chance": ShotTypeStats(attempts=120, goals=95, total_xg=78.0),  # Elite!
        "regular": ShotTypeStats(attempts=150, goals=18, total_xg=13.5),
    }
    db.add_player(haaland)
    
    # Dominik Szoboszlai - Long range specialist
    szoboszlai = PlayerSkillProfile(
        player_id="szoboszlai_001",
        player_name="Dominik Szoboszlai",
        position="Attacking Midfielder",
    )
    szoboszlai.shot_stats = {
        "long_range": ShotTypeStats(attempts=120, goals=12, total_xg=4.2),  # Elite!
        "one_on_one": ShotTypeStats(attempts=15, goals=9, total_xg=8.3),
        "header": ShotTypeStats(attempts=20, goals=4, total_xg=7.0),
        "free_kick": ShotTypeStats(attempts=35, goals=5, total_xg=2.8),  # Good!
        "penalty": ShotTypeStats(attempts=8, goals=7, total_xg=6.1),
        "tight_angle": ShotTypeStats(attempts=18, goals=3, total_xg=5.0),
        "big_chance": ShotTypeStats(attempts=25, goals=18, total_xg=16.3),
        "regular": ShotTypeStats(attempts=85, goals=8, total_xg=7.7),
    }
    db.add_player(szoboszlai)
    
    # James Ward-Prowse - Free kick specialist
    ward_prowse = PlayerSkillProfile(
        player_id="wardprowse_001",
        player_name="James Ward-Prowse",
        position="Midfielder",
    )
    ward_prowse.shot_stats = {
        "long_range": ShotTypeStats(attempts=95, goals=6, total_xg=3.3),
        "one_on_one": ShotTypeStats(attempts=8, goals=4, total_xg=4.4),
        "header": ShotTypeStats(attempts=15, goals=2, total_xg=5.3),
        "free_kick": ShotTypeStats(attempts=85, goals=15, total_xg=6.8),  # Elite!
        "penalty": ShotTypeStats(attempts=18, goals=16, total_xg=13.7),
        "tight_angle": ShotTypeStats(attempts=12, goals=1, total_xg=3.4),
        "big_chance": ShotTypeStats(attempts=20, goals=12, total_xg=13.0),
        "regular": ShotTypeStats(attempts=110, goals=7, total_xg=9.9),
    }
    db.add_player(ward_prowse)
    
    # Mohamed Salah - Tight angle specialist, 1v1 finisher
    salah = PlayerSkillProfile(
        player_id="salah_001",
        player_name="Mohamed Salah",
        position="Winger",
    )
    salah.shot_stats = {
        "long_range": ShotTypeStats(attempts=85, goals=5, total_xg=3.0),
        "one_on_one": ShotTypeStats(attempts=75, goals=52, total_xg=41.3),  # Elite!
        "header": ShotTypeStats(attempts=35, goals=8, total_xg=12.3),
        "free_kick": ShotTypeStats(attempts=25, goals=2, total_xg=2.0),
        "penalty": ShotTypeStats(attempts=45, goals=40, total_xg=34.2),  # Elite!
        "tight_angle": ShotTypeStats(attempts=65, goals=22, total_xg=18.2),  # Elite!
        "big_chance": ShotTypeStats(attempts=90, goals=68, total_xg=58.5),
        "regular": ShotTypeStats(attempts=180, goals=25, total_xg=16.2),
    }
    db.add_player(salah)
    
    # Average Striker (for comparison)
    avg_striker = PlayerSkillProfile(
        player_id="avg_striker_001",
        player_name="Average Striker",
        position="Striker",
    )
    avg_striker.shot_stats = {
        "long_range": ShotTypeStats(attempts=50, goals=2, total_xg=1.75),
        "one_on_one": ShotTypeStats(attempts=40, goals=22, total_xg=22.0),
        "header": ShotTypeStats(attempts=60, goals=21, total_xg=21.0),
        "free_kick": ShotTypeStats(attempts=10, goals=1, total_xg=0.8),
        "penalty": ShotTypeStats(attempts=15, goals=11, total_xg=11.4),
        "tight_angle": ShotTypeStats(attempts=25, goals=7, total_xg=7.0),
        "big_chance": ShotTypeStats(attempts=50, goals=33, total_xg=32.5),
        "regular": ShotTypeStats(attempts=100, goals=9, total_xg=9.0),
    }
    db.add_player(avg_striker)
    
    return db


# =============================================================================
# ANALYSIS UTILITIES
# =============================================================================

def print_player_skill_report(profile: PlayerSkillProfile):
    """Print a formatted skill report for a player."""
    
    print(f"\n{'='*60}")
    print(f"PLAYER SKILL PROFILE: {profile.player_name}")
    print(f"Position: {profile.position}")
    print(f"{'='*60}\n")
    
    print(f"{'Shot Type':<15} {'Att':>6} {'Goals':>6} {'Conv%':>8} {'xG':>8} {'Over%':>8} {'Mod':>6}")
    print("-" * 60)
    
    for shot_type in SHOT_TYPES:
        stats = profile.shot_stats[shot_type]
        modifier, confidence = profile.get_skill_modifier(shot_type)
        
        conv_rate = stats.conversion_rate * 100
        overperf = stats.xg_overperformance_rate * 100
        
        # Highlight elite skills
        mod_str = f"{modifier:.2f}"
        if modifier > 1.3:
            mod_str = f"{modifier:.2f}*"  # Star for elite
        
        print(f"{shot_type:<15} {stats.attempts:>6} {stats.goals:>6} "
              f"{conv_rate:>7.1f}% {stats.total_xg:>7.1f} {overperf:>+7.1f}% {mod_str:>6}")
    
    print("-" * 60)
    
    # Summary
    total_attempts = sum(s.attempts for s in profile.shot_stats.values())
    total_goals = sum(s.goals for s in profile.shot_stats.values())
    total_xg = sum(s.total_xg for s in profile.shot_stats.values())
    
    print(f"{'TOTAL':<15} {total_attempts:>6} {total_goals:>6} "
          f"{total_goals/total_attempts*100:>7.1f}% {total_xg:>7.1f} "
          f"{(total_goals-total_xg)/total_xg*100:>+7.1f}%")
    
    # Highlight specializations
    print(f"\n{'SPECIALIZATIONS':}")
    modifiers = profile.get_all_modifiers()
    for st, data in modifiers.items():
        if data["modifier"] > 1.2 and data["attempts"] >= 20:
            print(f"  ⭐ {st}: {data['modifier']:.2f}x "
                  f"({data['attempts']} attempts, {data['goals']} goals)")


def compare_players(
    profiles: List[PlayerSkillProfile],
    shot_type: str
):
    """Compare players for a specific shot type."""
    
    print(f"\n{'='*50}")
    print(f"COMPARISON: {shot_type.upper()}")
    print(f"{'='*50}\n")
    
    print(f"{'Player':<25} {'Att':>6} {'Goals':>6} {'Modifier':>10}")
    print("-" * 50)
    
    comparisons = []
    for profile in profiles:
        stats = profile.shot_stats[shot_type]
        modifier, _ = profile.get_skill_modifier(shot_type)
        comparisons.append((profile.player_name, stats.attempts, stats.goals, modifier))
    
    # Sort by modifier
    comparisons.sort(key=lambda x: x[3], reverse=True)
    
    for name, att, goals, mod in comparisons:
        print(f"{name:<25} {att:>6} {goals:>6} {mod:>10.2f}x")


if __name__ == "__main__":
    # Create example database
    db = create_example_profiles()
    
    # Print reports for elite players
    for player_id in ["haaland_001", "szoboszlai_001", "salah_001", "wardprowse_001"]:
        profile = db.get_player(player_id)
        if profile:
            print_player_skill_report(profile)
    
    # Compare players for specific shot types
    print("\n" + "="*60)
    print("SHOT TYPE COMPARISONS")
    print("="*60)
    
    all_profiles = list(db.profiles.values())
    
    compare_players(all_profiles, "one_on_one")
    compare_players(all_profiles, "long_range")
    compare_players(all_profiles, "free_kick")
    compare_players(all_profiles, "tight_angle")
    
    # Get top specialists
    print("\n" + "="*50)
    print("TOP SPECIALISTS BY SHOT TYPE")
    print("="*50)
    
    for shot_type in ["one_on_one", "long_range", "free_kick", "header"]:
        specialists = db.get_top_specialists(shot_type, min_attempts=10)
        print(f"\n{shot_type.upper()}:")
        for name, mod, att in specialists[:3]:
            print(f"  {name}: {mod:.2f}x ({att} attempts)")
