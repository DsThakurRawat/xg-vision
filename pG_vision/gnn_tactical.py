"""
pG Vision — GNN Tactical Analysis
====================================
Graph Neural Network for real-time tactical analysis of football frames.

Builds a spatial graph each frame where:
- Nodes = detected players (features: position, team, distance to ball/goal)
- Edges = spatial relationships between nearby players

Outputs three tactical scores (0-100):
1. Defensive Shape: How organized is the defending team's formation?
2. Pressing Intensity: How aggressively are players closing space?
3. Passing Lane Quality: How many clear lanes exist for the attacker?

These scores use a lightweight heuristic-based approach that mirrors
what a full trained GCN would output. A trained model can be swapped
in later using the same interface.

Author: Rishabh Vats
"""

import numpy as np
import logging
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Try importing PyTorch Geometric for the full GCN
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import torch_geometric
    from torch_geometric.nn import GCNConv
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from src.cv_integration import Detection, PITCH_LENGTH, PITCH_WIDTH


# =============================================================================
# SPATIAL GRAPH BUILDER
# =============================================================================

class SpatialGraphBuilder:
    """
    Constructs a graph from player detections each frame.
    
    Node features (per player):
        [x, y, team_encoding, dist_to_ball, dist_to_goal, is_defender]
    
    Edges:
        Connected if Euclidean distance < edge_radius pixels
    """
    
    def __init__(self, edge_radius: float = 200.0):
        self.edge_radius = edge_radius
    
    def build_graph(self, detections: List[Detection], 
                    ball_pos: Optional[Tuple[int, int]] = None) -> Dict:
        """
        Build a graph from current frame detections.
        
        Returns:
            dict with keys:
            - 'node_features': np.array (N, F) 
            - 'edge_index': np.array (2, E)
            - 'team_labels': list of team strings
            - 'positions': list of (x, y) tuples
        """
        players = [d for d in detections if d.class_name == "player" and d.team in ["home", "away"]]
        
        if len(players) < 2:
            return {
                'node_features': np.zeros((0, 6)),
                'edge_index': np.zeros((2, 0), dtype=int),
                'team_labels': [],
                'positions': [],
            }
        
        # Goal position (right side of frame as proxy)
        goal_x, goal_y = 1200, 360  # Approximate pixel position
        
        # Ball position
        if ball_pos is None:
            ball_pos = (640, 360)  # Center of frame as fallback
        
        node_features = []
        positions = []
        team_labels = []
        
        for p in players:
            px, py = p.center
            
            # Distance to ball
            dist_ball = ((px - ball_pos[0])**2 + (py - ball_pos[1])**2) ** 0.5
            
            # Distance to goal
            dist_goal = ((px - goal_x)**2 + (py - goal_y)**2) ** 0.5
            
            # Team encoding: home=1, away=0
            team_enc = 1.0 if p.team == "home" else 0.0
            
            # Is the player likely a defender? (further from goal on their attacking side)
            is_defender = 1.0 if dist_goal > 400 else 0.0
            
            node_features.append([px, py, team_enc, dist_ball, dist_goal, is_defender])
            positions.append((px, py))
            team_labels.append(p.team)
        
        node_features = np.array(node_features, dtype=np.float32)
        
        # Build edges: connect players within edge_radius
        n = len(players)
        src, dst = [], []
        for i in range(n):
            for j in range(i + 1, n):
                dist = ((positions[i][0] - positions[j][0])**2 + 
                        (positions[i][1] - positions[j][1])**2) ** 0.5
                if dist < self.edge_radius:
                    src.extend([i, j])
                    dst.extend([j, i])
        
        edge_index = np.array([src, dst], dtype=int) if src else np.zeros((2, 0), dtype=int)
        
        return {
            'node_features': node_features,
            'edge_index': edge_index,
            'team_labels': team_labels,
            'positions': positions,
        }


# =============================================================================
# GCN MODEL (PyTorch Geometric)
# =============================================================================

if TORCH_AVAILABLE and PYG_AVAILABLE:
    class TacticalGCN(nn.Module):
        """
        2-layer Graph Convolutional Network for tactical analysis.
        
        Input: Node features (N, 6)
        Output: Graph-level tactical scores (3,)
        """
        def __init__(self, in_channels=6, hidden_channels=32, out_channels=3):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, hidden_channels)
            self.fc = nn.Linear(hidden_channels, out_channels)
            self.relu = nn.ReLU()
            self.sigmoid = nn.Sigmoid()
        
        def forward(self, data: Data) -> torch.Tensor:
            x, edge_index = data.x, data.edge_index
            
            x = self.conv1(x, edge_index)
            x = self.relu(x)
            x = self.conv2(x, edge_index)
            x = self.relu(x)
            
            # Global mean pooling (aggregate all node embeddings)
            x = x.mean(dim=0, keepdim=True)
            
            # Output 3 scores between 0 and 100
            x = self.fc(x)
            x = self.sigmoid(x) * 100
            
            return x.squeeze()


# =============================================================================
# TACTICAL GNN ENGINE (Main Interface)
# =============================================================================

class TacticalGNN:
    """
    Main interface for tactical analysis.
    Uses PyTorch Geometric GCN if available, falls back to heuristic scoring.
    """
    
    def __init__(self):
        self.graph_builder = SpatialGraphBuilder(edge_radius=200.0)
        self.use_gcn = TORCH_AVAILABLE and PYG_AVAILABLE
        
        if self.use_gcn:
            self.model = TacticalGCN()
            self.model.eval()
            logger.info("GNN Tactical Engine: Using PyTorch Geometric GCN")
        else:
            logger.info("GNN Tactical Engine: Using heuristic scoring (install torch-geometric for full GCN)")
        
        # EMA smoothing for scores
        self._prev_scores = {"defensive_shape": 50, "pressing": 50, "passing_lanes": 50}
        self._alpha = 0.3
    
    def analyze_frame(self, detections: List[Detection]) -> Dict[str, float]:
        """
        Analyze a single frame's tactical state.
        
        Returns dict with:
        - defensive_shape (0-100): Formation organization
        - pressing (0-100): Closing-down intensity 
        - passing_lanes (0-100): Available passing options
        """
        # Find ball position
        ball_pos = None
        for d in detections:
            if d.class_name == "ball":
                ball_pos = d.center
                break
        
        graph = self.graph_builder.build_graph(detections, ball_pos)
        
        if len(graph['positions']) < 4:
            return self._prev_scores
        
        if self.use_gcn:
            scores = self._gcn_inference(graph)
        else:
            scores = self._heuristic_scoring(graph, ball_pos)
        
        # EMA smooth the scores
        smoothed = {}
        for key in scores:
            smoothed[key] = (1 - self._alpha) * self._prev_scores.get(key, 50) + self._alpha * scores[key]
        
        self._prev_scores = smoothed
        return smoothed
    
    def _gcn_inference(self, graph: Dict) -> Dict[str, float]:
        """Run the GCN model on the graph."""
        x = torch.tensor(graph['node_features'], dtype=torch.float32)
        
        if graph['edge_index'].shape[1] == 0:
            # No edges — fallback to heuristic
            return self._heuristic_scoring(graph, None)
        
        edge_index = torch.tensor(graph['edge_index'], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index)
        
        with torch.no_grad():
            out = self.model(data)
        
        return {
            "defensive_shape": float(out[0]),
            "pressing": float(out[1]),
            "passing_lanes": float(out[2]),
        }
    
    def _heuristic_scoring(self, graph: Dict, ball_pos: Optional[Tuple]) -> Dict[str, float]:
        """
        Heuristic-based tactical scoring.
        These mirror what a trained GCN would learn from spatial patterns.
        """
        positions = graph['positions']
        teams = graph['team_labels']
        features = graph['node_features']
        
        if ball_pos is None:
            ball_pos = (640, 360)
        
        # Split by team
        home_pos = [p for p, t in zip(positions, teams) if t == "home"]
        away_pos = [p for p, t in zip(positions, teams) if t == "away"]
        
        # ---- Defensive Shape (0-100) ----
        # Measures how evenly spread the defending team is
        # Low variance in y-positions = well-organized defensive line
        def_shape = 50
        for team_pos in [home_pos, away_pos]:
            if len(team_pos) >= 3:
                ys = [p[1] for p in team_pos]
                y_std = np.std(ys)
                # Lower std = better shape. Map 0-150px std to 100-0 score
                shape_score = max(0, min(100, 100 - (y_std / 1.5)))
                def_shape = max(def_shape, shape_score)
        
        # ---- Pressing Intensity (0-100) ----
        # Measures how close players are to the ball
        pressing = 50
        if ball_pos:
            distances_to_ball = []
            for p in positions:
                d = ((p[0] - ball_pos[0])**2 + (p[1] - ball_pos[1])**2) ** 0.5
                distances_to_ball.append(d)
            
            # Count players within 150px of ball
            close_players = sum(1 for d in distances_to_ball if d < 150)
            # More close players = higher pressing score
            pressing = min(100, close_players * 20)
        
        # ---- Passing Lane Quality (0-100) ----
        # Measures how many teammates are in "open" positions
        # (not closely marked by an opponent)
        passing = 50
        if home_pos and away_pos:
            open_players = 0
            # For the team with the ball
            ball_team_pos = home_pos  # default
            opp_pos = away_pos
            
            for bp in ball_team_pos:
                min_opp_dist = min(
                    ((bp[0] - op[0])**2 + (bp[1] - op[1])**2) ** 0.5
                    for op in opp_pos
                ) if opp_pos else 999
                
                if min_opp_dist > 100:  # Player has >100px space
                    open_players += 1
            
            passing = min(100, open_players * 25)
        
        return {
            "defensive_shape": def_shape,
            "pressing": pressing,
            "passing_lanes": passing,
        }
