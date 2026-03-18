"""
pG Vision — Posterior Goals Vision
===================================
Next-generation football analytics using Transformer-based object detection
(RT-DETR) and Graph Neural Network tactical analysis.

pG = Posterior Goals — the Bayesian posterior probability of a goal
given all observed visual evidence (defenders, GK, player brilliance,
tactical shape, pressing intensity).

Author: Rishabh Vats
LinkedIn: linkedin.com/in/rishabhvats9
"""

from pG_vision.transformer_tracker import TransformerTracker
from pG_vision.processor import PGVideoProcessor
