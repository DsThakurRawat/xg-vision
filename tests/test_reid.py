"""
Tests for Re-ID Feature Extraction and Similarity.
"""

import numpy as np
import pytest
from src.analytics.reid_engine import ReIDFeatureExtractor
from src.config import settings


def test_reid_extractor_initialization():
    """Verify that the Re-ID engine initializes without error."""
    extractor = ReIDFeatureExtractor(device="cpu")
    assert extractor.model is not None


def test_reid_embedding_normalization():
    """Verify that embeddings are L2-normalized."""
    extractor = ReIDFeatureExtractor(device="cpu")
    # Create a random 'image' (3 channels, 100x100)
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    emb = extractor.extract(img)
    
    # Check shape
    assert emb.shape == (576,)
    
    # Check L2-norm is approx 1.0
    norm = np.linalg.norm(emb)
    assert pytest.approx(norm, rel=1e-5) == 1.0


def test_reid_similarity_closeness():
    """Verify that similar images yield high similarity scores."""
    extractor = ReIDFeatureExtractor(device="cpu")
    
    # Create two slightly different random images
    img1 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    img2 = img1.copy()
    # Add some noise to img2
    img2[10:20, 10:20] = 0
    
    emb1 = extractor.extract(img1)
    emb2 = extractor.extract(img2)
    
    sim = extractor.compute_similarity(emb1, emb2)
    assert sim > 0.85  # Should be very similar


def test_reid_similarity_difference():
    """Verify that different images yield lower similarity scores."""
    extractor = ReIDFeatureExtractor(device="cpu")
    
    # Create two very different images (e.g., all 0s vs all 255s)
    # Actually, random images are better for this test
    img1 = np.zeros((100, 100, 3), dtype=np.uint8)
    img2 = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    emb1 = extractor.extract(img1)
    emb2 = extractor.extract(img2)
    
    sim = extractor.compute_similarity(emb1, emb2)
    assert sim < 0.90  # They shouldn't be identical
