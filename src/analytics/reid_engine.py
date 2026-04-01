"""
xG Vision - Re-Identification (Re-ID) Engine
============================================

Deep Neural Embedding extractor for player re-identification.
Uses MobileNetV3-Small for lightweight real-time inference.
"""

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
import numpy as np
import cv2
from typing import Optional


class ReIDFeatureExtractor:
    """
    Extracts high-dimensional embeddings from player image crops.
    
    Attributes:
        device (torch.device): Inference device (CPU/GPU).
        model (nn.Module): MobileNetV3 backbone for feature extraction.
        transform (T.Compose): Preprocessing pipeline.
    """
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize the Re-ID engine.
        
        Args:
            device: 'cuda' or 'cpu'. Auto-detected if None.
        """
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        
        # Load pre-trained MobileNetV3-Small
        weights = MobileNet_V3_Small_Weights.DEFAULT
        self.model = mobilenet_v3_small(weights=weights)
        
        # We only need the features, so we remove the classifier head
        # and use Global Average Pooling (done by the model naturally in the backbone)
        self.model.classifier = nn.Identity()
        self.model.to(self.device)
        self.model.eval()
        
        # Standard ImageNet normalization and resize for MobileNet
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
    @torch.no_grad()
    def extract(self, crop: np.ndarray) -> np.ndarray:
        """
        Extract a normalized feature embedding from an image crop.
        
        Args:
            crop: BGR image crop of a player.
            
        Returns:
            np.ndarray: L2-normalized 576-dimensional embedding.
        """
        if crop is None or crop.size == 0:
            return np.zeros(576, dtype=np.float32)
            
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        
        # Preprocess and add batch dimension
        tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        
        # Extract features
        embedding = self.model(tensor).squeeze().cpu().numpy()
        
        # L2-normalization for robust cosine similarity
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
            
        return embedding

    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            emb1: Feature vector 1.
            emb2: Feature vector 2.
            
        Returns:
            float: Similarity score in range [-1, 1] (usually [0, 1] for these features).
        """
        return float(np.dot(emb1, emb2))
