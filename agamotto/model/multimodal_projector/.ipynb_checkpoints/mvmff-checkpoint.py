import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.attention = nn.MultiheadAttention(dim, num_heads=16)
        self.dropout = nn.Dropout(p=0.1)
        # Added improvements:
        self.norm1 = nn.LayerNorm(dim)  # Pre-norm for attention
        
        
    def forward(self, x1, x2):
        # Pre-normalize inputs
        x1_norm = self.norm1(x1)  
        x2_norm = self.norm1(x2)      
        # Cross-attention fusion of features
        q = self.q_proj(x1_norm)
        k = self.k_proj(x2_norm)
        v = self.v_proj(x2_norm)
        
        attn_output, _ = self.attention(q, k, v)
        attn_output = self.dropout(attn_output)
        # Residual connection with post-normalization
        output = x1 + attn_output
        
        return output

class MVMFF(nn.Module):
    def __init__(self, projection_dim=1024):
        super().__init__()
        
        # Projection layers for CLIP and SigLIP features
        self.projections = nn.ModuleDict()
        self.layer_norms = nn.ModuleDict()
        
        # Create projection and normalization layers for each feature level
        for level in ['low', 'mid', 'high']:
            # CLIP projections (from 1024 to projection_dim)
            self.projections[f'clip_{level}'] = nn.Linear(1024, projection_dim)
            # SigLIP projections (from 1152 to projection_dim)
            self.projections[f'siglip_{level}'] = nn.Linear(1152, projection_dim)
            # Feature normalization
            self.layer_norms[f'{level}_norm'] = nn.LayerNorm(projection_dim)
        
        # Feature fusion attention layers
        self.feature_fusion = nn.ModuleDict({
            'low': CrossAttentionFusion(projection_dim),
            'mid': CrossAttentionFusion(projection_dim),
            'high': CrossAttentionFusion(projection_dim)
        })
        
        # Learnable weights for feature importance
        # self.level_weights = nn.Parameter(torch.ones(3))
        
    def forward(self, features_1, features_2, features_3):
        """
        Args:
            features_1: List of low-level features [clip_features, siglip_features]
            features_2: List of mid-level features [clip_features, siglip_features]
            features_3: List of high-level features [clip_features, siglip_features]
        Returns:
            Tensor: Fused and enhanced features
        """
        processed_features = []
        
        # Process each feature level
        for level, (clip_feat, siglip_feat) in enumerate([
            (features_1[0], features_1[1]),  # Low-level features
            (features_2[0], features_2[1]),  # Mid-level features
            (features_3[0], features_3[1])   # High-level features
        ]):
            level_name = ['low', 'mid', 'high'][level]
            
            # Project features to same dimension
            clip_proj = self.projections[f'clip_{level_name}'](clip_feat)
            siglip_proj = self.projections[f'siglip_{level_name}'](siglip_feat)
            
            # Attention-based fusion
            fused_features = self.feature_fusion[level_name](clip_proj, siglip_proj)
            
            # Normalize features
            normalized_features = self.layer_norms[f'{level_name}_norm'](fused_features)
            
            # Apply learned level weights
            # weighted_features = normalized_features * F.softmax(self.level_weights, dim=0)[level]
            
            processed_features.append(normalized_features)
        
        # Combine all processed features
        final_features = torch.cat(processed_features, dim=-1)
        return final_features