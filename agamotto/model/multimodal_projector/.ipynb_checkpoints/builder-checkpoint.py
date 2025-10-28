import torch
import torch.nn as nn
import re
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import os

class MLPExpert(nn.Module):
    """改进的MLP专家 - 添加初始化和normalization"""
    def __init__(self, input_dim, output_dim):
        super().__init__()
            
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),  
            nn.Linear(output_dim, output_dim)
        )  
    
    def forward(self, x):
        return self.mlp(x)

class SimpleMoEProjector(nn.Module):
    """改进的MoE投影器 - 添加多种稳定化技术"""
    def __init__(self, input_dim, output_dim, num_experts=4, top_k=2, aux_loss_weight=0.2, use_balance_loss=True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_weight = aux_loss_weight
        self.use_balance_loss = use_balance_loss
        
        # 创建多个MLP专家
        self.experts = nn.ModuleList([
            MLPExpert(input_dim, output_dim) for _ in range(num_experts)
        ])
        
        # 改进的门控网络
        self.gate = nn.Sequential(
            nn.Linear(input_dim, input_dim // 4),
            nn.GELU(),
            nn.Linear(input_dim // 4, num_experts)
        )
             
        # 用于负载均衡的统计
        self.register_buffer('expert_usage', torch.zeros(num_experts))
        
    def _compute_aux_loss(self, gate_scores, top_k_indices):
        """
        计算MoE的负载均衡损失
        
        Args:
            gate_scores: [B, T, num_experts] - 门控网络的原始分数
            top_k_indices: [B, T, top_k] - 被选中的top-k专家索引
        
        Returns:
            aux_loss: 标量张量，负载均衡损失值
        """
        if not self.use_balance_loss:
            return torch.tensor(0.0, device=gate_scores.device)
        
        batch_size, seq_len, num_experts = gate_scores.shape
        device = gate_scores.device
        
        # 计算每个专家被选择的频率
        gate_probs = F.softmax(gate_scores, dim=-1)  # [B, T, num_experts]
        
        # 计算专家使用频率 (平均门控概率)
        expert_freq = gate_probs.mean(dim=(0, 1))  # [num_experts]
        
        # 计算专家被top-k选中的频率
        expert_usage = torch.zeros(num_experts, device=device)
        for i in range(self.top_k):
            expert_mask = F.one_hot(top_k_indices[:, :, i], num_experts).float()
            expert_usage += expert_mask.mean(dim=(0, 1))
        expert_usage = expert_usage / self.top_k
        
        # 负载均衡损失：鼓励专家使用频率均匀分布
        balance_loss = num_experts * torch.sum(expert_freq * expert_usage)
        
        # 更新专家使用统计（用于监控）
        with torch.no_grad():
            self.expert_usage = 0.9 * self.expert_usage.to(device) + 0.1 * expert_usage
        
        return balance_loss * self.aux_loss_weight

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # 计算门控分数 - 添加温度缩放
        gate_scores = self.gate(x)  # [B, T, num_experts]
        
        # 选择top-k个专家
        top_k_scores, top_k_indices = torch.topk(gate_scores, self.top_k, dim=-1)
        
        # 使用更稳定的softmax
        top_k_weights = F.softmax(top_k_scores, dim=-1)  # [B, T, top_k]
        
        # 计算专家输出
        expert_outputs = []
        for expert in self.experts:
            expert_outputs.append(expert(x))
        
        expert_outputs = torch.stack(expert_outputs, dim=-2)  # [B, T, num_experts, output_dim]
        
        # 初始化输出
        output = torch.zeros(batch_size, seq_len, self.output_dim, 
                           device=x.device, dtype=x.dtype)
        
        # 加权求和
        for i in range(self.top_k):
            expert_idx = top_k_indices[:, :, i]
            weight = top_k_weights[:, :, i]
            
            selected_outputs = torch.gather(
                expert_outputs, 
                dim=2, 
                index=expert_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, self.output_dim)
            ).squeeze(2)
            
            output += selected_outputs * weight.unsqueeze(-1)
        
        # 计算辅助损失

        aux_loss = self._compute_aux_loss(gate_scores, top_k_indices)
        
        return output, aux_loss

class MLPProjector(nn.Module):
    """
    简单的MLP投影器，将输入特征映射到目标维度。
    """
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim)
        )

    def forward(self, x):
        return self.mlp(x)

    
class CrossAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query, context):
        attn_output, _ = self.attn(query=query, key=context, value=context)
        # return attn_output
        return self.norm(query + attn_output)  # residual + norm

class MultiLevelCrossAttentionProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_dim = config.mm_hidden_size
        self.output_dim = config.hidden_size

        self.weights = nn.Parameter(torch.ones(4))  # 可学习融合权重
        self.norm_dino = nn.LayerNorm(self.input_dim *2)
        self.norm_clip = nn.LayerNorm(self.input_dim *2)
        # self.concat_norm = nn.LayerNorm(self.input_dim * 4)  # 拼接后归一化

        self.cross_attn = CrossAttention(hidden_dim=self.input_dim*2, num_heads=16)

        self.projector = SimpleMoEProjector(
            input_dim=self.input_dim*2, 
            output_dim=self.output_dim,
            num_experts=8,  # 可以调整专家数量
            top_k=2        # 可以调整top-k值
        )

    def forward(self, features_1, features_2):
        dino_shallow, clip_shallow = features_1
        dino_deep, clip_deep = features_2

        # 可学习加权
        normed_weights = torch.softmax(self.weights, dim=0)
        # print(f"normed_weights: {normed_weights}")

        dino_shallow = normed_weights[0] * dino_shallow
        clip_shallow = normed_weights[1] * clip_shallow
        dino_deep = normed_weights[2] * dino_deep
        clip_deep = normed_weights[3] * clip_deep
        # 拼接特征
        dino_cat = torch.cat([dino_shallow, dino_deep], dim=-1)  # [B, T, 2D]
        clip_cat = torch.cat([clip_shallow, clip_deep], dim=-1)  # [B, T, 2D]

        dino_norm = self.norm_dino(dino_cat)
        clip_norm = self.norm_clip(clip_cat)

        # Cross Attention
        fused = self.cross_attn(query=clip_norm, context=dino_norm)  # [B, T, 2D]
        # fused = self.cross_attn(query=dino_norm, context=clip_norm)  # [B, T, 2D]
        out = self.projector(fused)  # [B, T, hidden_size]

        return out


    
def build_vision_projector(config, delay_load=False, **kwargs):
    projector_type = getattr(config, 'mm_projector_type', 'linear')

    if projector_type == 'linear':
        return nn.Linear(config.mm_hidden_size, config.hidden_size)

    mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', projector_type)
    if mlp_gelu_match:
        print("projector_type == 'mlp_gelu'")
        mlp_depth = int(mlp_gelu_match.group(1))
        modules = [nn.Linear(config.mm_hidden_size, config.hidden_size)]
        for _ in range(1, mlp_depth):
            modules.append(nn.GELU())
            modules.append(nn.Linear(config.hidden_size, config.hidden_size))
        return nn.Sequential(*modules)

    if projector_type == 'multi_level_weighted':
        print("projector_type == 'MultiLevelWeightedVisionProjector'")
        return MultiLevelCrossAttentionProjector(config)

    raise ValueError(f'Unknown projector type: {projector_type}')

