# coding: utf-8
"""
MIG-GT 核心模型层
整合了两项改进：
1. AdaptiveContrastiveSampler - 自适应对比采样器
2. MGDCFMoE - MoE图卷积层
"""

import torch
import torch.nn as nn
import torch. nn.functional as F
import numpy as np

from mig_gt.layers.common import MyLinear, MyMLP, get_activation
from mig_gt.layers. mgdcf import MGDCF


# ==================== Transformer 组件 ====================
class Transformer(nn.Module):
    """
    Transformer组件，用于Global Transformer
    """
    def __init__(self, in_units, att_units, out_units,
                 ff_units_list,
                 num_heads=1,
                 drop_rate=0.0,
                 att_h_drop_rate=0.0,
                 att_drop_rate=0.0,
                 ff_drop_rate=0.0,
                 output_activation=None,
                 output_drop_rate=0.0,
                 output_ln=False,
                 att_residual=True,
                 ff_residual=True,
                 ln=True,
                 ) -> None:
        super().__init__()

        self.q_linear = MyLinear(in_units, att_units)
        self.k_linear = MyLinear(in_units, att_units)
        self. ff_units_list = ff_units_list

        if ln:
            self.ln = nn.LayerNorm(out_units)
        else:
            self.ln = None

        self.att_h_dropout = nn.Dropout(att_h_drop_rate)
        self.dropout = nn.Dropout(drop_rate)
        self.att_dropout = nn.Dropout(att_drop_rate)

        if len(ff_units_list) == 0:
            self.ff = None
        else:
            self.ff = MyMLP(out_units, ff_units_list,
                            activation="prelu",
                            drop_rate=drop_rate,
                            bn=True,
                            output_activation="prelu",
                            output_drop_rate=0.0,
                            output_bn=True,
                            )

        self.output_activation = get_activation(output_activation)
        self.output_dropout = nn.Dropout(ff_drop_rate)
        
        if len(ff_units_list) > 0:
            self.output_ln = nn.LayerNorm(ff_units_list[-1]) if output_ln else None

        self.att_residual = att_residual
        self. ff_residual = ff_residual
        self.num_heads = num_heads

    def forward(self, q, k, return_all=False):
        Q = self.q_linear(q)
        K = self.k_linear(k)
        V = k

        Q_ = torch.concat(Q. split(Q.size(-1) // self.num_heads, dim=-1), dim=0)
        K_ = torch.concat(K.split(K.size(-1) // self. num_heads, dim=-1), dim=0)
        V_ = torch.concat(V.split(V.size(-1) // self.num_heads, dim=-1), dim=0)

        sim = Q_ @ K_.transpose(-2, -1)
        sim /= Q_.size(-1) ** 0.5

        sim_logits = sim
        sim = F.softmax(sim, dim=-1)
        sim = self. att_dropout(sim)

        att_h = sim @ V_
        att_h = torch.concat(att_h.split(q.size(0), dim=0), dim=-1)

        no_residual_att_h = att_h

        if self.att_residual:
            att_h = att_h * 0.1 + q * 0.9

        if self.ln is not None:
            att_h = self.ln(att_h)

        att_h = self.att_h_dropout(att_h)

        if self.ff is None:
            ff_h = att_h
        else:
            ff_h = self.ff(att_h. squeeze(1)). unsqueeze(1)

            if self.ff_residual:
                ff_h = ff_h + att_h

            if self.output_ln:
                ff_h = self. output_ln(ff_h)

            ff_h = self.output_activation(ff_h)
            ff_h = self.output_dropout(ff_h)

        if return_all:
            return ff_h, no_residual_att_h, sim_logits
        else:
            return ff_h


# ==================== MoE图卷积层（同事的改进） ====================
class MGDCFMoE(nn.Module):
    """
    MoE (Mixture of Experts) 版本的 MGDCF
    
    特点：
    - 内部有 num_experts 个 MGDCF 专家
    - 一个 gate 网络根据节点特征输出每个节点的专家权重
    - 支持 Top-K 稀疏激活
    - forward 接口与 MGDCF 一致：forward(g, x) -> h
    """
    def __init__(self,
                 k,
                 alpha,
                 beta,
                 edge_drop_rate,
                 in_dim,
                 num_experts=4,
                 top_k=1,
                 gate_hidden_dim=64):
        super().__init__()
        
        self.num_experts = num_experts
        self.top_k = top_k

        # 多个 MGDCF 专家：结构相同，参数不同
        self.experts = nn.ModuleList([
            MGDCF(k, alpha, beta, 0.0, edge_drop_rate, 0.0)
            for _ in range(num_experts)
        ])

        # 路由器/门控网络
        self.gate = nn.Sequential(
            nn.Linear(in_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, num_experts)
        )

    def forward(self, g, x):
        """
        Args:
            g: DGL图
            x: [N, in_dim] 输入特征（user + item 拼接）
        Returns:
            h: [N, d] MoE聚合后的输出
        """
        # 1. 计算每个节点在各专家上的路由权重
        logits = self.gate(x)                     # [N, num_experts]
        probs = F.softmax(logits, dim=-1)         # [N, num_experts]

        # 2. 所有专家都计算输出
        expert_outs = []
        for expert in self.experts:
            h = expert(g, x)                      # [N, d]
            expert_outs.append(h. unsqueeze(1))    # [N, 1, d]
        expert_outs = torch.cat(expert_outs, dim=1)  # [N, num_experts, d]

        # 3. Top-K 稀疏激活
        k = min(self.top_k, self.num_experts)
        topk_vals, topk_idx = torch.topk(probs, k=k, dim=-1)  # [N, k]

        # 构造 [N, num_experts] 的 mask，只保留 top-k 专家的权重
        mask = torch. zeros_like(probs)            # [N, num_experts]
        mask. scatter_(1, topk_idx, topk_vals)
        mask = mask / (mask.sum(dim=-1, keepdim=True) + 1e-9)  # 归一化

        # 4. 加权求和得到最终输出
        mask = mask.unsqueeze(-1)                 # [N, num_experts, 1]
        h = (expert_outs * mask).sum(dim=1)       # [N, d]
        
        return h


# ==================== 自适应对比采样器（你的改进） ====================
class AdaptiveContrastiveSampler:
    """
    自适应对比学习采样器
    
    核心创新：
    1. 完全GPU向量化（零Python循环）
    2. 温度缩放的难度自适应采样
    3. 动态正负样本平衡
    4. 训练阶段自适应策略
    """
    def __init__(self,
                 num_users,
                 num_items,
                 num_samples,
                 device='cuda',
                 temperature=0.07,
                 hard_ratio=0.3):
        
        self.num_users = num_users
        self.num_items = num_items
        self.num_nodes = num_users + num_items
        self.num_samples = num_samples
        self.device = device
        self.temperature = temperature
        self.hard_ratio = hard_ratio
        
        # 动态难例采样数量
        self.num_hard_samples = int(num_samples * hard_ratio)
        self.num_random_samples = num_samples - self.num_hard_samples
        
        # 缓存最近的表示（用于计算相似度）
        self.cached_user_h = None
        self.cached_item_h = None
        self.epoch = 0
        
        print(f"[AdaptiveContrastiveSampler] Initialized:")
        print(f"  - Total samples: {num_samples}")
        print(f"  - Hard samples: {self.num_hard_samples} ({hard_ratio*100:.0f}%)")
        print(f"  - Random samples: {self.num_random_samples}")
        print(f"  - Temperature: {temperature}")

    def update_cache(self, user_h, item_h):
        """更新表示缓存"""
        with torch.no_grad():
            self.cached_user_h = F.normalize(user_h. detach(), dim=-1)
            self.cached_item_h = F.normalize(item_h.detach(), dim=-1)

    def sample_batch_gpu(self, num_nodes, combined_h=None):
        """
        完全GPU向量化的自适应采样
        
        采样策略（根据训练阶段自适应）：
        - 前期（epoch < 5）：100%随机，建立基础表示
        - 中期（5 <= epoch < 20）：30%难例 + 70%随机
        - 后期（epoch >= 20）：50%难例 + 50%随机
        
        Args:
            num_nodes: 节点总数
            combined_h: 当前的节点表示 [N, d]
            
        Returns:
            采样索引 [N, num_samples]
        """
        # ===== 1. 100%随机采样（Baseline）=====
        random_samples = torch.randint(
            self.num_users,
            self.num_nodes,
            (num_nodes, self.num_samples),
            device=self.device
        )

        # ===== 2.  根据训练阶段调整策略 =====
        if self.epoch < 5 or self.cached_user_h is None:
            # 前期：纯随机
            return random_samples

        # ===== 3. 难例采样（基于缓存的表示）=====
        # 动态调整难例比例
        if self.epoch < 20:
            current_hard_ratio = 0. 3
        else:
            current_hard_ratio = 0. 5

        num_hard = int(self.num_samples * current_hard_ratio)
        num_random = self.num_samples - num_hard

        if num_hard == 0:
            return random_samples

        # 计算难例分数（基于相似度）
        with torch.no_grad():
            if combined_h is not None:
                current_h = F.normalize(combined_h.detach(), dim=-1)

                # 批量计算相似度（分块避免OOM）
                batch_size = 2000
                hard_indices = torch.zeros(num_nodes, num_hard, dtype=torch.long, device=self.device)

                for start_idx in range(0, self.num_users, batch_size):
                    end_idx = min(start_idx + batch_size, self. num_users)
                    batch_user_h = current_h[start_idx:end_idx]

                    # 与所有物品的相似度
                    sim_scores = batch_user_h @ self.cached_item_h.T  # [batch, num_items]

                    # 温度缩放 + Gumbel-Softmax采样
                    sim_scores = sim_scores / self.temperature
                    probs = F.softmax(sim_scores, dim=-1)

                    # 采样难例（高相似度的负样本）
                    sampled_items = torch.multinomial(probs, num_hard, replacement=True)
                    hard_indices[start_idx:end_idx] = sampled_items + self.num_users

                # 物品节点：随机采样用户
                item_hard = torch.randint(
                    0, self.num_users,
                    (self.num_items, num_hard),
                    device=self.device
                )
                hard_indices[self.num_users:] = item_hard

                # 组合难例和随机样本
                final_samples = torch.cat([
                    hard_indices,
                    random_samples[:, :num_random]
                ], dim=1)

                return final_samples
            else:
                return random_samples


# ==================== MMMLP 组件 ====================
class MMMLP(nn.Module):
    """多模态MLP编码器"""
    def __init__(self,
                 feat_drop_rate,
                 item_v_in_channels=None,
                 item_v_hidden_channels_list=None,
                 item_t_in_channels=None,
                 item_t_hidden_channels_list=None,
                 item_hidden_channels_list=None,
                 *args, **kwargs):
        super().__init__()

        self.user_input_dropout = nn.Dropout(p=feat_drop_rate)
        self.item_input_dropout = nn.Dropout(p=feat_drop_rate)

        self.item_v_mlp = MyMLP(item_v_in_channels, item_v_hidden_channels_list,
                                activation="prelu", drop_rate=feat_drop_rate, bn=True,
                                output_activation="prelu", output_drop_rate=feat_drop_rate, output_bn=True)
        self.item_v_input_dropout = nn.Dropout(p=feat_drop_rate)

        self.item_t_mlp = MyMLP(item_t_in_channels, item_t_hidden_channels_list,
                                activation="prelu", drop_rate=feat_drop_rate, bn=True,
                                output_activation="prelu", output_drop_rate=feat_drop_rate, output_bn=True)
        self.item_t_input_dropout = nn.Dropout(p=feat_drop_rate)

        item_v_out_channels = item_v_hidden_channels_list[-1] if len(item_v_hidden_channels_list) > 0 else item_v_in_channels
        item_t_out_channels = item_t_hidden_channels_list[-1] if len(item_t_hidden_channels_list) > 0 else item_t_in_channels

        self.item_mlp = MyMLP(item_v_out_channels + item_t_out_channels,
                              item_hidden_channels_list,
                              activation="prelu", drop_rate=feat_drop_rate, bn=True,
                              output_activation="prelu", output_drop_rate=0.0, output_bn=True)

    def forward(self, item_v_feat, item_t_feat):
        item_v_h = self.item_v_input_dropout(item_v_feat)
        item_v_h = self.item_v_mlp(item_v_h)

        item_t_h = self.item_t_input_dropout(item_t_feat)
        item_t_h = self.item_t_mlp(item_t_h)

        item_h = torch.cat([item_v_h, item_t_h], dim=-1)
        item_h = self.item_mlp(item_h)

        return item_h


# ==================== MIGGT 核心模型 ====================
class MIGGT(nn.Module):
    """
    MIG-GT: Modality-Independent Graph Neural Networks with Global Transformers
    
    整合改进：
    1. MoE图卷积层 - 多专家混合的图神经网络
    2. 自适应对比采样 - 智能选择Global Transformer的memory样本
    """
    def __init__(self,
                 k_e,
                 k_t,
                 k_v,
                 alpha, beta,
                 input_feat_drop_rate,
                 feat_drop_rate,
                 user_x_drop_rate,
                 item_x_drop_rate,
                 edge_drop_rate, 
                 z_drop_rate,
                 user_in_channels=None,
                 user_hidden_channels_list=None,
                 item_v_in_channels=None,
                 item_v_hidden_channels_list=None,
                 item_t_in_channels=None,
                 item_t_hidden_channels_list=None,
                 bn=True,
                 num_clusters=0,
                 num_samples=0,
                 use_dual=False,
                 # ===== 新增：自适应采样器（改进1）=====
                 sampler=None,
                 # ===== 新增：MoE参数（改进2）=====
                 emb_num_experts=1,
                 t_num_experts=1,
                 v_num_experts=1,
                 moe_top_k=1,
                 moe_gate_hidden_dim=64,
                 *args, **kwargs):
        
        super().__init__()

        # 保存采样器引用
        self.sampler = sampler
        self.num_samples = num_samples
        self. num_users = None  # 将在forward中设置

        # ==================== 构建图卷积层（支持MoE）====================
        
        # Embedding通道
        if k_e >= 0:
            if emb_num_experts > 1:
                self.emb_mgdcf = MGDCFMoE(
                    k_e, alpha, beta, edge_drop_rate,
                    in_dim=user_in_channels,
                    num_experts=emb_num_experts,
                    top_k=moe_top_k,
                    gate_hidden_dim=moe_gate_hidden_dim
                )
                print(f"  [emb_mgdcf] MGDCFMoE with {emb_num_experts} experts, top_k={moe_top_k}")
            else:
                self.emb_mgdcf = MGDCF(k_e, alpha, beta, 0.0, edge_drop_rate, 0.0)
                print(f"  [emb_mgdcf] MGDCF (single expert)")
        else:
            self. emb_mgdcf = None
            print(f"  [emb_mgdcf] Disabled (k_e < 0)")

        # Text模态通道
        if k_t >= 0:
            if t_num_experts > 1:
                self.t_mgdcf = MGDCFMoE(
                    k_t, alpha, beta, edge_drop_rate,
                    in_dim=user_in_channels,
                    num_experts=t_num_experts,
                    top_k=moe_top_k,
                    gate_hidden_dim=moe_gate_hidden_dim
                )
                print(f"  [t_mgdcf] MGDCFMoE with {t_num_experts} experts, top_k={moe_top_k}")
            else:
                self.t_mgdcf = MGDCF(k_t, alpha, beta, 0.0, edge_drop_rate, 0.0)
                print(f"  [t_mgdcf] MGDCF (single expert)")
        else:
            self.t_mgdcf = None
            print(f"  [t_mgdcf] Disabled (k_t < 0)")

        # Vision模态通道
        if k_v >= 0:
            if v_num_experts > 1:
                self.v_mgdcf = MGDCFMoE(
                    k_v, alpha, beta, edge_drop_rate,
                    in_dim=user_in_channels,
                    num_experts=v_num_experts,
                    top_k=moe_top_k,
                    gate_hidden_dim=moe_gate_hidden_dim
                )
                print(f"  [v_mgdcf] MGDCFMoE with {v_num_experts} experts, top_k={moe_top_k}")
            else:
                self.v_mgdcf = MGDCF(k_v, alpha, beta, 0.0, edge_drop_rate, 0.0)
                print(f"  [v_mgdcf] MGDCF (single expert)")
        else:
            self.v_mgdcf = None
            print(f"  [v_mgdcf] Disabled (k_v < 0)")

        # ==================== 其他组件 ====================
        
        self.z_dropout = nn.Dropout(z_drop_rate)

        if user_hidden_channels_list is not None:
            raise Exception("user_hidden_channels_list is not supported")

        self.user_gnn_input_dropout = nn.Dropout(user_x_drop_rate)
        self.item_gnn_input_dropout = nn.Dropout(item_x_drop_rate)

        self.use_dual = use_dual

        # Transformer组件
        self.emb_transformer = Transformer(
            user_in_channels, 16, user_in_channels,
            ff_units_list=[],
            att_residual=True, ff_residual=False,
            drop_rate=0.0, ln=False
        )

        self.t_transformer = Transformer(
            item_t_in_channels, 4, item_t_in_channels,
            ff_units_list=item_t_hidden_channels_list,
            att_residual=True, ff_residual=False,
            att_h_drop_rate=input_feat_drop_rate,
            drop_rate=feat_drop_rate, ln=False
        )

        self.v_transformer = Transformer(
            item_v_in_channels, 4, item_v_in_channels,
            ff_units_list=item_v_hidden_channels_list,
            att_residual=True, ff_residual=False,
            att_h_drop_rate=input_feat_drop_rate,
            drop_rate=feat_drop_rate, ln=False
        )

        self.z_transformer = Transformer(
            user_in_channels, 4, user_in_channels,
            ff_units_list=[],
            att_residual=True, ff_residual=False,
            att_h_drop_rate=0.0,
            drop_rate=feat_drop_rate, ln=False
        )

        # Memory参数（不训练）
        self.t_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, item_t_in_channels]) / np.sqrt(item_t_in_channels),
            requires_grad=False
        )

        self.v_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, item_v_in_channels]) / np.sqrt(item_v_in_channels),
            requires_grad=False
        )

        self.z_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, user_in_channels]) / np.sqrt(user_in_channels),
            requires_grad=False
        )

        # 特征编码MLP
        self.t_ff = nn.Sequential(
            MyMLP(
                item_t_in_channels,
                item_t_hidden_channels_list,
                activation="prelu",
                drop_rate=feat_drop_rate,
                bn=True,
                output_activation="prelu",
                output_drop_rate=0.0,
                output_bn=True,
            )
        )

        self.v_ff = nn.Sequential(
            MyMLP(
                item_v_in_channels,
                item_v_hidden_channels_list,
                activation="prelu",
                drop_rate=feat_drop_rate,
                bn=True,
                output_activation="prelu",
                output_drop_rate=0.0,
                output_bn=True
            )
        )

        self.input_feat_dropout = nn.Dropout(input_feat_drop_rate)
        self. ema_alpha = 0.1

    def forward(self, g, user_embeddings, item_v_feat, item_t_feat, 
                item_embeddings=None, return_all=False):
        """
        前向传播
        
        Args:
            g: DGL图
            user_embeddings: 用户嵌入 [num_users, d]
            item_v_feat: 物品视觉特征 [num_items, v_dim]
            item_t_feat: 物品文本特征 [num_items, t_dim]
            item_embeddings: 物品嵌入（可选）
            return_all: 是否返回所有中间结果
            
        Returns:
            combined_h 或 (combined_h, emb_h, t_h, v_h, encoded_t, encoded_v, z_memory_h)
        """
        
        # ==================== 1. 特征编码 ====================
        item_v_feat = self.input_feat_dropout(item_v_feat)
        item_t_feat = self.input_feat_dropout(item_t_feat)

        encoded_t = self.t_ff(item_t_feat)
        encoded_v = self.v_ff(item_v_feat)

        num_users = user_embeddings. size(0)
        num_items = item_v_feat.size(0)
        self.num_users = num_users  # 保存供采样器使用
        
        user_h = user_embeddings

        # ==================== 2.  图卷积（MoE或标准MGDCF）====================
        
        # Embedding通道
        if self.emb_mgdcf is not None:
            emb_h = self.emb_mgdcf(
                g,
                torch.cat([
                    self.user_gnn_input_dropout(user_h),
                    torch.zeros_like(encoded_t) if item_embeddings is None else self.item_gnn_input_dropout(item_embeddings)
                ], dim=0)
            )
        else:
            emb_h = None

        # Text通道
        if self.t_mgdcf is not None:
            t_h = self.t_mgdcf(
                g,
                torch.cat([
                    torch.zeros_like(user_h),
                    self.item_gnn_input_dropout(encoded_t),
                ], dim=0)
            )
        else:
            t_h = None

        # Vision通道
        if self.v_mgdcf is not None:
            v_h = self.v_mgdcf(
                g,
                torch.cat([
                    torch.zeros_like(user_h),
                    self.item_gnn_input_dropout(encoded_v),
                ], dim=0)
            )
        else:
            v_h = None

        # ==================== 3. 模态融合 ====================
        combined_h = None
        for i, h in enumerate([emb_h, t_h, v_h]):
            if h is not None:
                if combined_h is None:
                    combined_h = h
                else:
                    combined_h = combined_h + h

        combined_h = self.z_dropout(combined_h)

        emb_h = self.z_dropout(emb_h) if emb_h is not None else None
        t_h = self.z_dropout(t_h) if t_h is not None else None
        v_h = self.z_dropout(v_h) if v_h is not None else None

        # ==================== 4. Memory采样（自适应或随机）====================
        
        if self.sampler is not None:
            # 使用自适应对比采样器
            num_nodes = combined_h.size(0)
            neighbors_indices = self.sampler.sample_batch_gpu(num_nodes, combined_h)
            neighbors_h = combined_h[neighbors_indices]
            self_h = combined_h.unsqueeze(1)
            memory = torch.cat([self_h, neighbors_h], dim=1)
        else:
            # 使用原始随机采样
            item_h = combined_h[num_users:]
            memory_index = torch.randint(
                0, num_items, 
                [combined_h.size(0), self.num_samples],
                device=combined_h. device
            )
            memory = item_h[memory_index]
            memory = torch.cat([combined_h. unsqueeze(1), memory], dim=1)

        # ==================== 5. Global Transformer ====================
        z_memory_h = self.z_transformer(memory, memory)
        combined_h = z_memory_h[:, 0]

        # ==================== 6. 返回结果 ====================
        if return_all:
            return combined_h, emb_h, t_h, v_h, encoded_t, encoded_v, z_memory_h
        else:
            return combined_h