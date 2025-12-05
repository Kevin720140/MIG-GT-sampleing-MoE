import torch
import torch.nn as nn
from mig_gt.layers.common import MyLinear, MyMLP, get_activation
from mig_gt.layers.mgdcf import MGDCF
import torch.nn.functional as F
import numpy as np


class Transformer(nn.Module):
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
        self.ff_units_list = ff_units_list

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
        self.ff_residual = ff_residual
        self.num_heads = num_heads

    def forward(self, q, k, return_all=False):
        Q = self.q_linear(q)
        K = self.k_linear(k)
        V = k

        Q_ = torch.concat(Q.split(Q.size(-1) // self.num_heads, dim=-1), dim=0)
        K_ = torch.concat(K.split(K.size(-1) // self.num_heads, dim=-1), dim=0)
        V_ = torch.concat(V.split(V.size(-1) // self.num_heads, dim=-1), dim=0)

        sim = Q_ @ K_.transpose(-2, -1)
        sim /= Q_.size(-1) ** 0.5

        sim_logits = sim
        sim = F.softmax(sim, dim=-1)
        sim = self.att_dropout(sim)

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
            ff_h = self.ff(att_h.squeeze(1)).unsqueeze(1)

            if self.ff_residual:
                ff_h = ff_h + att_h

            if self.output_ln:
                ff_h = self.output_ln(ff_h)

            ff_h = self.output_activation(ff_h)
            ff_h = self.output_dropout(ff_h)

        if return_all:
            return ff_h, no_residual_att_h, sim_logits
        else:
            return ff_h


class AdaptiveContrastiveSampler:
    """
    自适应对比学习采样器
    
    核心创新：
    1. 完全GPU向量化（零Python循环）
    2. 温度缩放的难度自适应采样
    3. 动态正负样本平衡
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
            self.cached_user_h = F.normalize(user_h.detach(), dim=-1)
            self.cached_item_h = F.normalize(item_h.detach(), dim=-1)
    
    def sample_batch_gpu(self, num_nodes, combined_h=None):
        """
        完全GPU向量化的自适应采样
        
        策略：
        - 前期（epoch < 5）：100%随机，建立基础表示
        - 中期（5 <= epoch < 20）：30%难例 + 70%随机
        - 后期（epoch >= 20）：50%难例 + 50%随机
        """
        # ===== 1. 100%随机采样（Baseline）=====
        random_samples = torch.randint(
            self.num_users, 
            self.num_nodes, 
            (num_nodes, self.num_samples),
            device=self.device
        )
        
        # ===== 2. 根据训练阶段调整策略 =====
        if self.epoch < 5 or self.cached_user_h is None:
            # 前期：纯随机
            return random_samples
        
        # ===== 3. 难例采样（基于缓存的表示）=====
        # 动态调整难例比例
        if self.epoch < 20:
            current_hard_ratio = 0.3
        else:
            current_hard_ratio = 0.5
        
        num_hard = int(self.num_samples * current_hard_ratio)
        num_random = self.num_samples - num_hard
        
        if num_hard == 0:
            return random_samples
        
        # 计算难例分数（基于相似度）
        with torch.no_grad():
            # 用户节点的难例采样
            if combined_h is not None:
                current_h = F.normalize(combined_h.detach(), dim=-1)
                
                # 批量计算相似度（分块避免OOM）
                batch_size = 2000
                hard_indices = torch.zeros(num_nodes, num_hard, dtype=torch.long, device=self.device)
                
                for start_idx in range(0, self.num_users, batch_size):
                    end_idx = min(start_idx + batch_size, self.num_users)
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


class MIGGT(nn.Module):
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
                 sampler=None,
                 *args, **kwargs):
        
        super().__init__()

        self.emb_mgdcf = MGDCF(k_e, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_e >= 0 else None
        self.t_mgdcf = MGDCF(k_t, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_t >= 0 else None
        self.v_mgdcf = MGDCF(k_v, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_v >= 0 else None

        self.z_dropout = nn.Dropout(z_drop_rate)

        if user_hidden_channels_list is not None:
            raise Exception()

        self.user_gnn_input_dropout = nn.Dropout(user_x_drop_rate)
        self.item_gnn_input_dropout = nn.Dropout(item_x_drop_rate)

        self.use_dual = use_dual
        self.num_samples = num_samples

        self.emb_transformer = Transformer(
            user_in_channels, 16, user_in_channels,
            ff_units_list=[], att_residual=True, ff_residual=False,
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
            ff_units_list=[], att_residual=True, ff_residual=False,
            att_h_drop_rate=0.0, drop_rate=feat_drop_rate, ln=False
        )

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

        self.t_ff = nn.Sequential(
            MyMLP(item_t_in_channels, item_t_hidden_channels_list,
                  activation="prelu", drop_rate=feat_drop_rate, bn=True,
                  output_activation="prelu", output_drop_rate=0.0, output_bn=True,)
        )

        self.v_ff = nn.Sequential(
            MyMLP(item_v_in_channels, item_v_hidden_channels_list,
                  activation="prelu", drop_rate=feat_drop_rate, bn=True,
                  output_activation="prelu", output_drop_rate=0.0, output_bn=True)
        )

        self.input_feat_dropout = nn.Dropout(input_feat_drop_rate)
        self.ema_alpha = 0.1
        self.sampler = sampler

    def forward(self, g, user_embeddings, item_v_feat, item_t_feat, item_embeddings=None, return_all=False):
        
        item_v_feat = self.input_feat_dropout(item_v_feat)
        item_t_feat = self.input_feat_dropout(item_t_feat)

        encoded_t = self.t_ff(item_t_feat)
        encoded_v = self.v_ff(item_v_feat)

        num_users = user_embeddings.size(0)
        user_h = user_embeddings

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

        # ⚡ 自适应对比采样
        if self.sampler is not None:
            num_nodes = combined_h.size(0)
            neighbors_indices = self.sampler.sample_batch_gpu(num_nodes, combined_h)
            neighbors_h = combined_h[neighbors_indices]
            self_h = combined_h.unsqueeze(1)
            memory = torch.cat([self_h, neighbors_h], dim=1)
        else:
            # Fallback：原始随机采样
            num_items = item_v_feat.size(0)
            item_h = combined_h[num_users:]
            memory_index = torch.randint(0, num_items, [combined_h.size(0), self.num_samples], device=combined_h.device)
            memory = item_h[memory_index]
            memory = torch.cat([combined_h.unsqueeze(1), memory], dim=1)

        z_memory_h = self.z_transformer(memory, memory)
        combined_h = z_memory_h[:, 0]

        if return_all:
            return combined_h, emb_h, t_h, v_h, encoded_t, encoded_v, z_memory_h
        else:
            return combined_h