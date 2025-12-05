# coding: utf-8
"""
MIG-GT 改进版本
整合了两项改进：
1. 自适应对比采样器 (Adaptive Contrastive Sampler)
2. MoE图卷积层 (Mixture of Experts MGDCF)
"""

import os
import json
import sys
import argparse
import time
import torch
import torch.nn. functional as F
import numpy as np
import dgl
import shortuuid
from dataclasses import asdict

from mig_gt.configs. default_config import add_arguments_by_config_class, combine_args_into_config
from mig_gt.configs.mm_mgdcf_default_config import MMMGDCFConfig
from mig_gt.configs.masked_mm_mgdcf_default_config import load_masked_mm_mgdcf_default_config
from mig_gt.layers.mirf_gt import MIGGT, AdaptiveContrastiveSampler
from mig_gt.utils.random_utils import reset_seed
from mig_gt.layers.mm_mgdcf import MMMGDCF
from mig_gt.layers.sign import random_project, sign_pre_compute
from mig_gt.losses import compute_info_bpr_loss, compute_l2_loss
from mig_gt.utils.data_loader_utils import create_tensors_dataloader
from mig_gt.evaluation.ranking import evaluate_mean_global_metrics
from mig_gt.layers.mgdcf import MGDCF
from mig_gt.load_data import load_data


# ==================== 参数解析 ====================
parser = argparse.ArgumentParser()

# 基础参数
parser.add_argument('--dataset', type=str, default='baby', help='name of datasets')
parser.add_argument('--method', type=str, default='mig_gt', help='mig or mig_gt')
parser. add_argument('--result_dir', type=str, default='results', help='directory to save results')
parser.add_argument('--seed', type=int, default=1, help='random seed')
parser.add_argument('--gpu', type=str, default='0', help='GPU device id')

# ===== 新增：自适应对比采样器参数 =====
parser.add_argument('--use_adaptive_sampler', type=int, default=1, 
                    help='Whether to use adaptive contrastive sampler (1=yes, 0=no)')
parser.add_argument('--temperature', type=float, default=0.07, 
                    help='Temperature for contrastive sampling')
parser.add_argument('--hard_ratio', type=float, default=0.3, 
                    help='Ratio of hard negative samples')

# ===== 新增：MoE参数 =====
parser.add_argument('--emb_num_experts', type=int, default=1, 
                    help='Number of experts for embedding channel (1=no MoE)')
parser.add_argument('--t_num_experts', type=int, default=4, 
                    help='Number of experts for text modality')
parser.add_argument('--v_num_experts', type=int, default=4, 
                    help='Number of experts for vision modality')
parser.add_argument('--moe_top_k', type=int, default=1, 
                    help='Top-K experts to activate')
parser.add_argument('--moe_gate_hidden_dim', type=int, default=64, 
                    help='Hidden dimension of gate network')

# 从配置类添加参数
config_class = MMMGDCFConfig
parser = add_arguments_by_config_class(parser, config_class)
args = parser.parse_args()

# 加载数据集默认配置并合并命令行参数
config = load_masked_mm_mgdcf_default_config(args. dataset)
config = combine_args_into_config(config, args)

print("\n" + "="*60)
print("Configuration")
print("="*60)
print(config)

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

# 设置随机种子
reset_seed(args. seed)

embedding_size = config.embedding_size
device = "cuda"


# ==================== 加载数据 ====================
print("\n" + "="*60)
print("Loading Data")
print("="*60)

train_user_item_edges, valid_user_item_edges, test_user_item_edges, \
train_user_items_dict, train_mask_user_items_dict, \
valid_user_items_dict, valid_mask_user_items_dict, \
test_user_items_dict, test_mask_user_items_dict, \
num_users, num_items, v_feat, t_feat = load_data(args.dataset)

print(f"Number of users: {num_users}")
print(f"Number of items: {num_items}")
print(f"Number of training edges: {len(train_user_item_edges)}")
print(f"Vision feature shape: {v_feat.shape}")
print(f"Text feature shape: {t_feat.shape}")

start_time = time.time()
run_id = shortuuid.uuid()
result_dir = args.result_dir

if not os.path.exists(result_dir):
    os.makedirs(result_dir)

result_path = os.path.join(result_dir, "{}. json".format(run_id))
tmp_result_path = os.path.join(result_dir, "{}. json. tmp".format(run_id))

# 随机投影（如果配置启用）
if config.use_rp:
    v_feat = random_project(v_feat, t_feat. size(-1))


# ==================== 构建图 ====================
print("\n" + "="*60)
print("Building Graph")
print("="*60)

num_train_user_item_edges = len(train_user_item_edges)
g = MGDCF. build_sorted_homo_graph(train_user_item_edges, num_users=num_users, num_items=num_items). to(device)
assert g.num_edges() == num_train_user_item_edges * 2 + num_users + num_items

num_nodes = g.num_nodes()
degs = g.in_degrees(). to(device)

print(f"Graph nodes: {num_nodes}")
print(f"Graph edges: {g.num_edges()}")

v_feat = v_feat.to(device)
t_feat = t_feat.to(device)


# ==================== 初始化嵌入 ====================
user_embeddings = np.random.randn(num_users, embedding_size) / np.sqrt(embedding_size)
user_embeddings = torch.tensor(user_embeddings, dtype=torch.float32, requires_grad=True, device=device)

item_embeddings = np.random.randn(num_items, embedding_size) / np.sqrt(embedding_size)
item_embeddings = torch.tensor(item_embeddings, dtype=torch.float32, requires_grad=True, device=device)


# ==================== 初始化自适应采样器 ====================
sampler = None
if args.use_adaptive_sampler and args.method == "mig_gt":
    print("\n" + "="*60)
    print("Initializing Adaptive Contrastive Sampler")
    print("="*60)
    
    sampler = AdaptiveContrastiveSampler(
        num_users=num_users,
        num_items=num_items,
        num_samples=config.num_samples,
        device=device,
        temperature=args.temperature,
        hard_ratio=args.hard_ratio
    )
    print("Adaptive Sampler initialized successfully!")


# ==================== 构建模型 ====================
print("\n" + "="*60)
print("Building Model")
print("="*60)

method = args.method

if method == "mig":
    print("Using MIG (without Global Transformer)")
    model = MMMGDCF(
        k_e=config.k_e,
        k_t=config.k_t,
        k_v=config.k_v,
        alpha=config.alpha,
        beta=config.beta,
        input_feat_drop_rate=config.input_feat_drop_rate,
        feat_drop_rate=config.feat_drop_rate,
        user_x_drop_rate=config.user_x_drop_rate,
        item_x_drop_rate=config.item_x_drop_rate,
        edge_drop_rate=config.edge_drop_rate,
        z_drop_rate=config.z_drop_rate,
        item_v_in_channels=v_feat.size(-1),
        item_v_hidden_channels_list=[config.feat_hidden_units, embedding_size],
        item_t_in_channels=t_feat.size(-1),
        item_t_hidden_channels_list=[config.feat_hidden_units, embedding_size],
        bn=config.bn,
    ). to(device)

elif method == "mig_gt":
    print("Using MIG-GT (with Global Transformer)")
    print(f"  - Adaptive Sampler: {'Enabled' if sampler else 'Disabled'}")
    print(f"  - MoE Experts: emb={args.emb_num_experts}, text={args.t_num_experts}, vision={args.v_num_experts}")
    print(f"  - MoE Top-K: {args.moe_top_k}")
    
    model = MIGGT(
        # 原有参数
        k_e=config.k_e,
        k_t=config.k_t,
        k_v=config.k_v,
        alpha=config.alpha,
        beta=config.beta,
        input_feat_drop_rate=config.input_feat_drop_rate,
        feat_drop_rate=config.feat_drop_rate,
        user_x_drop_rate=config.user_x_drop_rate,
        item_x_drop_rate=config.item_x_drop_rate,
        edge_drop_rate=config.edge_drop_rate,
        z_drop_rate=config.z_drop_rate,
        user_in_channels=config.embedding_size,
        item_v_in_channels=v_feat.size(-1),
        item_v_hidden_channels_list=[config.feat_hidden_units, embedding_size],
        item_t_in_channels=t_feat.size(-1),
        item_t_hidden_channels_list=[config.feat_hidden_units, embedding_size],
        bn=config.bn,
        num_clusters=config.num_clusters,
        num_samples=config.num_samples,
        
        # 自适应采样器（改进1）
        sampler=sampler,
        
        # MoE参数（改进2）
        emb_num_experts=args.emb_num_experts,
        t_num_experts=args. t_num_experts,
        v_num_experts=args. v_num_experts,
        moe_top_k=args.moe_top_k,
        moe_gate_hidden_dim=args.moe_gate_hidden_dim,
    ).to(device)

# 打印模型参数量
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p. numel() for p in model. parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")


# ==================== 前向传播封装 ====================
def forward(g, return_all=False):
    if return_all:
        virtual_h, emb_h, t_h, v_h, encoded_t, encoded_v, z_memory_h = model(
            g, user_embeddings, v_feat, t_feat,
            item_embeddings=item_embeddings if config.use_item_emb else None,
            return_all=return_all
        )
    else:
        virtual_h = model(
            g, user_embeddings, v_feat, t_feat,
            item_embeddings=item_embeddings if config.use_item_emb else None,
            return_all=return_all
        )

    user_h = virtual_h[:num_users]
    item_h = virtual_h[num_users:]

    if return_all:
        user_emb_h = emb_h[:num_users]
        item_emb_h = emb_h[num_users:]

        user_t_h = t_h[:num_users]
        item_t_h = t_h[num_users:]

        if v_h is not None:
            user_v_h = v_h[:num_users]
            item_v_h = v_h[num_users:]
        else:
            user_v_h = None
            item_v_h = None

        return user_h, item_h, user_emb_h, item_emb_h, user_t_h, item_t_h, user_v_h, item_v_h, encoded_t, encoded_v, z_memory_h
    else:
        return user_h, item_h


# ==================== 评估函数 ====================
def evaluate(user_items_dict, mask_user_items_dict):
    model.eval()
    user_h, item_h = forward(g)
    user_h = user_h.detach().cpu().numpy()
    item_h = item_h. detach().cpu().numpy()

    mean_results_dict = evaluate_mean_global_metrics(
        user_items_dict, mask_user_items_dict,
        user_h, item_h, k_list=[10, 20], metrics=["precision", "recall", "ndcg"]
    )
    return mean_results_dict


# ==================== 学习率衰减 ====================
def update_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        new_lr = param_group['lr'] * config.lr_decay
        if new_lr >= config.lr_decay_min:
            param_group['lr'] = new_lr


# ==================== 训练准备 ====================
train_edges_data_loader = create_tensors_dataloader(
    torch.arange(len(train_user_item_edges)),
    torch.tensor(train_user_item_edges),
    batch_size=config.batch_size,
    shuffle=True
)

optimizer = torch.optim.Adam(
    [user_embeddings, item_embeddings] + list(model.parameters()),
    lr=config.lr
)

early_stop_metric = "recall@20"
best_valid_score = 0.0
early_stop_valid_results_dict = None
early_stop_test_results_dict = None
best_epoch = None

combined_config_dict = vars(args)
for k, v in asdict(config). items():
    combined_config_dict[k] = v

patience_count = 0
total_train_time = 0.0

run_log_dir = "run_logs"
if not os. path.exists(run_log_dir):
    os.makedirs(run_log_dir)
run_log_fname = "{}. json".format(args.dataset)
run_log_fpath = os.path.join(run_log_dir, run_log_fname)


# ==================== 训练循环 ====================
print("\n" + "="*60)
print("Starting Training")
print("="*60 + "\n")

for epoch in range(1, config.num_epochs + 1):
    epoch_start_time = time.time()

    # 更新采样器epoch计数
    if sampler is not None:
        sampler.epoch = epoch

    # 训练一个epoch
    for step, (batch_edge_indices, batch_edges) in enumerate(train_edges_data_loader):
        model.train()

        with g.local_scope():
            new_g = g

            if method == "mig":
                user_h, item_h = forward(new_g)
            else:
                user_h, item_h, user_emb_h, item_emb_h, user_t_h, item_t_h, \
                user_v_h, item_v_h, encoded_t, encoded_v, z_memory_h = forward(new_g, return_all=True)

            # BPR Loss
            mf_losses = compute_info_bpr_loss(
                user_h, item_h, batch_edges,
                num_negs=config.num_negs,
                reduction="none"
            )

            l2_loss = compute_l2_loss([user_h, item_h])
            loss = mf_losses. sum() + l2_loss * config.l2_coef

            # Unsmooth Loss (TUR Loss) - 仅用于 mig_gt
            if method != "mig":
                pos_user_h = user_h[batch_edges[:, 0]]
                pos_z_memory_h = z_memory_h[batch_edges[:, 1] + num_users]
                unsmooth_logits = (pos_user_h. unsqueeze(1) @ pos_z_memory_h. permute(0, 2, 1)).squeeze(1)
                unsmooth_loss = F.cross_entropy(
                    unsmooth_logits,
                    torch.zeros([batch_edges.size(0)], dtype=torch.long, device=device),
                    reduction="none"
                ). sum()
                loss = loss + unsmooth_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # 每个epoch结束后更新采样器缓存
    if sampler is not None and epoch % 2 == 0:
        with torch.no_grad():
            model.eval()
            user_h, item_h = forward(g)
            sampler.update_cache(user_h, item_h)

    update_learning_rate(optimizer)

    epoch_end_time = time.time()
    total_train_time += epoch_end_time - epoch_start_time

    print("epoch = {}\tloss = {:.4f}\tmf_loss = {:.4f}\tl2_loss = {:.4f}\t"
          "updated_lr = {:.6f}\tepoch_time = {:.2f}s\tpcount = {}".format(
          epoch, loss.item(), mf_losses.mean().item(), l2_loss. item(),
          optimizer.param_groups[0]['lr'], epoch_end_time - epoch_start_time, patience_count))

    # 验证与早停
    if epoch % config.validation_freq == 0:
        print("\n" + "-"*40)
        print("Evaluation at epoch {} ...... ".format(epoch))

        valid_results_dict = evaluate(valid_user_items_dict, valid_mask_user_items_dict)
        print("valid_results_dict = ", valid_results_dict)

        current_score = valid_results_dict[early_stop_metric]
        if current_score > best_valid_score:
            test_results_dict = evaluate(test_user_items_dict, test_mask_user_items_dict)
            print("test_results_dict = ", test_results_dict)

            best_valid_score = current_score
            best_epoch = epoch
            early_stop_valid_results_dict = valid_results_dict
            early_stop_test_results_dict = test_results_dict

            print(">>> Updated best results!")
            patience_count = 0
        else:
            print(">>> No improvement.  Best test results: ", early_stop_test_results_dict)
            patience_count += config.validation_freq

            if patience_count >= config.patience:
                print("\n*** Early stopping at epoch {} ***".format(epoch))
                break
        
        print("-"*40 + "\n")


# ==================== 训练结束 ====================
print("\n" + "="*60)
print("Training Completed!")
print("="*60)
print(f"Best Epoch: {best_epoch}")
print(f"Best Valid {early_stop_metric}: {best_valid_score:.4f}")
print(f"Final Test Results: {early_stop_test_results_dict}")
print(f"Total Training Time: {total_train_time:.2f}s")
print("="*60)


# ==================== 保存结果 ====================
final_results = {
    "run_id": run_id,
    "dataset": args.dataset,
    "method": args.method,
    "seed": args.seed,
    
    # 改进配置
    "use_adaptive_sampler": args.use_adaptive_sampler,
    "temperature": args.temperature,
    "hard_ratio": args.hard_ratio,
    "emb_num_experts": args. emb_num_experts,
    "t_num_experts": args.t_num_experts,
    "v_num_experts": args.v_num_experts,
    "moe_top_k": args.moe_top_k,
    
    # 结果
    "best_epoch": best_epoch,
    "best_valid_score": best_valid_score,
    "valid_results": early_stop_valid_results_dict,
    "test_results": early_stop_test_results_dict,
    "total_train_time": total_train_time,
    
    # 完整配置
    "config": combined_config_dict,
}

with open(result_path, 'w') as f:
    json.dump(final_results, f, indent=2)

print(f"\nResults saved to: {result_path}")