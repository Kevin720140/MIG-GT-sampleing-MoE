#!/bin/bash
# 批量运行 MoE+Sampling 配置，在三个数据集上各执行 5 次

GPU=0
REPEATS=5
DATASETS=("baby" "clothing" "sports")

# 固定参数
METHOD="mig_gt"
USE_ADAPTIVE_SAMPLER=1
TEMPERATURE=0.05
HARD_RATIO=0.4
NUM_SAMPLES=25
NUM_CLUSTERS=8
Z_DROP_RATE=0.3
EDGE_DROP_RATE=0.25
EMB_NUM_EXPERTS=1
T_NUM_EXPERTS=4
V_NUM_EXPERTS=4
MOE_TOP_K=1
MOE_GATE_HIDDEN_DIM=64

for DATASET in "${DATASETS[@]}"; do
    RESULT_DIR="results_moe_sampling/${DATASET}"
    mkdir -p "$RESULT_DIR"

    for SEED in $(seq 1 $REPEATS); do
        echo "========================================"
        echo "Dataset: $DATASET | Seed: $SEED"
        echo "========================================"

        python main.py \
            --dataset "$DATASET" \
            --method "$METHOD" \
            --gpu "$GPU" \
            --seed "$SEED" \
            --result_dir "$RESULT_DIR" \
            --use_adaptive_sampler "$USE_ADAPTIVE_SAMPLER" \
            --temperature "$TEMPERATURE" \
            --hard_ratio "$HARD_RATIO" \
            --num_samples "$NUM_SAMPLES" \
            --num_clusters "$NUM_CLUSTERS" \
            --z_drop_rate "$Z_DROP_RATE" \
            --edge_drop_rate "$EDGE_DROP_RATE" \
            --emb_num_experts "$EMB_NUM_EXPERTS" \
            --t_num_experts "$T_NUM_EXPERTS" \
            --v_num_experts "$V_NUM_EXPERTS" \
            --moe_top_k "$MOE_TOP_K" \
            --moe_gate_hidden_dim "$MOE_GATE_HIDDEN_DIM"

        echo ""
    done
done

echo "All experiments completed!"
