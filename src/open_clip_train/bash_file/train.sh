#!/bin/bash

# 使用GPU指定
export CUDA_VISIBLE_DEVICES=0
echo "Using GPU: $CUDA_VISIBLE_DEVICES"

# トレーニング実行
torchrun --nproc_per_node=1 -m open_clip_train.main \
    --batch-size 32 \
    --precision amp \
    --workers 1 \
    --device "cuda" \
    --opt adamw \
    --report-to tensorboard \
    --save-frequency 1 \
    --dataset-type csv \
    --bce-loss \
    --csv-separator="," \
    --train-data ../../../train_data/multiplecaption_20251102/train_data.csv \
    --val-data ../../../train_data/multiplecaption_20251102/validation_data.csv \
    --csv-img-key filepath \
    --csv-caption-key captions \
    --warmup 1000 \
    --lr 5e-6 \
    --wd 0.1 \
    --epochs 300 \
    --model "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    

