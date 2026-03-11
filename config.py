# """
# MobileViT + LSTM 图像描述系统配置文件
# """
# from pathlib import Path
#
# # 项目根目录
# ROOT_DIR = Path(__file__).parent.parent.absolute()
#
# # ==================== 路径配置 ====================
# DATA_DIR = ROOT_DIR / "data"
# RAW_DATA_DIR = DATA_DIR / "raw"
# PROCESSED_DATA_DIR = DATA_DIR / "processed"
# CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
# LOG_DIR = ROOT_DIR / "logs"
# EVAL_DIR = ROOT_DIR / "evaluation_results"  # 确保有这个变量
# # 创建目录
# for dir_path in [CHECKPOINT_DIR, LOG_DIR, PROCESSED_DATA_DIR]:
#     dir_path.mkdir(parents=True, exist_ok=True)
#
# # ==================== 数据文件 ====================
# TRAIN_TSV = RAW_DATA_DIR / "IC_train.tsv"
# TRAIN_JSONL = RAW_DATA_DIR / "IC_train.jsonl"
# VALID_TSV = RAW_DATA_DIR / "IC_valid.tsv"
# VALID_JSONL = RAW_DATA_DIR / "IC_valid.jsonl"
#
# # ==================== 数据采样配置 ====================
# TRAIN_MAX_SAMPLES = 10000  # 训练集使用2000张（原来是None或50000）
# VALID_MAX_SAMPLES = 2000  # 验证集使用2000张
# RANDOM_SEED = 42
#
# # ==================== 模型配置 ====================
# MODEL_CONFIG = {
#     # MobileViT编码器配置
#     'encoder': {
#         'model_name': 'mobilevit_s',  # 使用可用的模型  # 可选: 'mobilevit_small', 'mobilevit_xs', 'mobilevit_xxs'
#         'embed_dim': 512,  # 输出特征维度
#         'pretrained': True,  # 使用预训练权重
#         'image_size': 256,  # 输入图片大小
#     },
#
#     # LSTM解码器配置
#     'decoder': {
#         'embed_dim': 512,  # 词嵌入维度
#         'hidden_dim': 512,  # LSTM隐藏层维度
#         'num_layers': 2,  # LSTM层数
#         'dropout': 0.3,  # Dropout概率
#     },
#
#     # 训练配置
#     'training': {
#         'batch_size': 16,
#         'epochs': 5,
#         'learning_rate': 1e-4,
#         'weight_decay': 1e-4,
#         'grad_clip': 1.0,
#         'num_workers': 4,
#         'save_frequency': 5,
#         'early_stop_patience': 10,
#         'use_amp': False,  # 是否使用混合精度训练
#     },
#
#     # 数据配置
#     'data': {
#         'image_size': 256,
#         'max_caption_length': 50,
#         'min_caption_length': 5,
#         'image_mean': [0.485, 0.456, 0.406],
#         'image_std': [0.229, 0.224, 0.225],
#     },
#
#     # 特殊token
#     'special_tokens': {
#         '<PAD>': 0,
#         '<EOS>': 1,
#         '<SOS>': 2,
#         '<UNK>': 3,
#     }
# }
#
# # ==================== 评估配置 ====================
# EVAL_CONFIG = {
#     'metrics': ['bleu', 'cider', 'rouge'],
#     'beam_size': 3,  # Beam search宽度
# }
#
# # ==================== 日志配置 ====================
# LOG_CONFIG = {
#     'log_interval': 50,  # 每N个batch打印一次日志
#     'tensorboard': True,  # 是否使用TensorBoard
# }


import os

import torch

# --- 路径配置 ---
DATA_DIR = "./data/raw"
TRAIN_TSV = os.path.join(DATA_DIR, "IC_train.tsv")
TRAIN_JSONL = os.path.join(DATA_DIR, "IC_train.jsonl")
VALID_TSV = os.path.join(DATA_DIR, "IC_valid.tsv")
VALID_JSONL = os.path.join(DATA_DIR, "IC_valid.jsonl")

CHECKPOINT_DIR = "./checkpoints"
RESULT_DIR = "./results"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# --- 模型超参数 ---
VISION_MODEL = 'vit_base_patch16_224'  # ViT-Base
EMBED_DIM = 768
NUM_HEADS = 8
NUM_LAYERS = 6
DROPOUT = 0.1
MAX_LEN = 40

# --- 训练超参数 ---
BATCH_SIZE =8  # 显存不够可改为 8
NUM_EPOCHS = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 其他 ---
VOCAB_FREQ_THRESHOLD = 2

DEBUG_MAX_IMAGES = 1000