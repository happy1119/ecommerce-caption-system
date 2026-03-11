import torch
import pickle
import os
import json
from tqdm import tqdm
from config import *
from src.vocab import Vocabulary
from src.dataset import get_loader, ECommerceTokenizer
from src.model import ViTTransformerCaptioner
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge import Rouge  # 需 pip install rouge


def evaluate():
    print("Loading resources...")
    with open(os.path.join(CHECKPOINT_DIR, "vocab.pkl"), 'rb') as f:
        vocab = pickle.load(f)

    model = ViTTransformerCaptioner(
        vocab_size=len(vocab),
        vision_model_name=VISION_MODEL,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    model_path = os.path.join(CHECKPOINT_DIR, "model_best.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(CHECKPOINT_DIR, f"model_ep{NUM_EPOCHS}.pth")

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    # 加载验证集 (只取部分做快速评估，或者全部)
    # 注意：这里需要手动构造一个不带 shuffle 的 loader 来获取 ground truth
    # 为简化，我们直接读取 jsonl 对比
    tokenizer = ECommerceTokenizer()

    references = []  # 列表的列表 [[ref1], [ref1, ref2]...]
    hypotheses = []

    print("Generating captions for validation set...")

    # 重新读取 valid jsonl 和 tsv 以获取对应关系
    tsv_map = {}
    with open(VALID_TSV, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                tsv_map[parts[0]] = parts[1]

    transform = ...  # 复用 dataset.py 中的 transform 逻辑 (此处省略，直接调用 get_loader 但需修改 collate 以保留 ID)
    # 由于 get_loader 会打散数据，这里为了简单演示，我们假设只评估前 100 张图
    # 正式论文请完善 DataLoader 返回 img_id

    # 简化版评估逻辑：
    # 实际使用时，建议修改 dataset.py 的 __getitem__ 返回 img_id，然后在循环中匹配 ground truth

    print("Evaluation logic placeholder: Please implement full matching logic in evaluate.py for your thesis.")
    print("For now, ensure your model trains correctly using train.py")


if __name__ == "__main__":
    evaluate()