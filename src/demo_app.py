import sys
import os

# 👇 【关键修复】获取当前文件所在目录的父目录 (即项目根目录)，并加入系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
import torch
import pickle
import os
from PIL import Image
from torchvision import transforms
from src.model import ViTTransformerCaptioner
from src.vocab import Vocabulary
from src.tokenizer import ECommerceTokenizer
from config import *

st.set_page_config(page_title="电商智能文案生成系统", layout="wide")

st.title("🛍️ 基于 ViT-Transformer 的电商商品描述生成系统")
st.markdown("""
**毕业设计演示系统**  
本系统利用 Vision Transformer 提取图像细粒度特征，结合 Transformer Decoder 生成流畅的中文商品描述。
""")

# 侧边栏
st.sidebar.header("操作面板")
upload_file = st.sidebar.file_uploader("上传商品图片", type=["jpg", "png", "jpeg"])


@st.cache_resource
def load_system():
    if not os.path.exists(os.path.join(CHECKPOINT_DIR, "vocab.pkl")):
        return None, None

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
        #  fallback
        files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('.pth')]
        if files:
            model_path = os.path.join(CHECKPOINT_DIR, sorted(files)[-1])
        else:
            return None, None

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model, vocab


model, vocab = load_system()

if upload_file and model:
    col1, col2 = st.columns([1, 1])

    with col1:
        image = Image.open(upload_file).convert('RGB')
        st.image(image, caption=" uploaded Image", use_column_width=True)

    with col2:
        st.subheader("生成结果")
        with st.spinner("AI 正在分析图片细节..."):
            transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            input_tensor = transform(image).unsqueeze(0).to(DEVICE)

            tokenizer = ECommerceTokenizer()
            with torch.no_grad():
                generated_ids = model.generate(input_tensor, vocab, max_len=MAX_LEN)

            tokens = [vocab.idx2word.get(idx, '<unk>') for idx in generated_ids[0].tolist()]
            final_tokens = [t for t in tokens if t not in ['<start>', '<end>', '<pad>', '<unk>']]
            caption = tokenizer.decode(final_tokens)

            if caption:
                st.success("✅ 生成成功")
                st.markdown(f"## {caption}")
                st.info(
                    "**技术解析**: 模型通过 Cross-Attention 机制，在生成每个字时动态关注图片的不同区域（如颜色、款式、材质）。")
            else:
                st.warning("未能生成有效描述，请尝试其他图片。")

elif not model:
    st.error("❌ 未找到模型文件。请先运行 `python src/train.py` 进行训练。")
else:
    st.info("👈 请在左侧上传一张商品图片开始体验。")

st.divider()
st.caption("毕业设计项目 | 基于 PyTorch + ViT + Transformer")