# import os
# import json
# import torch
# import base64
# from io import BytesIO
# from PIL import Image
# from torch.utils.data import Dataset, DataLoader
# from torchvision import transforms
# from torch.nn.utils.rnn import pad_sequence
# from src.tokenizer import ECommerceTokenizer
#
#
# class ECommerceDataset(Dataset):
#     def __init__(self, jsonl_path, tsv_path, vocab, transform=None):
#         self.vocab = vocab
#         self.transform = transform
#         self.data = []
#         self.tsv_map = {}
#
#         # 1. 加载 TSV (图片)
#         print("Loading images from TSV...")
#         with open(tsv_path, 'r', encoding='utf-8') as f:
#             for line in f:
#                 parts = line.strip().split('\t')  # 修复：使用制表符分割
#                 if len(parts) >= 2:
#                     self.tsv_map[parts[0]] = parts[1]
#         print(f"Loaded {len(self.tsv_map)} images.")
#
#         # 2. 加载 JSONL (文本)
#         print("Loading captions from JSONL...")
#         with open(jsonl_path, 'r', encoding='utf-8') as f:
#             for line in f:
#                 item = json.loads(line)
#                 img_id = item['image_id']
#                 captions = item.get('text', [])
#                 if img_id in self.tsv_map:
#                     for cap in captions:
#                         self.data.append({'img_id': img_id, 'caption': cap})
#         print(f"Total samples: {len(self.data)}")
#
#     def __len__(self):
#         return len(self.data)
#
#     def __getitem__(self, idx):
#         item = self.data[idx]
#         img_id = item['img_id']
#         caption = item['caption']
#
#         # 解码图片
#         try:
#             img_bytes = base64.b64decode(self.tsv_map[img_id])
#             image = Image.open(BytesIO(img_bytes)).convert('RGB')
#         except Exception as e:
#             print(f"Error loading image {img_id}: {e}")
#             image = Image.new('RGB', (224, 224), color='black')
#
#         if self.transform:
#             image = self.transform(image)
#
#         # 文本转 ID
#         tokenizer = ECommerceTokenizer()
#         tokens = tokenizer.encode(caption)
#         ids = [self.vocab.word2idx.get(t, self.vocab.word2idx['<unk>']) for t in tokens]
#         final_ids = [self.vocab.word2idx['<start>']] + ids + [self.vocab.word2idx['<end>']]
#
#         caption_tensor = torch.LongTensor(final_ids)
#         inputs = caption_tensor[:-1]
#         targets = caption_tensor[1:]
#
#         return image, inputs, targets
#
#
# def collate_fn(batch):
#     images, inputs, targets = zip(*batch)
#     images = torch.stack(images, 0)
#     inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=0)
#     targets_padded = pad_sequence(targets, batch_first=True, padding_value=0)
#     return images, inputs_padded, targets_padded
#
#
# def get_loader(jsonl_path, tsv_path, vocab, batch_size, shuffle=True, num_workers=0):
#     transform = transforms.Compose([
#         transforms.Resize((256, 256)),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     ])
#     dataset = ECommerceDataset(jsonl_path, tsv_path, vocab, transform=transform)
#     return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, num_workers=num_workers)

import os
import json
import torch
import base64
from io import BytesIO
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.nn.utils.rnn import pad_sequence
from src.tokenizer import ECommerceTokenizer


class ECommerceDataset(Dataset):
    def __init__(self, jsonl_path, tsv_path, vocab, transform=None, max_images=1000):
        """
        初始化数据集
        :param jsonl_path: JSONL 文件路径 (包含文本描述)
        :param tsv_path: TSV 文件路径 (包含 Base64 图片)
        :param vocab: 词表对象
        :param transform: 图片预处理变换
        :param max_images: 最大加载图片数量 (用于调试，默认 2000 张)
        """
        self.vocab = vocab
        self.transform = transform
        self.data = []
        self.tsv_map = {}

        # 1. 加载 TSV (图片) - 限制数量
        print(f"Loading images from TSV (Limit: {max_images} images)...")
        img_count = 0
        with open(tsv_path, 'r', encoding='utf-8') as f:
            for line in f:
                if img_count >= max_images:
                    break
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    img_id = parts[0]
                    img_base64 = parts[1]
                    # 处理可能存在的 "data:image/png;base64," 前缀
                    if "base64," in img_base64:
                        img_base64 = img_base64.split("base64,", 1)[1]
                    self.tsv_map[img_id] = img_base64
                    img_count += 1
                elif line.strip():  # 跳过空行但提示
                    pass
        print(f"Loaded {len(self.tsv_map)} images.")

        # 2. 加载 JSONL (文本) - 同步限制
        print(f"Loading captions from JSONL (Matching loaded images)...")
        valid_img_count = 0
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if valid_img_count >= max_images:
                    break
                try:
                    item = json.loads(line)
                    img_id = item['image_id']
                    # 只有当该图片在已加载的 TSV 列表中时，才处理其文本
                    if img_id in self.tsv_map:
                        captions = item.get('text', [])
                        for cap in captions:
                            if cap and isinstance(cap, str):  # 确保 caption 有效
                                self.data.append({'img_id': img_id, 'caption': cap})
                        valid_img_count += 1
                except json.JSONDecodeError:
                    continue

        print(f"Total samples: {len(self.data)} (from {valid_img_count} images)")
        if len(self.data) == 0:
            raise ValueError("No data loaded! Please check your file paths and format.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_id = item['img_id']
        caption = item['caption']

        # 解码图片
        try:
            img_bytes = base64.b64decode(self.tsv_map[img_id])
            image = Image.open(BytesIO(img_bytes)).convert('RGB')
        except Exception as e:
            # 如果解码失败，返回一个黑色占位图，避免训练中断
            # print(f"Warning: Error loading image {img_id}: {e}")
            image = Image.new('RGB', (224, 224), color='black')

        if self.transform:
            image = self.transform(image)

        # 文本转 ID
        tokenizer = ECommerceTokenizer()
        tokens = tokenizer.encode(caption)
        # 将 token 转换为 ID，未知词用 <unk>
        ids = [self.vocab.word2idx.get(t, self.vocab.word2idx['<unk>']) for t in tokens]

        # 添加 <start> 和 <end>
        final_ids = [self.vocab.word2idx['<start>']] + ids + [self.vocab.word2idx['<end>']]

        caption_tensor = torch.LongTensor(final_ids)

        # 模型输入是去掉最后一个词，目标是去掉第一个词
        inputs = caption_tensor[:-1]
        targets = caption_tensor[1:]

        return image, inputs, targets


def collate_fn(batch):
    """
    自定义 collate 函数，用于处理 batch 中的变长序列
    """
    images, inputs, targets = zip(*batch)

    # 堆叠图片
    images = torch.stack(images, 0)

    # 填充序列
    inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=0)
    targets_padded = pad_sequence(targets, batch_first=True, padding_value=0)

    return images, inputs_padded, targets_padded


def get_loader(jsonl_path, tsv_path, vocab, batch_size, shuffle=True, num_workers=0, max_images=2000):
    """
    创建 DataLoader
    """
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = ECommerceDataset(
        jsonl_path=jsonl_path,
        tsv_path=tsv_path,
        vocab=vocab,
        transform=transform,
        max_images=max_images  # 传递限制参数
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers
    )