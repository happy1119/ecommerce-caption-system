import json
from collections import Counter
from src.tokenizer import ECommerceTokenizer


class Vocabulary:
    def __init__(self, freq_threshold=2):
        self.word2idx = {"<pad>": 0, "<start>": 1, "<end>": 2, "<unk>": 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.freq_threshold = freq_threshold
        self.tokenizer = ECommerceTokenizer()

    def build_vocab(self, jsonl_path):
        print("Building vocabulary...")
        word_count = Counter()
        count_lines = 0
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                captions = item.get('text', [])
                for cap in captions:
                    tokens = self.tokenizer.encode(cap)
                    word_count.update(tokens)
                count_lines += 1
                if count_lines % 5000 == 0:
                    print(f"Processed {count_lines} lines...")

        for token, count in word_count.items():
            if count >= self.freq_threshold:
                idx = len(self.word2idx)
                self.word2idx[token] = idx
                self.idx2word[idx] = token

        print(f"Vocabulary size: {len(self.word2idx)}")

    def __len__(self):
        return len(self.word2idx)