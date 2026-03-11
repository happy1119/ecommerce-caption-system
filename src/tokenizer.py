import re

class ECommerceTokenizer:
    def __init__(self):
        # 匹配连续字母数字 或 单个字符
        self.pattern = re.compile(r'[a-zA-Z0-9]+|.')

    def encode(self, text):
        if not text:
            return []
        tokens = self.pattern.findall(text.strip())
        # 过滤纯空格
        return [t for t in tokens if t != ' ']

    def decode(self, tokens):
        if not tokens:
            return ""
        return "".join(tokens)