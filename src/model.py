import torch
import torch.nn as nn
import timm
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class ViTTransformerCaptioner(nn.Module):
    def __init__(self, vocab_size, vision_model_name='vit_base_patch16_224', embed_dim=768, num_heads=8, num_layers=6,
                 dropout=0.1):
        super().__init__()

        # 1. ViT Encoder
        self.vision_encoder = timm.create_model(vision_model_name, pretrained=True, num_classes=0)
        self.vision_embed_dim = self.vision_encoder.num_features

        # 2. Projection
        self.visual_projection = nn.Linear(self.vision_embed_dim, embed_dim)

        # 3. Text Embedding
        self.text_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_encoder = PositionalEncoding(embed_dim, dropout=dropout)

        # 4. Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # 5. Output Head
        self.output_head = nn.Linear(embed_dim, vocab_size)
        self.embed_dim = embed_dim

    def forward(self, images, target_ids, tgt_mask=None):
        # Vision
        vision_features = self.vision_encoder.forward_features(images)
        memory = self.visual_projection(vision_features)

        # Text
        tgt_emb = self.text_embedding(target_ids) * math.sqrt(self.embed_dim)
        tgt_emb = self.pos_encoder(tgt_emb)

        # Decode
        output = self.transformer_decoder(tgt=tgt_emb, memory=memory, tgt_mask=tgt_mask)
        logits = self.output_head(output)
        return logits

    def generate(self, images, vocab, max_len=30):
        self.eval()
        device = images.device
        batch_size = images.size(0)

        with torch.no_grad():
            vision_features = self.vision_encoder.forward_features(images)
            memory = self.visual_projection(vision_features)

            # 初始化 <start>
            start_token = vocab.word2idx['<start>']
            inputs = torch.LongTensor([[start_token]] * batch_size).to(device)

            generated_seqs = []

            for _ in range(max_len):
                seq_len = inputs.size(1)
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)

                tgt_emb = self.text_embedding(inputs) * math.sqrt(self.embed_dim)
                tgt_emb = self.pos_encoder(tgt_emb)

                output = self.transformer_decoder(tgt=tgt_emb, memory=memory, tgt_mask=tgt_mask)
                logits = self.output_head(output[:, -1, :])

                _, predicted = logits.max(1)
                inputs = torch.cat([inputs, predicted.unsqueeze(1)], dim=1)

                # 简单判断：如果第一个样本生成了 end，可以停止（实际批量需更复杂逻辑）
                if predicted[0].item() == vocab.word2idx['<end>']:
                    break

            return inputs