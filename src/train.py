import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import pickle
import os
from config import *
from src.vocab import Vocabulary
from src.dataset import get_loader
from src.model import ViTTransformerCaptioner


def train():
    print(f"Using Device: {DEVICE}")

    # 1. Build Vocab
    vocab = Vocabulary(freq_threshold=VOCAB_FREQ_THRESHOLD)
    vocab.build_vocab(TRAIN_JSONL)

    with open(os.path.join(CHECKPOINT_DIR, "vocab.pkl"), 'wb') as f:
        pickle.dump(vocab, f)

    # 2. Data Loader
    train_loader = get_loader(TRAIN_JSONL, TRAIN_TSV, vocab, BATCH_SIZE, shuffle=True, num_workers=0,
                              max_images=DEBUG_MAX_IMAGES)

    # 3. Model
    model = ViTTransformerCaptioner(
        vocab_size=len(vocab),
        vision_model_name=VISION_MODEL,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    print("Start Training...")
    best_loss = float('inf')

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}")

        for images, inputs, targets in pbar:
            images = images.to(DEVICE)
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            tgt_mask = nn.Transformer.generate_square_subsequent_mask(inputs.size(1)).to(DEVICE)

            outputs = model(images, inputs, tgt_mask=tgt_mask)
            loss = criterion(outputs.view(-1, len(vocab)), targets.view(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}, Avg Loss: {avg_loss:.4f}")
        scheduler.step()

        # 保存模型
        save_path = os.path.join(CHECKPOINT_DIR, f"model_ep{epoch + 1}.pth")
        torch.save(model.state_dict(), save_path)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "model_best.pth"))
            print(f"New best model saved with loss {avg_loss:.4f}")


if __name__ == "__main__":
    train()