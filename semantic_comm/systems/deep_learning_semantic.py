"""
深度学习语义通信系统 (DeepSC风格)
参考: Xie et al., "Deep Learning Enabled Semantic Communication Systems" (2021)
架构：Transformer编码器 → 信道编码层 → AWGN → 信道解码层 → Transformer解码器
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class SemanticEncoder(nn.Module):
    """语义编码器：将token序列映射到信道输入向量"""

    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 3, channel_dim: int = 16, max_len: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256,
                                                    dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        # 信道编码：压缩到信道维度
        self.channel_enc = nn.Sequential(
            nn.Linear(d_model, channel_dim),
            nn.Tanh()
        )

    def forward(self, src: torch.Tensor, src_key_padding_mask: torch.Tensor = None):
        x = self.pos_enc(self.embedding(src))
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        return self.channel_enc(x)  # (batch, seq_len, channel_dim)


class SemanticDecoder(nn.Module):
    """语义解码器：从含噪信道输出重建token序列"""

    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 3, channel_dim: int = 16, max_len: int = 32):
        super().__init__()
        self.channel_dec = nn.Linear(channel_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=256,
                                                    dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, memory: torch.Tensor, tgt: torch.Tensor,
                tgt_mask: torch.Tensor = None,
                memory_key_padding_mask: torch.Tensor = None):
        memory = self.channel_dec(memory)
        tgt_emb = self.pos_enc(self.embedding(tgt))
        out = self.transformer(tgt_emb, memory,
                               tgt_mask=tgt_mask,
                               memory_key_padding_mask=memory_key_padding_mask)
        return self.output_proj(out)  # (batch, tgt_len, vocab_size)


class SimpleVocab:
    """基于字符的简单词表，用于演示"""

    PAD, SOS, EOS, UNK = 0, 1, 2, 3
    SPECIAL = ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]

    def __init__(self, texts: list[str]):
        chars = sorted(set("".join(texts)))
        self.tok2id = {t: i for i, t in enumerate(self.SPECIAL)}
        for c in chars:
            if c not in self.tok2id:
                self.tok2id[c] = len(self.tok2id)
        self.id2tok = {v: k for k, v in self.tok2id.items()}

    def __len__(self):
        return len(self.tok2id)

    def encode(self, text: str, max_len: int = 32) -> list[int]:
        ids = [self.SOS] + [self.tok2id.get(c, self.UNK) for c in text] + [self.EOS]
        ids = ids[:max_len]
        ids += [self.PAD] * (max_len - len(ids))
        return ids

    def decode(self, ids: list[int]) -> str:
        result = []
        for i in ids:
            tok = self.id2tok.get(i, "<UNK>")
            if tok == "<EOS>":
                break
            if tok not in self.SPECIAL:
                result.append(tok)
        return "".join(result)


class TextDataset(Dataset):
    def __init__(self, texts: list[str], vocab: SimpleVocab, max_len: int = 32):
        self.data = [vocab.encode(t, max_len) for t in texts]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.long)


class DeepLearningSemanticSystem:
    """
    端到端深度学习语义通信系统
    训练阶段：使用随机SNR训练，提升泛化性
    推理阶段：在指定SNR下测试
    """

    def __init__(self, d_model: int = 256, nhead: int = 8, num_layers: int = 4,
                 channel_dim: int = 32, max_len: int = 32, device: str = "cpu"):
        self.max_len = max_len
        self.device = device
        self.vocab = None
        self.encoder = None
        self.decoder = None
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.channel_dim = channel_dim

    def build(self, texts: list[str]):
        self.vocab = SimpleVocab(texts)
        vocab_size = len(self.vocab)
        self.encoder = SemanticEncoder(
            vocab_size,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            channel_dim=self.channel_dim,
            max_len=self.max_len
        ).to(self.device)
        self.decoder = SemanticDecoder(
            vocab_size,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            channel_dim=self.channel_dim,
            max_len=self.max_len
        ).to(self.device)

    def _make_causal_mask(self, sz: int) -> torch.Tensor:
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        return mask.to(self.device)

    def train_model(self, texts: list[str], epochs: int = 50, batch_size: int = 16,
                    snr_range: tuple = (-5, 20), lr: float = 5e-4):
        """
        在随机SNR范围内训练，使模型具备信道鲁棒性
        改进：
        - 扩大 SNR 范围到 -5~20 dB（包括低 SNR）
        - 增加 batch_size 和 epochs
        - 数据增强：重复数据以增加训练量
        - 改进学习率调度
        """
        # 数据增强：重复数据 3 倍以增加训练量
        augmented_texts = texts * 3
        dataset = TextDataset(augmented_texts, self.vocab, self.max_len)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
        # 使用 ReduceLROnPlateau 而不是 CosineAnnealingLR，更适合不稳定的训练
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=False
        )

        self.encoder.train()
        self.decoder.train()

        best_loss = float('inf')
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            for batch in loader:
                batch = batch.to(self.device)
                src = batch
                tgt_in = batch[:, :-1]
                tgt_out = batch[:, 1:]

                # 随机选取SNR进行训练（扩大范围到 -5~20 dB）
                snr_db = np.random.uniform(*snr_range)
                snr_linear = 10 ** (snr_db / 10)

                # 编码
                channel_signal = self.encoder(src)

                # 功率归一化 + 添加AWGN
                power = torch.mean(channel_signal ** 2)
                signal_norm = channel_signal / (torch.sqrt(power) + 1e-8)
                noise_std = math.sqrt(1.0 / snr_linear)
                noisy_signal = signal_norm + torch.randn_like(signal_norm) * noise_std

                # 解码
                tgt_mask = self._make_causal_mask(tgt_in.size(1))
                logits = self.decoder(noisy_signal, tgt_in, tgt_mask=tgt_mask)

                loss = F.cross_entropy(
                    logits.reshape(-1, len(self.vocab)),
                    tgt_out.reshape(-1),
                    ignore_index=self.vocab.PAD
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches
            scheduler.step(avg_loss)

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

            if avg_loss < best_loss:
                best_loss = avg_loss

        print(f"  训练完成，最终 Loss: {best_loss:.4f}")

    def transmit(self, text: str, channel, greedy: bool = True) -> str:
        """推理：编码 → 过信道 → 自回归解码"""
        self.encoder.eval()
        self.decoder.eval()
        with torch.no_grad():
            src = torch.tensor([self.vocab.encode(text, self.max_len)],
                               dtype=torch.long).to(self.device)
            memory = self.encoder(src)
            noisy_memory = channel.transmit_signal(memory)

            # 自回归解码
            decoded_ids = [self.vocab.SOS]
            for _ in range(self.max_len - 1):
                tgt = torch.tensor([decoded_ids], dtype=torch.long).to(self.device)
                tgt_mask = self._make_causal_mask(len(decoded_ids))
                logits = self.decoder(noisy_memory, tgt, tgt_mask=tgt_mask)
                next_token = logits[0, -1].argmax().item()
                decoded_ids.append(next_token)
                if next_token == self.vocab.EOS:
                    break

        return self.vocab.decode(decoded_ids)

    def save(self, path: str):
        import os
        os.makedirs(path, exist_ok=True)
        torch.save(self.encoder.state_dict(), f"{path}/encoder.pt")
        torch.save(self.decoder.state_dict(), f"{path}/decoder.pt")

    def load(self, path: str, texts: list[str]):
        self.build(texts)
        self.encoder.load_state_dict(torch.load(f"{path}/encoder.pt", map_location=self.device))
        self.decoder.load_state_dict(torch.load(f"{path}/decoder.pt", map_location=self.device))
