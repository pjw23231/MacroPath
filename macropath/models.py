"""M1~M3 모델. 인코더는 BiLSTM 또는 Transformer(직접 구현), 둘 다 처음부터 학습한다.

M1 Tagger            : 토큰마다 BIO 태그 (거시 변수 19종 + 방향 3종)
M2 SentenceClassifier: 문장 -> 사실/전망/조건/기타
M3 RelationClassifier: 표지(⟪h⟫ ⟨t⟩)가 들어간 문장 -> FWD(h→t)/BWD(t→h)/NONE
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# ---------------- Attention / Transformer (FTI에서 직접 구현한 것과 같은 구조) ----------------
def scaled_dot_product_attention(q, k, v, key_mask, dropout):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    scores = scores.masked_fill(~key_mask[:, None, None, :], float("-inf"))
    attn = torch.nan_to_num(F.softmax(scores, dim=-1))
    return dropout(attn) @ v, attn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d, h, dropout=0.1):
        super().__init__()
        self.h, self.dk = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.drop)
        self.last_attn = attn.detach()
        return self.o(out.transpose(1, 2).reshape(B, T, D))


class EncoderLayer(nn.Module):
    def __init__(self, d, h, ff, dropout):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d, h, dropout)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):  # Pre-LN: 작은 데이터·CPU 학습에서 안정적
        x = x + self.drop(self.attn(self.n1(x), mask))
        return x + self.drop(self.ff(self.n2(x)))


class Encoder(nn.Module):
    """kind='bilstm' | 'transformer'. 출력 차원은 self.out_dim."""

    def __init__(self, vocab_size, kind="bilstm", emb=128, hidden=128, layers=2, heads=4, ff=512,
                 dropout=0.2, max_len=512, emb_init=None):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(vocab_size, emb if kind == "bilstm" else hidden, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        if kind == "bilstm":
            self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True, bidirectional=True,
                               dropout=dropout if layers > 1 else 0)
            self.out_dim = 2 * hidden
        elif kind == "transformer":
            # 임베딩 초기화 (V3.1): 기본 N(0,1) 초기화에 forward의 x*sqrt(d) 배율이 곱해지면 임베딩이
            # 위치 인코딩(±1)을 압도해 학습이 멈춘다 -> std = d^-0.5 로 맞춘다.
            # emb_init=None이면 예전처럼 환경변수 MACROPATH_EMB_INIT=1로도 켤 수 있다. 실제 값은 config.json에 기록된다.
            if emb_init is None:
                import os
                emb_init = os.environ.get("MACROPATH_EMB_INIT") == "1"
            self.emb_init = bool(emb_init)
            if self.emb_init:
                nn.init.normal_(self.emb.weight, mean=0.0, std=hidden ** -0.5)
                with torch.no_grad():
                    self.emb.weight[0].zero_()
            pe = torch.zeros(max_len, hidden)
            pos = torch.arange(max_len).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, hidden, 2).float() * (-math.log(10000.0) / hidden))
            pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
            self.layers = nn.ModuleList([EncoderLayer(hidden, heads, ff, dropout) for _ in range(layers)])
            self.norm = nn.LayerNorm(hidden)
            self.out_dim = hidden
        else:
            raise ValueError(kind)

    def forward(self, ids, mask, lengths):
        x = self.emb(ids)
        if self.kind == "bilstm":
            x = self.drop(x)
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.rnn(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
            return self.drop(out)
        x = self.drop(x * math.sqrt(x.size(-1)) + self.pe[:, : x.size(1)])
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

    def attention_maps(self):
        return [l.attn.last_attn for l in self.layers] if self.kind == "transformer" else []


def masked_mean(h, mask):
    m = mask.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


class Tagger(nn.Module):
    def __init__(self, vocab_size, n_tags, **kw):
        super().__init__()
        self.enc = Encoder(vocab_size, **kw)
        self.out = nn.Linear(self.enc.out_dim, n_tags)

    def forward(self, ids, mask, lengths):
        return self.out(self.enc(ids, mask, lengths))


class SentenceClassifier(nn.Module):
    """첫 토큰(<cls>)과 평균 풀링을 이어 붙여 분류."""

    def __init__(self, vocab_size, n_classes, **kw):
        super().__init__()
        self.enc = Encoder(vocab_size, **kw)
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * self.enc.out_dim, n_classes))

    def forward(self, ids, mask, lengths):
        h = self.enc(ids, mask, lengths)
        return self.out(torch.cat([h[:, 0], masked_mean(h, mask)], -1))


class RelationClassifier(nn.Module):
    """⟪(head 시작)과 ⟨(tail 시작) 표지 위치의 표현 + 문장 평균을 이어 붙여 분류."""

    def __init__(self, vocab_size, n_classes, **kw):
        super().__init__()
        self.enc = Encoder(vocab_size, **kw)
        d = self.enc.out_dim
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, n_classes))

    def forward(self, ids, mask, lengths, hpos, tpos):
        h = self.enc(ids, mask, lengths)
        idx = torch.arange(h.size(0), device=h.device)
        return self.out(torch.cat([h[idx, hpos], h[idx, tpos], masked_mean(h, mask)], -1))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
