"""BERT식 사전학습(MLM): 라벨 없는 내부 말뭉치로 Transformer 인코더를 미리 학습한다.

BERT의 학습 원리를 그대로 따른다.
  - 문장 토큰의 15%를 고르고, 그중 80%는 [MASK], 10%는 아무 토큰, 10%는 그대로 둔 뒤 원래 토큰을 맞힌다.
  - 양방향 자기주의: 가린 자리의 왼쪽과 오른쪽 문맥을 모두 본다 (GPT는 왼쪽만 보고 다음 토큰을 맞힌다).
  - [MASK]는 따로 만들지 않고 <unk>(id 1)를 쓴다. 기존 토크나이저·M1~M3와 어휘를 그대로 맞추기 위해서다.
인코더는 macropath.models.Encoder(kind="transformer")와 같은 구조라서 M4(m4.py)와 M1~M3(train.py --init_encoder)에 그대로 넣을 수 있다.

말뭉치: processed_v3r의 train·val 문장 (봉인 문서·T0 이후·홀드아웃 표면형 문장은 들어 있지 않다. 봉인 문서는 한 번 더 걸러낸다).
평가셋 문장은 사전학습에도 쓰지 않는다.

    python -m macropath.pretrain --tokenizer char bpe          # 4070 SUPER 기준 각 15~30분 예상
결과: experiments_pretrain/mlm_{char,bpe}/encoder.pt, config.json, history.json, fill_mask.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments_pretrain"
TOK_DIR = ROOT / "data" / "processed_v3r" / "tokenizers"
KW = {"hidden": 256, "layers": 4, "heads": 4, "ff": 1024, "dropout": 0.1, "max_len": 264, "emb_init": True}
MAXLEN = {"char": 160, "bpe": 96}
# 빈칸 채우기 확인용 (진단셋과 같은 현상, 문장은 따로 씀)
PROBES = ["물가 상승률이 [MASK]되었다.", "기준금리 인하 [MASK]가 커졌다.", "환율이 크게 [MASK]하였다.",
          "가계대출 증가세가 [MASK]되었다.", "물가가 크게 오르지는 [MASK]았다."]


def build_model(vocab: int, kw=KW):
    import torch.nn as nn
    from .models import Encoder

    class MLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = Encoder(vocab, kind="transformer", **kw)
            d = kw["hidden"]
            self.tr = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
            self.bias = nn.Parameter(__import__("torch").zeros(vocab))

        def forward(self, ids, mask, lens):
            h = self.tr(self.enc(ids, mask, lens))
            return h @ self.enc.emb.weight.T + self.bias      # 출력층은 입력 임베딩과 가중치를 공유 (BERT와 같음)

    return MLM()


def mask_tokens(x, special, vocab, rng, p=0.15):
    """x: LongTensor (B,T). 가릴 자리 선택 -> (입력, 정답(-100은 무시))."""
    import torch
    y = x.clone()
    prob = torch.full(x.shape, p)
    prob[special] = 0.0
    pick = torch.bernoulli(prob, generator=rng).bool()
    y[~pick] = -100
    inp = x.clone()
    r = torch.rand(x.shape, generator=rng)
    inp[pick & (r < 0.8)] = 1                                            # [MASK] (= <unk>)
    rnd = pick & (r >= 0.8) & (r < 0.9)
    inp[rnd] = torch.randint(8, vocab, (int(rnd.sum()),), generator=rng)  # 표지·특수 토큰은 피한다
    return inp, y


def run(tokenizer="char", epochs=10, bs=128, lr=5e-4, limit=None, seed=42, log=print, out=None):
    import torch
    import torch.nn as nn
    from .embeddings import corpus_sentences
    from .tokenizers import MARKERS, cls_id, load_tokenizer
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = TOK_DIR / f"{tokenizer}.json"
    tok = load_tokenizer(tok_path)
    V, L, c = len(tok), MAXLEN[tokenizer], cls_id(tok)
    sents = corpus_sentences(limit=limit)
    rng0 = random.Random(seed)
    rng0.shuffle(sents)
    n_val = max(200, len(sents) // 50)
    data = [[c] + tok.encode(t)[0][:L - 1] for t in sents]
    tr, va = data[n_val:], data[:n_val]
    special_ids = {0, c} | {tok.stoi[m] if hasattr(tok, "stoi") else tok.sp.piece_to_id(m) for m in MARKERS}
    model = build_model(V).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.06,
                                                anneal_strategy="linear")
    lossf = nn.CrossEntropyLoss(ignore_index=-100)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    g = torch.Generator().manual_seed(seed)

    def batch(seqs):
        T = max(len(s) for s in seqs)
        x = torch.zeros((len(seqs), T), dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        lens = torch.tensor([len(s) for s in seqs])
        mask = torch.arange(T)[None] < lens[:, None]
        special = ~mask | torch.isin(x, torch.tensor(sorted(special_ids)))
        return x, mask, lens, special

    def evaluate():
        model.eval()
        gv = torch.Generator().manual_seed(0)      # 검증 가림은 매번 같게
        tot = n = hit = 0
        with torch.no_grad():
            for i in range(0, len(va), bs):
                x, mask, lens, sp = batch(va[i:i + bs])
                inp, y = mask_tokens(x, sp, V, gv)
                out = model(inp.to(dev), mask.to(dev), lens)
                yy = y.to(dev)
                tot += lossf(out.reshape(-1, V), yy.reshape(-1)).item() * int((yy != -100).sum())
                n += int((yy != -100).sum())
                hit += int(((out.argmax(-1) == yy) & (yy != -100)).sum())
        model.train()
        return tot / max(n, 1), hit / max(n, 1)

    out = Path(out) if out else OUT / f"mlm_{tokenizer}"
    out.mkdir(parents=True, exist_ok=True)
    log(f"[MLM {tokenizer}] device={dev} 문장 {len(tr):,}(+검증 {len(va):,}) 어휘 {V:,} 길이≤{L} 단계 {steps:,}")
    hist, t0, best = [], time.time(), 1e9
    order = list(range(len(tr)))
    for ep in range(1, epochs + 1):
        rng0.shuffle(order)
        # 길이가 비슷한 문장끼리 묶어 패딩을 줄인다
        chunks = [sorted(order[i:i + bs * 50], key=lambda j: len(tr[j])) for i in range(0, len(order), bs * 50)]
        bl = [ch[i:i + bs] for ch in chunks for i in range(0, len(ch), bs)]
        rng0.shuffle(bl)
        tot = 0.0
        for b in bl:
            x, mask, lens, sp = batch([tr[j] for j in b])
            inp, y = mask_tokens(x, sp, V, g)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                o = model(inp.to(dev), mask.to(dev), lens)
                loss = lossf(o.reshape(-1, V).float(), y.to(dev).reshape(-1))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        vl, va_acc = evaluate()
        hist.append({"epoch": ep, "train_loss": tot / max(len(bl), 1), "val_loss": vl, "val_acc": va_acc,
                     "sec": time.time() - t0})
        log(f"  ep{ep} train {hist[-1]['train_loss']:.3f} | 검증 loss {vl:.3f} 가린 토큰 정확도 {va_acc:.3f} ({time.time()-t0:.0f}s)")
        if vl < best:
            best = vl
            torch.save(model.enc.state_dict(), out / "encoder.pt")
            torch.save(model.state_dict(), out / "mlm.pt")
    cfg = {"objective": "MLM (BERT식: 15% 선택, 80/10/10)", "tokenizer": tokenizer,
           "tok_path": tok_path.relative_to(ROOT).as_posix(), "model_kw": KW, "max_len_tokens": L, "epochs": epochs,
           "bs": bs, "lr": lr, "sentences": len(tr), "val_sentences": len(va), "params": sum(p.numel() for p in model.parameters()),
           "corpus": "processed_v3r train+val (봉인·T0 이후·홀드아웃 제외)", "best_val_loss": best, "device": str(dev)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    model.load_state_dict(torch.load(out / "mlm.pt", map_location=dev))
    fm = fill_mask(model, tok, dev)
    (out / "fill_mask.json").write_text(json.dumps(fm, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in fm.items():
        log(f"  {k} -> {v[:5]}")
    return out


def fill_mask(model, tok, dev, probes=PROBES, k=8):
    """[MASK] 한 자리(문자 토크나이저는 한 글자, BPE는 한 조각)의 상위 예측."""
    import torch
    from .tokenizers import cls_id
    model.eval()
    res = {}
    for p in probes:
        a, b = p.split("[MASK]")
        ids_a, ids_b = tok.encode(a)[0], tok.encode(b)[0]
        ids = [cls_id(tok)] + ids_a + [1] + ids_b
        pos = 1 + len(ids_a)
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            o = model(x, torch.ones_like(x, dtype=torch.bool), torch.tensor([len(ids)]))[0, pos]
        top = o.softmax(-1).topk(k)
        name = (lambda i: tok.itos[i]) if hasattr(tok, "itos") else (lambda i: tok.sp.id_to_piece(i))
        res[p] = [(name(int(i)), round(float(s), 3)) for s, i in zip(top.values, top.indices)]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", nargs="*", default=["char", "bpe"], choices=["char", "bpe"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="시험용: 문장 수 제한")
    a = ap.parse_args()
    for t in a.tokenizer:
        run(t, epochs=a.epochs, bs=a.bs, limit=a.limit)
