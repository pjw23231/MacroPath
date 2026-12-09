"""Word2Vec(skip-gram + 음성 표본) · FastText(부분 단어 n-gram)를 직접 구현해 학습 말뭉치로 학습한다.

단위는 BPE 조각(data/processed_v3r/tokenizers/bpe.model, 8,000개)이다. 그래서 학습한 벡터를 BPE 모델의 임베딩 층
초기값으로 그대로 넣을 수 있다 (M4 bilstm_bpe_w2v · bilstm_bpe_ft).
  - w2v : 조각마다 벡터 하나
  - ft  : 조각 벡터 + 조각 글자의 2~4글자 n-gram 벡터들의 평균. "상승률"·"상승세"·"상승폭"처럼 글자가 겹치는 조각이 벡터를 나눠 갖는다
말뭉치: processed_v3r의 train·val 문장 (봉인 문서·T0 이후·홀드아웃 문장은 처음부터 없다. 그래도 봉인 문서는 한 번 더 걸러낸다)

    python -m macropath.embeddings --kind w2v ft
결과: experiments_embed/{w2v_bpe,ft_bpe}/vectors.npy, config.json, neighbors.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments_embed"
TOK = ROOT / "data" / "processed_v3r" / "tokenizers" / "bpe.json"
QUERIES = ["상승", "하락", "둔화", "기대", "전망", "우려", "금리", "물가", "인하", "인상", "않", "확대", "축소", "환율", "수출"]


def corpus_sentences(splits=("train", "val"), data_dir="data/processed_v3r", limit=None) -> list[str]:
    from .sealed import T0, sealed_doc_ids
    sealed = sealed_doc_ids()
    out = []
    for sp in splits:
        p = ROOT / data_dir / f"{sp}.jsonl"
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("doc_id") in sealed or (r.get("meeting_date") or "") >= T0:
                    continue
                out.append(r["text"])
                if limit and len(out) >= limit:
                    return out
    return out


def load_vectors(path) -> np.ndarray:
    return np.load(Path(path) / "vectors.npy")


def _ngrams(piece: str, n=(2, 4)):
    w = f"<{piece.replace('▁', '')}>"
    return [w[i:i + k] for k in range(n[0], n[1] + 1) for i in range(len(w) - k + 1)]


def train(kind="ft", dim=128, window=5, neg=5, epochs=3, bs=8192, lr=2e-3, buckets=100_000, limit=None, seed=42,
          log=print):
    import torch
    import torch.nn as nn
    from .tokenizers import load_tokenizer
    rng = random.Random(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(TOK)
    V = len(tok)
    sents = [tok.encode(t)[0] for t in corpus_sentences(limit=limit)]
    cnt = Counter(i for s in sents for i in s)
    total = sum(cnt.values())
    # 잦은 조각 줄이기 (Mikolov 2013): 남길 확률 sqrt(t/f) + t/f
    t = 1e-4
    keep = np.ones(V)
    for i, c in cnt.items():
        f = c / total
        keep[i] = min(1.0, math.sqrt(t / f) + t / f)
    # 음성 표본 분포: 빈도^0.75
    freq = np.zeros(V)
    for i, c in cnt.items():
        freq[i] = c ** 0.75
    neg_p = torch.tensor(freq / freq.sum(), dtype=torch.float)

    # FastText: 조각마다 [자기 id, n-gram 버킷 id...]
    if kind == "ft":
        import zlib
        sub = [[i] + [V + zlib.crc32(g.encode("utf-8")) % buckets for g in _ngrams(tok.sp.id_to_piece(i))] for i in range(V)]
        L = max(len(x) for x in sub)
        PADI = V + buckets                                  # 채움용 (마스크로 뺀다)
        submat = torch.full((V, L), PADI, dtype=torch.long)
        for i, x in enumerate(sub):
            submat[i, :len(x)] = torch.tensor(x)
        submat = submat.to(dev)
        submask = (submat != PADI).float()
        emb_in = nn.Embedding(V + buckets + 1, dim).to(dev)
    else:
        emb_in = nn.Embedding(V, dim).to(dev)
    emb_out = nn.Embedding(V, dim).to(dev)
    nn.init.uniform_(emb_in.weight, -0.5 / dim, 0.5 / dim)
    nn.init.zeros_(emb_out.weight)
    opt = torch.optim.Adam(list(emb_in.parameters()) + list(emb_out.parameters()), lr=lr)

    def vec_in(ids):
        if kind == "ft":
            m = submask[ids]
            return (emb_in(submat[ids]) * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        return emb_in(ids)

    t0, hist = time.time(), []
    for ep in range(epochs):
        # 잦은 조각을 확률적으로 버린 뒤, 거리 d(1..window)마다 (중심, 주변) 쌍을 한꺼번에 만든다 (numpy)
        toks, sids = [], []
        for k, s in enumerate(sents):
            s = [i for i in s if rng.random() < keep[i]]
            toks += s
            sids += [k] * len(s)
        toks, sids = np.array(toks, dtype=np.int64), np.array(sids, dtype=np.int64)
        win = np.random.randint(1, window + 1, size=len(toks))      # 중심마다 창 크기를 뽑는다 (word2vec과 같음)
        cs, os_ = [], []
        for d in range(1, window + 1):
            same = sids[:-d] == sids[d:]
            a, b = np.arange(len(toks) - d)[same], np.arange(d, len(toks))[same]
            fw, bw = win[a] >= d, win[b] >= d                       # a가 중심이면 오른쪽 d, b가 중심이면 왼쪽 d
            cs += [toks[a[fw]], toks[b[bw]]]
            os_ += [toks[b[fw]], toks[a[bw]]]
        c_all, o_all = np.concatenate(cs), np.concatenate(os_)
        perm = np.random.permutation(len(c_all))
        P = torch.tensor(np.stack([c_all[perm], o_all[perm]], 1))
        tot = 0.0
        for i in range(0, len(P), bs):
            b = P[i:i + bs].to(dev)
            c, o = b[:, 0], b[:, 1]
            n = torch.multinomial(neg_p, len(b) * neg, replacement=True).view(len(b), neg).to(dev)
            vc = vec_in(c)
            pos = (vc * emb_out(o)).sum(-1)
            ng = torch.bmm(emb_out(n), vc.unsqueeze(-1)).squeeze(-1)
            loss = -(nn.functional.logsigmoid(pos) + nn.functional.logsigmoid(-ng).sum(-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        hist.append({"epoch": ep + 1, "pairs": len(P), "loss": tot / max(len(P), 1), "sec": time.time() - t0})
        log(f"  [{kind}] ep{ep+1} 쌍 {len(P):,} loss {hist[-1]['loss']:.4f} ({time.time()-t0:.0f}s)")
    with torch.no_grad():
        E = torch.cat([vec_in(torch.arange(i, min(V, i + 4096), device=dev)) for i in range(0, V, 4096)]).cpu().numpy()
    out = OUT / f"{kind if kind == 'ft' else 'w2v'}_bpe"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", E.astype(np.float32))
    nb = neighbors(E, tok)
    cfg = {"kind": kind, "unit": "bpe", "tok_path": TOK.relative_to(ROOT).as_posix(), "dim": dim, "window": window,
           "neg": neg, "epochs": epochs, "subsample_t": t, "buckets": buckets if kind == "ft" else None,
           "sentences": len(sents), "tokens": total, "history": hist}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "neighbors.json").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[{kind}] 저장 {out.relative_to(ROOT)}  (문장 {len(sents):,}, 조각 {total:,})")
    return out


def neighbors(E, tok, queries=QUERIES, k=8):
    """질의어를 BPE로 쪼갠 첫 조각(또는 '▁질의어' 조각)의 코사인 이웃."""
    En = E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-8)
    out = {}
    for q in queries:
        cand = [tok.sp.piece_to_id("▁" + q), tok.sp.piece_to_id(q)]
        cand = [c for c in cand if c > 1 and tok.sp.id_to_piece(c).replace("▁", "") == q]
        if not cand:
            continue
        i = cand[0]
        sims = En @ En[i]
        top = [j for j in np.argsort(-sims) if j != i and j > 1][:k]
        out[tok.sp.id_to_piece(i)] = [(tok.sp.id_to_piece(int(j)), round(float(sims[j]), 3)) for j in top]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", nargs="*", default=["w2v", "ft"], choices=["w2v", "ft"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="시험용: 문장 수 제한")
    a = ap.parse_args()
    for k in a.kind:
        train(k, dim=a.dim, epochs=a.epochs, limit=a.limit)
