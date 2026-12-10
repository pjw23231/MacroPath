"""M4 언급 의미 분류: 문장 속 언급 하나(⟪…⟫로 표시)의 유형·측면·방향·사실성을 맞힌다.

왜 만드나 (docs/nlp_diagnosis.md): 지금 M1~M3의 출력 형식(schema_v3.to_legacy)에는 측면과 언급별 사실성이 없어서
"물가 상승세 둔화"(변화율·하락)와 "물가 하락"(수준·하락), "금리 인하 기대"(전망)와 "금리 인하"(실현)를 구분할 수 없다.
M4는 M1~M3를 바꾸지 않고 그 위에 붙는 과제이며, 수업에서 배운 기술을 같은 조건에서 비교하는 실험대로 쓴다.

데이터 (지침 docs/labeling_guide_v3.md 대로 붙인 라벨만)
  학습 pilot + train1 + train2   검증(모델 선택) G-dev   평가 G-test·G-time·B·OOD-src·OOD-src-time(+신문, 라벨이 있으면)
  진단 data/diagnostic/contrast_v1.jsonl (25쌍) — 학습·튜닝에 쓰지 않는다
입력: 언급 앞 60자 + ⟪언급⟫ + 뒤 100자. 모든 모델이 같은 창을 본다.

모델 (python -m macropath.m4 --models ...)
  전통      majority · bow_lr · tfidf_lr                    (CPU, 몇 초)
  단어 벡터 w2v_lr · ft_lr  (BPE 조각 평균 벡터 + 로지스틱 회귀, macropath.embeddings)
  신경망    cnn · lstm(단방향) · bigru · bilstm · transformer  × 문자/BPE,  bilstm_bpe_w2v · bilstm_bpe_ft (임베딩 초기화)
  사전학습  transformer_{char,bpe}_mlm (macropath.pretrain 으로 만든 인코더에서 미세조정)
신경망 표현: [⟪ 위치, 언급 평균, ⟫ 위치]를 이어 붙인다. 문장 전체 평균은 쓰지 않는다 →
  단방향 LSTM은 언급 뒤의 말("기대", "않았다", "둔화")을 볼 수 없다. 양방향이 필요한지 이 비교로 확인한다.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .schema_v3 import ASPECTS, DIRECTIONS, ENTITY_TYPES, FACTUALITY

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold_v3"
CONTRAST = ROOT / "data" / "diagnostic" / "contrast_v1.jsonl"
TOK_DIR = ROOT / "data" / "processed_v3r" / "tokenizers"
EXP = ROOT / "experiments_m4"
ART = ROOT / "artifacts" / "m4"

HEADS = {"type": ENTITY_TYPES, "aspect": ASPECTS, "dir": DIRECTIONS, "fact": FACTUALITY}
FIELD = {"type": "type", "aspect": "aspect", "dir": "direction", "fact": "factuality"}
TRAIN_SETS = ["pilot", "train1", "train2"]
VAL_SET = "G-dev"
TEST_SETS = ["G-test", "G-time", "B", "OOD-src", "OOD-src-time", "OOD-news", "OOD-news-causal", "contrast"]
LEFT, RIGHT = 60, 100
SEEDS = [42, 43, 44]


# ================================================================ 데이터
def _read(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def label_path(name: str) -> Path:
    p = GOLD / f"labels_{name}.jsonl"
    return p if p.exists() else GOLD / "next" / f"labels_{name}.jsonl"


def window(text: str, s: int, e: int):
    """언급 주변 창 + 표지. (표시된 문장, ⟪ 위치, ⟫ 위치, 왼쪽 맥락, 오른쪽 맥락)"""
    a, b = max(0, s - LEFT), min(len(text), e + RIGHT)
    left, ment, right = text[a:s], text[s:e], text[e:b]
    marked = left + "⟪" + ment + "⟫" + right
    return marked, len(left), len(left) + 1 + len(ment), left, right


def load_set(name: str) -> list[dict]:
    """세트 하나 -> 언급 단위 샘플 [{id, sid, doc_id, text, surface, marked, mpos, epos, left, right, y:{head:label}}]."""
    items = []
    if name == "contrast":
        for r in _read(CONTRAST):
            s = r["text"].find(r["target"])
            e = s + len(r["target"])
            mk, mp, ep, lf, rt = window(r["text"], s, e)
            items.append({"id": r["id"], "sid": r["pair"], "pair": r["pair"], "doc_id": "contrast", "text": r["text"],
                          "surface": r["target"], "marked": mk, "mpos": mp, "epos": ep, "left": lf, "right": rt,
                          "y": {"type": r["type"], "aspect": r["aspect"], "dir": r["dir"], "fact": r["fact"]}})
        return items
    for r in _read(label_path(name)):
        for k, m in enumerate(r["mentions"]):
            if m.get("s") is None or m.get("e") is None or m["e"] <= m["s"]:
                continue
            mk, mp, ep, lf, rt = window(r["text"], m["s"], m["e"])
            y = {h: m.get(FIELD[h]) for h in HEADS}
            if any(y[h] not in HEADS[h] for h in HEADS):
                continue
            items.append({"id": f"{r.get('qid', r.get('sid'))}#{k}", "sid": r.get("sid", r.get("qid")),
                          "doc_id": r.get("doc_id"), "text": r["text"], "surface": m.get("surface", r["text"][m["s"]:m["e"]]),
                          "marked": mk, "mpos": mp, "epos": ep, "left": lf, "right": rt, "y": y})
    return items


def load_data(train_sets=TRAIN_SETS, val_set=VAL_SET, test_sets=TEST_SETS, check_sealed=True):
    tr = [x for s in train_sets for x in load_set(s)]
    if check_sealed:
        from .sealed import sealed_doc_ids
        bad = {x["doc_id"] for x in tr} & sealed_doc_ids()
        if bad:
            raise RuntimeError(f"봉인 문서가 M4 학습에 섞임: {sorted(bad)[:5]}")
    va = load_set(val_set)
    te = {s: load_set(s) for s in test_sets}
    return tr, va, {s: v for s, v in te.items() if v}


# ================================================================ 채점
def _macro_f1(gold, pred, labels):
    gold, pred = np.asarray(gold), np.asarray(pred)
    f = []
    for c in labels:
        tp = np.sum((gold == c) & (pred == c))
        fp = np.sum((gold != c) & (pred == c))
        fn = np.sum((gold == c) & (pred != c))
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else 0.0


def score(items, pred) -> dict:
    """pred: {head: [label]}. 머리별 macro-F1·정확도, 네 머리 평균 macro-F1, 네 머리 모두 맞힌 비율."""
    out = {}
    for h in HEADS:
        g = [x["y"][h] for x in items]
        labels = sorted(set(g))      # 그 세트에 정답으로 나온 범주만 평균 (없는 범주로 점수가 깎이지 않게)
        out[f"{h}_f1"] = _macro_f1(g, pred[h], labels)
        out[f"{h}_acc"] = float(np.mean([a == b for a, b in zip(g, pred[h])]))
    out["mean_f1"] = float(np.mean([out[f"{h}_f1"] for h in HEADS]))
    out["joint_acc"] = float(np.mean([all(x["y"][h] == pred[h][i] for h in HEADS) for i, x in enumerate(items)]))
    out["n"] = len(items)
    return out


def contrast_pairs(items, pred) -> dict:
    """대조 진단셋: 짝의 정답이 다른 필드(M4가 내는 네 머리 중)를 두 문장 모두 맞혔는가."""
    by = defaultdict(list)
    for i, x in enumerate(items):
        by[x["pair"]].append(i)
    ok = n = 0
    per = {}
    for pid, (i, j) in by.items():
        diff = [h for h in HEADS if items[i]["y"][h] != items[j]["y"][h]]
        if not diff:
            continue
        n += 1
        good = all(pred[h][k] == items[k]["y"][h] for h in diff for k in (i, j))
        ok += good
        per[pid] = {"diff": diff, "ok": good, "a": {h: pred[h][i] for h in diff}, "b": {h: pred[h][j] for h in diff}}
    return {"pairs_ok": ok, "pairs": n, "detail": per}


def _codes(items, preds):
    """머리별 (정답 코드, 예측 코드 seed×n). 부트스트랩을 numpy로 빠르게 하려고 미리 숫자로 바꾼다."""
    out = {}
    for h, labels in HEADS.items():
        ix = {c: i for i, c in enumerate(labels)}
        g = np.array([ix[x["y"][h]] for x in items])
        p = np.array([[ix.get(v, -1) for v in pr[h]] for pr in preds])
        out[h] = (g, p, len(labels))
    return out


def _fast_metric(codes, idx, metric):
    """codes: _codes 결과, idx: 다시 뽑은 언급 번호. seed 평균 지표."""
    vals = []
    S = next(iter(codes.values()))[1].shape[0]
    for k in range(S):
        f1s, allok = [], np.ones(len(idx), dtype=bool)
        for h, (g, p, C) in codes.items():
            gi, pi = g[idx], p[k, idx]
            allok &= gi == pi
            tp = np.bincount(gi[gi == pi], minlength=C)
            gc = np.bincount(gi, minlength=C)
            pc = np.bincount(pi[pi >= 0], minlength=C)
            present = gc > 0                       # score()와 같게: 그 표본의 정답에 나온 범주만 평균
            denom = gc + pc
            f = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
            f1s.append(f[present].mean() if present.any() else 0.0)
        vals.append(np.mean(f1s) if metric == "mean_f1" else allok.mean())
    return float(np.mean(vals))


def bootstrap(items, preds_a: list[dict], preds_b: list[dict], metric="mean_f1", n_boot=2000, seed=0) -> dict:
    """문장 단위로 다시 뽑는 짝지은 부트스트랩. preds_*: seed별 예측 목록(평균을 낸다)."""
    rng = np.random.default_rng(seed)
    sid = np.array([str(x["sid"]) for x in items])
    uniq = np.unique(sid)
    rows = {u: np.where(sid == u)[0] for u in uniq}
    ca, cb = _codes(items, preds_a), _codes(items, preds_b)
    full = np.arange(len(items))
    a0, b0 = _fast_metric(ca, full, metric), _fast_metric(cb, full, metric)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([rows[u] for u in pick])
        diffs.append(_fast_metric(cb, idx, metric) - _fast_metric(ca, idx, metric))
    d = np.array(diffs)
    return {"A_s": a0, "B_s": b0, "diff": b0 - a0, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p_B_not_better": float(np.mean(d <= 0))}


# ================================================================ 전통 모델 (scikit-learn)
def _feats_text(x):
    return {"surface": x["surface"], "left": x["left"][-20:], "right": x["right"][:30], "window": x["marked"]}


class SkModel:
    """특징 -> 머리마다 로지스틱 회귀. C는 G-dev로 고른다."""

    def __init__(self, kind: str, vec_path=None):
        self.kind, self.vec_path = kind, vec_path

    def _vectorizers(self):
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        if self.kind == "bow":
            mk = lambda: CountVectorizer(analyzer="char", ngram_range=(1, 3), binary=True, min_df=1)
        else:
            mk = lambda: TfidfVectorizer(analyzer="char", ngram_range=(1, 4), sublinear_tf=True, min_df=1)
        return {k: mk() for k in ("surface", "left", "right", "window")}

    def _X(self, items, fit=False):
        import scipy.sparse as sp
        if self.kind in ("w2v", "ft"):
            return self._dense(items)
        if fit:
            self.vec = self._vectorizers()
        cols = []
        for k, v in self.vec.items():
            txt = [_feats_text(x)[k] for x in items]
            cols.append(v.fit_transform(txt) if fit else v.transform(txt))
        return sp.hstack(cols).tocsr()

    def _dense(self, items):
        from .embeddings import load_vectors
        from .tokenizers import load_tokenizer
        if not hasattr(self, "E"):
            self.E = load_vectors(self.vec_path)
            self.tok = load_tokenizer(TOK_DIR / "bpe.json")

        def avg(s):
            ids = [i for i in self.tok.encode(s)[0] if i < len(self.E)] if s else []
            return self.E[ids].mean(0) if ids else np.zeros(self.E.shape[1])
        X = np.stack([np.concatenate([avg(x["left"][-20:]), avg(x["surface"]), avg(x["right"][:30])]) for x in items])
        return X

    def fit(self, tr, va, seed=0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        Xtr, Xva = self._X(tr, fit=True), self._X(va)
        if self.kind in ("w2v", "ft"):
            self.sc = StandardScaler().fit(Xtr)
            Xtr, Xva = self.sc.transform(Xtr), self.sc.transform(Xva)
        self.clf, self.C = {}, {}
        for h in HEADS:
            ytr = [x["y"][h] for x in tr]
            best = None
            for C in (0.1, 0.3, 1, 3, 10):
                clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=seed).fit(Xtr, ytr)
                p = clf.predict(Xva)
                f = _macro_f1([x["y"][h] for x in va], p, sorted({x["y"][h] for x in va}))
                if best is None or f > best[0]:
                    best = (f, C, clf)
            self.C[h], self.clf[h] = best[1], best[2]
        return self

    def predict(self, items):
        X = self._X(items)
        if self.kind in ("w2v", "ft"):
            X = self.sc.transform(X)
        return {h: list(self.clf[h].predict(X)) for h in HEADS}


class Majority:
    def fit(self, tr, va, seed=0):
        from collections import Counter
        self.m = {h: Counter(x["y"][h] for x in tr).most_common(1)[0][0] for h in HEADS}
        return self

    def predict(self, items):
        return {h: [self.m[h]] * len(items) for h in HEADS}


# ================================================================ 신경망 (PyTorch)
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_net(kind: str, vocab: int, n_out: dict, kw: dict):
    torch, nn = _torch()
    from .models import Encoder

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            emb = kw.get("emb", 128)
            if kind in ("bilstm", "transformer"):
                self.enc = Encoder(vocab, kind=kind, **{k: v for k, v in kw.items() if k in
                                                         ("emb", "hidden", "layers", "heads", "ff", "dropout", "max_len", "emb_init")})
                d = self.enc.out_dim
            else:
                self.emb = nn.Embedding(vocab, emb, padding_idx=0)
                self.drop = nn.Dropout(kw.get("dropout", 0.2))
                if kind == "lstm":       # 단방향: 왼쪽 -> 오른쪽만 (GPT식 읽기 방향)
                    self.rnn = nn.LSTM(emb, 2 * kw.get("hidden", 128), kw.get("layers", 2), batch_first=True,
                                       dropout=kw.get("dropout", 0.2))
                    d = 2 * kw.get("hidden", 128)
                elif kind == "bigru":
                    self.rnn = nn.GRU(emb, kw.get("hidden", 128), kw.get("layers", 2), batch_first=True,
                                      bidirectional=True, dropout=kw.get("dropout", 0.2))
                    d = 2 * kw.get("hidden", 128)
                elif kind == "cnn":      # 1D CNN: 폭 3·5 필터 2층, 같은 길이 유지(언급 위치를 그대로 쓴다)
                    c = 2 * kw.get("hidden", 128)
                    self.c1 = nn.ModuleList([nn.Conv1d(emb, c // 2, k, padding=k // 2) for k in (3, 5)])
                    self.c2 = nn.ModuleList([nn.Conv1d(c, c // 2, k, padding=k // 2) for k in (3, 5)])
                    d = c
                else:
                    raise ValueError(kind)
            self.heads = nn.ModuleDict({f"h_{h}": nn.Sequential(nn.Dropout(0.2), nn.Linear(3 * d, n)) for h, n in n_out.items()})

        def encode(self, ids, mask, lens):
            if self.kind in ("bilstm", "transformer"):
                return self.enc(ids, mask, lens)
            x = self.drop(self.emb(ids))
            if self.kind == "cnn":
                x = x.transpose(1, 2)
                x = torch.relu(torch.cat([c(x) for c in self.c1], 1))
                x = torch.relu(torch.cat([c(self.drop(x)) for c in self.c2], 1))
                return self.drop(x.transpose(1, 2)) * mask.unsqueeze(-1)
            from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
            packed = pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.rnn(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
            return self.drop(out)

        def forward(self, ids, mask, lens, mp, ep):
            h = self.encode(ids, mask, lens)
            B, T, D = h.shape
            ar = torch.arange(T, device=h.device)[None]
            span = ((ar > mp[:, None]) & (ar < ep[:, None])).float().unsqueeze(-1)
            mean = (h * span).sum(1) / span.sum(1).clamp(min=1)
            bi = torch.arange(B, device=h.device)
            z = torch.cat([h[bi, mp], mean, h[bi, ep]], -1)
            return {k[2:]: head(z) for k, head in self.heads.items()}

    return Net()


def encode_items(items, tok, max_len=256):
    """표시된 문장 -> (토큰 id, ⟪ 토큰 위치, ⟫ 토큰 위치). 표지는 두 토크나이저 모두 독립 토큰이다."""
    from .tokenizers import cls_id
    out = []
    c = cls_id(tok)
    for x in items:
        ids, offs = tok.encode(x["marked"])
        mp = next(i for i, (a, b) in enumerate(offs) if a <= x["mpos"] < max(b, a + 1))
        ep = next(i for i, (a, b) in enumerate(offs) if a <= x["epos"] < max(b, a + 1))
        ids = [c] + ids
        mp, ep = mp + 1, ep + 1
        if len(ids) > max_len:       # 창을 이미 잘랐으므로 드물다. 언급이 들어가도록 왼쪽부터 자른다
            cut = max(0, min(mp - 1, len(ids) - max_len))
            ids, mp, ep = ids[cut:cut + max_len], mp - cut, ep - cut
        out.append((ids, mp, min(ep, len(ids) - 1)))
    return out


class NeuralModel:
    def __init__(self, kind: str, tokenizer: str, emb_vectors=None, pretrained=None, epochs=40, patience=8,
                 lr=None, bs=32, kw=None, name=None):
        self.kind, self.tokenizer, self.emb_vectors, self.pretrained = kind, tokenizer, emb_vectors, pretrained
        self.epochs, self.patience, self.bs = epochs, patience, bs
        self.kw = dict(kw or {})
        self.lr = lr
        self.name = name

    def fit(self, tr, va, seed=42, log=print):
        torch, nn = _torch()
        from .tokenizers import load_tokenizer
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.pretrained:      # 사전학습 인코더: 그때의 크기·토크나이저를 그대로 쓴다
            pcfg = json.loads((Path(self.pretrained) / "config.json").read_text(encoding="utf-8"))
            self.kw = dict(pcfg["model_kw"])
            self.tok_path = ROOT / pcfg["tok_path"]
            self.tok = load_tokenizer(self.tok_path)
        else:
            self.tok_path = TOK_DIR / f"{self.tokenizer}.json"
            self.tok = load_tokenizer(self.tok_path)
            if self.kind == "transformer":
                self.kw = {"hidden": 256, "layers": 4, "heads": 4, "ff": 1024, "dropout": 0.1, "max_len": 264,
                           "emb_init": True, **self.kw}
            else:
                self.kw = {"emb": 128, "hidden": 128, "layers": 2, "dropout": 0.3, **self.kw}
        n_out = {h: len(v) for h, v in HEADS.items()}
        self.net = build_net(self.kind, len(self.tok), n_out, self.kw).to(self.dev)
        if self.pretrained:
            sd = torch.load(Path(self.pretrained) / "encoder.pt", map_location=self.dev)
            self.net.enc.load_state_dict(sd)
        if self.emb_vectors is not None:
            from .embeddings import load_vectors
            W = self.net.enc.emb.weight if hasattr(self.net, "enc") else self.net.emb.weight
            E = torch.tensor(load_vectors(self.emb_vectors), dtype=torch.float32, device=W.device)   # GPU/CPU 맞춤
            n = min(W.size(0), E.size(0))
            assert W.size(1) == E.size(1), (W.shape, E.shape)
            with torch.no_grad():
                W[1:n] = E[1:n] * (W[1:n].std() / E[1:n].std().clamp(min=1e-6))   # 분산은 원래 초기화에 맞춘다
        lr = self.lr or (1e-4 if self.pretrained else 3e-4 if self.kind == "transformer" else 1e-3)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=0.01)
        enc_tr = encode_items(tr, self.tok)
        Y = {h: torch.tensor([HEADS[h].index(x["y"][h]) for x in tr]) for h in HEADS}
        # 범주 불균형: 머리마다 빈도의 제곱근에 반비례하는 가중치
        lossf = {}
        for h in HEADS:
            cnt = torch.bincount(Y[h], minlength=len(HEADS[h])).float()
            w = (cnt.sum() / cnt.clamp(min=1)).sqrt()
            lossf[h] = nn.CrossEntropyLoss(weight=(w / w.mean()).to(self.dev))
        steps = self.epochs * math.ceil(len(tr) / self.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.1)
        best, bad, state, hist, t0 = -1.0, 0, None, [], time.time()
        rng = random.Random(seed)
        for ep in range(1, self.epochs + 1):
            self.net.train()
            idx = list(range(len(tr)))
            rng.shuffle(idx)
            tot = 0.0
            for i in range(0, len(idx), self.bs):
                b = idx[i:i + self.bs]
                x, mask, lens, mp, epp = self._batch([enc_tr[j] for j in b])
                out = self.net(x, mask, lens, mp, epp)
                loss = sum(lossf[h](out[h], Y[h][b].to(self.dev)) for h in HEADS)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step(); sched.step()
                tot += loss.item()
            v = score(va, self.predict(va))["mean_f1"]
            hist.append({"epoch": ep, "loss": tot, "val_mean_f1": v, "sec": time.time() - t0})
            if v > best:
                best, bad = v, 0
                state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(state)
        self.hist, self.val_best = hist, best
        log(f"  [{self.name} s{seed}] epochs {len(hist)} best G-dev mean-F1 {best:.4f} ({time.time()-t0:.0f}s)")
        return self

    def _batch(self, enc):
        torch, _ = _torch()
        T = max(len(e[0]) for e in enc)
        x = torch.zeros((len(enc), T), dtype=torch.long)
        for i, (ids, _, _) in enumerate(enc):
            x[i, :len(ids)] = torch.tensor(ids)
        lens = torch.tensor([len(e[0]) for e in enc])
        mask = torch.arange(T)[None] < lens[:, None]
        mp = torch.tensor([e[1] for e in enc])
        ep = torch.tensor([e[2] for e in enc])
        return x.to(self.dev), mask.to(self.dev), lens, mp.to(self.dev), ep.to(self.dev)

    def predict(self, items, bs=128):
        torch, _ = _torch()
        self.net.eval()
        enc = encode_items(items, self.tok)
        out = {h: [] for h in HEADS}
        with torch.no_grad():
            for i in range(0, len(enc), bs):
                o = self.net(*self._batch(enc[i:i + bs]))
                for h in HEADS:
                    out[h] += [HEADS[h][k] for k in o[h].argmax(-1).tolist()]
        return out

    def attention(self, item):
        """Transformer 마지막 층의 ⟪ 위치에서 본 주의 가중치 (머리 평균) -> [(토큰, 가중치)]."""
        torch, _ = _torch()
        self.net.eval()
        enc = encode_items([item], self.tok)
        with torch.no_grad():
            self.net(*self._batch(enc))
        att = self.net.enc.attention_maps()[-1][0].mean(0)[enc[0][1]].tolist()
        ids = enc[0][0]
        pieces = self.tok.itos if hasattr(self.tok, "itos") else [self.tok.sp.id_to_piece(i) for i in range(len(self.tok))]
        return [(pieces[i], round(a, 4)) for i, a in zip(ids, att)]


# ================================================================ 실험 목록
def model_specs():
    E = ROOT / "experiments_embed"
    P = ROOT / "experiments_pretrain"
    S = {
        "majority": dict(cls="majority"),
        "bow_lr": dict(cls="sk", kind="bow"),
        "tfidf_lr": dict(cls="sk", kind="tfidf"),
        "w2v_lr": dict(cls="sk", kind="w2v", vec=E / "w2v_bpe"),
        "ft_lr": dict(cls="sk", kind="ft", vec=E / "ft_bpe"),
        "bilstm_bpe_w2v": dict(cls="nn", kind="bilstm", tok="bpe", emb=E / "w2v_bpe"),
        "bilstm_bpe_ft": dict(cls="nn", kind="bilstm", tok="bpe", emb=E / "ft_bpe"),
        "transformer_char_mlm": dict(cls="nn", kind="transformer", tok="char", pre=P / "mlm_char"),
        "transformer_bpe_mlm": dict(cls="nn", kind="transformer", tok="bpe", pre=P / "mlm_bpe"),
    }
    for k in ("cnn", "lstm", "bigru", "bilstm", "transformer"):
        for t in ("char", "bpe"):
            S[f"{k}_{t}"] = dict(cls="nn", kind=k, tok=t)
    return S


GROUPS = {
    "classic": ["majority", "bow_lr", "tfidf_lr"],
    "vectors": ["w2v_lr", "ft_lr", "bilstm_bpe_w2v", "bilstm_bpe_ft"],
    "neural": ["cnn_char", "cnn_bpe", "lstm_char", "lstm_bpe", "bigru_char", "bigru_bpe", "bilstm_char", "bilstm_bpe",
               "transformer_char", "transformer_bpe"],
    "pretrained": ["transformer_char_mlm", "transformer_bpe_mlm"],
}


def make(name, **over):
    s = model_specs()[name]
    if s["cls"] == "majority":
        return Majority()
    if s["cls"] == "sk":
        return SkModel(s["kind"], s.get("vec"))
    return NeuralModel(s["kind"], s["tok"], emb_vectors=s.get("emb"), pretrained=s.get("pre"), name=name, **over)


def available(name) -> tuple[bool, str]:
    s = model_specs()[name]
    for k in ("vec", "emb"):
        if s.get(k) and not (Path(s[k]) / "vectors.npy").exists():
            return False, f"단어 벡터 없음: {Path(s[k]).relative_to(ROOT)} (python -m macropath.embeddings)"
    if s.get("pre") and not (Path(s["pre"]) / "encoder.pt").exists():
        return False, f"사전학습 인코더 없음: {Path(s['pre']).relative_to(ROOT)} (python -m macropath.pretrain)"
    return True, ""


def use_tag(tag: str | None):
    """다른 학습 세트로 돌릴 때 결과를 따로 둔다: experiments_m4_<tag>, artifacts/m4_<tag>."""
    global EXP, ART
    EXP = ROOT / ("experiments_m4" + (f"_{tag}" if tag else ""))
    ART = ROOT / "artifacts" / ("m4" + (f"_{tag}" if tag else ""))


def run(models, seeds=SEEDS, train_sets=TRAIN_SETS, test_sets=TEST_SETS, epochs=40, force=False, log=print):
    """모델마다 seed별로 학습 -> 예측을 experiments_m4/<모델>/s<seed>.json 에 저장 (있으면 건너뜀)."""
    tr, va, te = load_data(train_sets, VAL_SET, test_sets)
    log(f"[M4] 학습 {len(tr)}개 언급 · 검증 {len(va)} · 평가 " + ", ".join(f"{k} {len(v)}" for k, v in te.items()))
    for name in models:
        ok, why = available(name)
        if not ok:
            log(f"  [건너뜀] {name}: {why}")
            continue
        sds = seeds if model_specs()[name]["cls"] == "nn" else [0]
        for sd in sds:
            out = EXP / name / f"s{sd}.json"
            if out.exists() and not force:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            try:
                m = make(name, epochs=epochs) if model_specs()[name]["cls"] == "nn" else make(name)
                m.fit(tr, va, seed=sd) if model_specs()[name]["cls"] != "nn" else m.fit(tr, va, seed=sd, log=log)
            except Exception as ex:        # 한 모델이 실패해도 나머지와 보고서는 만든다
                import traceback
                log(f"  [실패] {name} s{sd}: {ex!r}")
                traceback.print_exc()
                break
            res = {"model": name, "seed": sd, "train_sets": list(train_sets), "n_train": len(tr), "sec": None,
                   "val": score(va, m.predict(va)), "preds": {}, "ids": {}}
            for s, items in {"G-dev": va, **te}.items():
                res["preds"][s] = m.predict(items)
                res["ids"][s] = [x["id"] for x in items]
            res["sec"] = time.time() - t0
            if hasattr(m, "C"):
                res["C"] = m.C
            if hasattr(m, "hist"):
                res["history"] = m.hist
            out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            if model_specs()[name]["cls"] != "nn":
                log(f"  [{name}] G-dev mean-F1 {res['val']['mean_f1']:.4f} ({res['sec']:.0f}s)")
    return report(test_sets=test_sets, log=log)


# ================================================================ 보고
def _load_runs(test_sets):
    _, va, te = load_data([], VAL_SET, test_sets, check_sealed=False)
    sets = {"G-dev": va, **te}
    runs = defaultdict(list)
    for p in sorted(EXP.glob("*/s*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        runs[r["model"]].append(r)
    return sets, runs


def report(test_sets=TEST_SETS, pairs=None, n_boot=2000, log=print) -> dict:
    sets, runs = _load_runs(test_sets)
    order = [m for g in GROUPS.values() for m in g if m in runs] + [m for m in runs if m not in sum(GROUPS.values(), [])]
    table = []
    for m in order:
        for s, items in sets.items():
            ids = [x["id"] for x in items]
            sc, cp = [], []
            for r in runs[m]:
                if r["ids"].get(s) != ids:      # 라벨이 바뀌었으면 그 세트는 다시 돌려야 한다
                    continue
                sc.append(score(items, r["preds"][s]))
                if s == "contrast":
                    cp.append(contrast_pairs(items, r["preds"][s])["pairs_ok"])
            if not sc:
                continue
            row = {"model": m, "set": s, "seeds": len(sc), "n": len(items)}
            for k in ("mean_f1", "joint_acc", "type_f1", "aspect_f1", "dir_f1", "fact_f1"):
                v = [x[k] for x in sc]
                row[k], row[k + "_sd"] = float(np.mean(v)), float(np.std(v))
            if cp:
                row["contrast_pairs_ok"] = float(np.mean(cp))
                row["contrast_pairs"] = contrast_pairs(items, runs[m][0]["preds"][s])["pairs"]
            table.append(row)
    # 부트스트랩: 정해 둔 비교만 (평가셋 G-test·G-time, 네 머리 평균 macro-F1)
    pairs = pairs or [("tfidf_lr", "bilstm_char"), ("tfidf_lr", "bilstm_bpe"), ("lstm_char", "bilstm_char"),
                      ("lstm_bpe", "bilstm_bpe"), ("cnn_char", "bilstm_char"), ("bilstm_char", "bigru_char"),
                      ("bilstm_bpe", "bilstm_bpe_ft"), ("bilstm_bpe", "bilstm_bpe_w2v"), ("bilstm_bpe_w2v", "bilstm_bpe_ft"),
                      ("bilstm_char", "transformer_char"), ("transformer_char", "transformer_char_mlm"),
                      ("transformer_bpe", "transformer_bpe_mlm"), ("transformer_char_mlm", "transformer_bpe_mlm"),
                      ("bilstm_char", "transformer_char_mlm"), ("bilstm_char", "transformer_bpe_mlm"),
                      ("tfidf_lr", "transformer_char_mlm"), ("tfidf_lr", "transformer_bpe_mlm"),
                      ("bigru_char", "transformer_bpe_mlm")]
    boots = []
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        for s in ("G-test", "G-time", "OOD-src", "OOD-news"):
            if s not in sets:
                continue
            items = sets[s]
            ids = [x["id"] for x in items]
            pa = [r["preds"][s] for r in runs[a] if r["ids"].get(s) == ids]
            pb = [r["preds"][s] for r in runs[b] if r["ids"].get(s) == ids]
            if pa and pb:
                boots.append({"set": s, "A": a, "B": b, **bootstrap(items, pa, pb, n_boot=n_boot)})
    ART.mkdir(parents=True, exist_ok=True)
    res = {"table": table, "bootstrap": boots}
    (ART / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (ART / "report.md").write_text(report_md(res), encoding="utf-8")
    log(f"[M4] 저장: {ART.relative_to(ROOT)}/results.json, report.md")
    return res


def report_md(res) -> str:
    L = ["# M4 언급 의미 분류 결과", "", "네 머리(유형·측면·방향·사실성) 평균 macro-F1, seed 평균±표준편차. 대조쌍은 정답이 다른 필드를 두 문장 모두 맞힌 짝 수.", ""]
    sets = []
    for r in res["table"]:
        if r["set"] not in sets:
            sets.append(r["set"])
    models = []
    for r in res["table"]:
        if r["model"] not in models:
            models.append(r["model"])
    cell = {(r["model"], r["set"]): r for r in res["table"]}
    L.append("| 모델 | " + " | ".join(sets) + " |")
    L.append("|---" * (len(sets) + 1) + "|")
    for m in models:
        cs = []
        for s in sets:
            r = cell.get((m, s))
            if not r:
                cs.append("")
            elif s == "contrast":
                cs.append(f"{r['mean_f1']:.3f} · 쌍 {r.get('contrast_pairs_ok', 0):.1f}/{r.get('contrast_pairs', 0)}")
            else:
                cs.append(f"{r['mean_f1']:.3f}±{r['mean_f1_sd']:.3f}")
        L.append(f"| {m} | " + " | ".join(cs) + " |")
    L += ["", "## 머리별 macro-F1 (G-test)", "", "| 모델 | 유형 | 측면 | 방향 | 사실성 | 네 머리 모두 맞음 |", "|---|---|---|---|---|---|"]
    for m in models:
        r = cell.get((m, "G-test"))
        if r:
            L.append(f"| {m} | {r['type_f1']:.3f} | {r['aspect_f1']:.3f} | {r['dir_f1']:.3f} | {r['fact_f1']:.3f} | {r['joint_acc']:.3f} |")
    if res["bootstrap"]:
        L += ["", "## 짝지은 부트스트랩 (문장 단위 2,000회, 네 머리 평균 macro-F1, seed 평균)", "",
              "| 평가셋 | A → B | A | B | 차이 | 95% 구간 | 판정 |", "|---|---|---|---|---|---|---|"]
        for b in res["bootstrap"]:
            j = "B가 나음" if b["lo"] > 0 else ("A가 나음" if b["hi"] < 0 else "차이 불확실")
            L.append(f"| {b['set']} | {b['A']} → {b['B']} | {b['A_s']:.3f} | {b['B_s']:.3f} | {b['diff']:+.3f} | "
                     f"[{b['lo']:+.3f}, {b['hi']:+.3f}] | {j} |")
    return "\n".join(L) + "\n"


def compare_tags(new_tag="t3", base_tag=None, test_sets=TEST_SETS, n_boot=2000, log=print) -> dict:
    """학습 데이터만 다른 두 결과(예: 기본 vs +train3)를 모델마다 짝지은 부트스트랩으로 비교 (평가셋은 같다)."""
    dirs = {t: ROOT / ("experiments_m4" + (f"_{t}" if t else "")) for t in (base_tag, new_tag)}
    _, va, te = load_data([], VAL_SET, test_sets, check_sealed=False)
    sets = {"G-dev": va, **te}

    def runs(d):
        out = defaultdict(list)
        for p in sorted(d.glob("*/s*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            out[r["model"]].append(r)
        return out

    A, B = runs(dirs[base_tag]), runs(dirs[new_tag])
    rows = []
    for m in [m for g in GROUPS.values() for m in g if m in A and m in B]:
        sa = {r["seed"] for r in A[m]} & {r["seed"] for r in B[m]}
        ra = sorted([r for r in A[m] if r["seed"] in sa], key=lambda r: r["seed"])
        rb = sorted([r for r in B[m] if r["seed"] in sa], key=lambda r: r["seed"])
        for s, items in sets.items():
            if s not in ra[0]["preds"] or s not in rb[0]["preds"]:
                continue
            b = bootstrap(items, [r["preds"][s] for r in ra], [r["preds"][s] for r in rb], n_boot=n_boot)
            rows.append({"model": m, "set": s, "seeds": len(sa), "n_train_A": ra[0]["n_train"], "n_train_B": rb[0]["n_train"], **b})
    out = ROOT / "artifacts" / f"m4_{new_tag}" / f"compare_vs_{base_tag or 'base'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# M4 학습 데이터 추가 효과: {base_tag or '기본'} → {new_tag}", "",
         "| 모델 | 평가셋 | 학습 언급 | 전 | 후 | 차이 | 95% 구간 | 판정 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        j = "나아짐" if r["lo"] > 0 else ("나빠짐" if r["hi"] < 0 else "불확실")
        L.append(f"| {r['model']} | {r['set']} | {r['n_train_A']}→{r['n_train_B']} | {r['A_s']:.3f} | {r['B_s']:.3f} | "
                 f"{r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {j} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"[M4 비교] {len(rows)}줄 -> {out.relative_to(ROOT)}")
    return {"rows": rows}


# ================================================================ 저장 · 불러오기 (앱에서 쓰기)
EXPORT = ROOT / "experiments_m4_export"


def export(name: str, seed: int = 42, train_sets=TRAIN_SETS, epochs=40, log=print) -> Path:
    """M4 모델 하나를 학습해 가중치까지 저장한다 -> experiments_m4_export/<모델>_s<seed>/ (앱의 '언급 의미' 단계가 읽는다)."""
    import pickle
    tr, va, _ = load_data(train_sets, VAL_SET, [])
    spec = model_specs()[name]
    m = make(name, epochs=epochs) if spec["cls"] == "nn" else make(name)
    m.fit(tr, va, seed=seed, log=log) if spec["cls"] == "nn" else m.fit(tr, va, seed=seed)
    out = EXPORT / f"{name}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"model": name, "seed": seed, "train_sets": list(train_sets), "n_train": len(tr),
            "val": score(va, m.predict(va)), "cls": spec["cls"]}
    if spec["cls"] == "nn":
        torch, _ = _torch()
        torch.save(m.net.state_dict(), out / "model.pt")
        meta.update(kind=m.kind, kw=m.kw, tok_path=str(Path(m.tok_path).relative_to(ROOT)))
    else:
        with open(out / "model.pkl", "wb") as f:      # 객체 대신 속성만 (python -m 으로 저장해도 불러올 수 있게)
            pickle.dump({"cls": spec["cls"], "state": m.__dict__}, f)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[M4 저장] {out}  G-dev mean-F1 {meta['val']['mean_f1']:.4f}")
    return out


def load_exported(path) -> object:
    """export()로 저장한 모델을 불러온다 (GPU가 없으면 CPU)."""
    import pickle
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta["cls"] != "nn":
        with open(path / "model.pkl", "rb") as f:
            d = pickle.load(f)
        m = SkModel.__new__(SkModel) if d["cls"] == "sk" else Majority()
        m.__dict__.update(d["state"])
        return m
    torch, _ = _torch()
    from .tokenizers import load_tokenizer
    m = NeuralModel(meta["kind"], "bpe", kw=meta["kw"], name=meta["model"])
    m.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m.tok = load_tokenizer(ROOT / meta["tok_path"].replace("\\", "/"))
    m.net = build_net(meta["kind"], len(m.tok), {h: len(v) for h, v in HEADS.items()}, meta["kw"]).to(m.dev)
    m.net.load_state_dict(torch.load(path / "model.pt", map_location=m.dev))
    m.net.eval()
    return m


def best_exported():
    """저장된 M4 중 G-dev 점수가 가장 높은 것의 폴더 (없으면 None)."""
    best = None
    for p in EXPORT.glob("*/meta.json"):
        v = json.loads(p.read_text(encoding="utf-8"))["val"]["mean_f1"]
        if best is None or v > best[0]:
            best = (v, p.parent)
    return best[1] if best else None


class Semantics:
    """문장과 언급 위치를 받아 언급마다 유형·측면·방향·사실성을 붙인다."""

    def __init__(self, path=None):
        self.path = Path(path) if path else best_exported()
        if self.path is None:
            raise FileNotFoundError("저장된 M4 모델이 없음: python -m macropath.m4 --export transformer_bpe_mlm")
        self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        self.model = load_exported(self.path)

    def __call__(self, text: str, mentions: list[dict]) -> list[dict]:
        if not mentions:
            return []
        items = []
        for m in mentions:
            mk, mp, ep, lf, rt = window(text, m["s"], m["e"])
            items.append({"marked": mk, "mpos": mp, "epos": ep, "left": lf, "right": rt,
                          "surface": text[m["s"]:m["e"]], "text": text, "y": {}})
        pr = self.model.predict(items)
        return [{h: str(pr[h][i]) for h in HEADS} for i in range(len(mentions))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="모델 이름 또는 묶음(classic vectors neural pretrained)")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true", help="학습 없이 보고서만 다시 만든다")
    ap.add_argument("--train_sets", nargs="*", default=TRAIN_SETS, help="학습 라벨 세트 (예: pilot train1 train2 train3)")
    ap.add_argument("--tag", default=None, help="결과 폴더 꼬리표 (experiments_m4_<tag>)")
    ap.add_argument("--export", default=None, metavar="MODEL", help="이 모델을 학습해 가중치까지 저장 (앱용, --seeds 첫 값)")
    ap.add_argument("--compare", default=None, metavar="BASE", help="--tag 결과를 이 꼬리표 결과와 비교 ('base' = 꼬리표 없음)")
    a = ap.parse_args()
    use_tag(a.tag)
    if a.export:
        export(a.export, a.seeds[0], a.train_sets, a.epochs)
    elif a.compare:
        compare_tags(a.tag, None if a.compare == "base" else a.compare)
    elif a.report:
        report()
    else:
        names = []
        for m in a.models or list(GROUPS):
            names += GROUPS.get(m, [m])
        run(names, a.seeds, train_sets=a.train_sets, epochs=a.epochs, force=a.force)
