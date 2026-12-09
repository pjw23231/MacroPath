"""M1/M2/M3 학습·평가. 한 번 실행 = 실험 1개 = experiments/ 아래 폴더 1개.

    python -m macropath.train --task m1 --encoder bilstm --tokenizer char
    python -m macropath.train --task m3 --encoder transformer --tokenizer bpe --max_train 40000

평가 세트
  test_silver  : 문서 단위로 나눈 test 문서의 초벌 라벨 (규칙을 얼마나 재현하는가)
  test_holdout : 학습에서 완전히 뺀 표면형이 든 문장 (사전을 넘어서는가, RQ3)  — M1만
  test_gold    : 사람이 검수한 정답 (data/gold/gold.jsonl 이 있으면)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from seqeval.metrics import f1_score as seq_f1
from seqeval.metrics import classification_report as seq_report
from sklearn.metrics import accuracy_score, f1_score

from .data import ROOT, load_split, resolve_dir, tokenizer_dir
from .models import RelationClassifier, SentenceClassifier, Tagger, n_params
from .tasks import MODALITIES, REL_LABELS, TAGS, char_spans, decode_spans, relation_samples, tags_for_offsets
from .tokenizers import cls_id, load_tokenizer

EXP = ROOT / "experiments"


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- batching
def batches(items, bs, shuffle, rng=None):
    idx = list(range(len(items)))
    if shuffle:
        (rng or random).shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [items[j] for j in idx[i:i + bs]]


def pad(seqs):
    """id 시퀀스 묶음 -> (패딩된 텐서, 마스크, 길이). 패딩 id는 0."""
    T = max(len(s) for s in seqs)
    x = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    lens = torch.tensor([len(s) for s in seqs])
    return x, torch.arange(T)[None] < lens[:, None], lens


# ---------------------------------------------------------------- encoding per task
def enc_m1(tok, rec, max_len):
    ids, offs = tok.encode(rec["text"])
    ids, offs = ids[:max_len], offs[:max_len]
    return {"ids": ids, "offs": offs, "y": tags_for_offsets(offs, char_spans(rec)), "rec": rec}


def enc_m2(tok, rec, max_len):
    ids, _ = tok.encode(rec["text"])
    return {"ids": [cls_id(tok)] + ids[: max_len - 1], "y": MODALITIES.index(rec["modality"])}


def enc_m3(tok, item, max_len):
    ids, offs = tok.encode(item["text"])
    hp = next((i for i, (a, b) in enumerate(offs) if a <= item["hpos"] < max(b, a + 1)), 0)
    tp = next((i for i, (a, b) in enumerate(offs) if a <= item["tpos"] < max(b, a + 1)), 0)
    if hp >= max_len or tp >= max_len:
        return None
    return {"ids": ids[:max_len], "hp": hp, "tp": tp, "y": item["label"]}


def build(task, tok, records, max_len, none_ratio=2.0, seed=0):
    if task == "m1":
        return [enc_m1(tok, r, max_len) for r in records]
    if task == "m2":
        return [enc_m2(tok, r, max_len) for r in records]
    out = [enc_m3(tok, it, max_len) for it in relation_samples(records, none_ratio, seed)]
    return [x for x in out if x]


# ---------------------------------------------------------------- forward / predict
def forward(model, task, b, dev):
    x, mask, lens = pad([e["ids"] for e in b])
    x, mask = x.to(dev), mask.to(dev)
    if task == "m3":
        return model(x, mask, lens, torch.tensor([e["hp"] for e in b], device=dev),
                     torch.tensor([e["tp"] for e in b], device=dev))
    return model(x, mask, lens)


@torch.no_grad()
def predict(model, task, items, dev, bs=128):
    model.eval()
    preds = []
    for b in batches(items, bs, False):
        logits = forward(model, task, b, dev)
        if task == "m1":
            p = logits.argmax(-1).cpu()
            preds += [p[i, :len(e["ids"])].tolist() for i, e in enumerate(b)]
        else:
            preds += logits.argmax(-1).cpu().tolist()
    return preds


def evaluate(task, items, preds):
    if task == "m1":
        gold = [[TAGS[t] for t in e["y"]] for e in items]
        pred = [[TAGS[t] for t in p] for p in preds]
        rep = seq_report(gold, pred, output_dict=True, zero_division=0)
        return {"micro_f1": seq_f1(gold, pred, zero_division=0),
                "macro_f1": seq_f1(gold, pred, average="macro", zero_division=0),
                "per_type": {k: round(v["f1-score"], 4) for k, v in rep.items() if "avg" not in k}}
    gold = [e["y"] for e in items]
    names = MODALITIES if task == "m2" else REL_LABELS
    out = {"accuracy": accuracy_score(gold, preds), "macro_f1": f1_score(gold, preds, average="macro"),
           "per_class": dict(zip(names, map(lambda v: round(float(v), 4),
                                            f1_score(gold, preds, average=None, labels=range(len(names))))))}
    if task == "m3":  # 원인 관계(FWD/BWD)만의 micro-F1
        out["causal_f1"] = f1_score(gold, preds, labels=[1, 2], average="micro", zero_division=0)
    return out


# ---------------------------------------------------------------- main
def run(task="m1", encoder="bilstm", tokenizer="char", seed=42, epochs=8, bs=64, lr=None, max_len=200,
        max_train=None, hidden=None, layers=2, patience=2, tag="", verbose=True, min_epochs=4, o_weight=0.3,
        emb_init=None, exp_root=None, data_dir=None, init_from=None, train_file=None, val_file=None,
        repeat=1, mix_silver=0, init_encoder=None):
    """data_dir: 학습·검증·시험 데이터 폴더 (기본 data/processed = v1·v2와 같음, v3는 data/processed_v3).
    토크나이저도 그 폴더에 맞춰 고른다. 기본 폴더가 아니면 봉인 문서가 섞였는지 학습 전에 검사한다.

    미세조정 (v3 라벨):
      init_from  : 이 실험 폴더의 best.pt에서 시작 (모델 구조·토크나이저도 그 실험 것을 쓴다)
      train_file : 학습 문장 파일 (data/finetune_v3/train.jsonl), repeat번 반복해 넣는다
      val_file   : 검증 파일 (data/finetune_v3/val.jsonl = G-dev, 모델 선택용 평가셋)
      mix_silver : data_dir의 초벌 라벨 학습 문장을 이만큼 섞는다 (원래 실력을 잊지 않도록)

    사전학습 인코더 (BERT식 MLM, macropath.pretrain):
      init_encoder : experiments_pretrain/mlm_{char,bpe} — Transformer 인코더 가중치·크기·토크나이저를 그대로 쓴다"""
    seed_all(seed)
    dev = device()
    icfg = None
    if init_from:
        icfg = json.loads((Path(init_from) / "config.json").read_text(encoding="utf-8"))
        task, encoder, tokenizer = icfg["task"], icfg["encoder"], icfg["tokenizer"]
        data_dir = data_dir or icfg.get("data_dir")
    tok_path = (ROOT / icfg["tok_path"]) if icfg and icfg.get("tok_path") else tokenizer_dir(data_dir) / f"{tokenizer}.json"
    pcfg = None
    if init_encoder:
        pcfg = json.loads((Path(init_encoder) / "config.json").read_text(encoding="utf-8"))
        assert encoder == "transformer" and pcfg["tokenizer"] == tokenizer, "사전학습 인코더는 같은 토크나이저의 transformer에만"
        tok_path = ROOT / pcfg["tok_path"]
    tok = load_tokenizer(tok_path)
    from .data import read_jsonl
    if train_file:
        train_recs = read_jsonl(resolve_dir(train_file)) * repeat
        if mix_silver:
            train_recs += load_split("train", mix_silver, seed, data_dir)
        val_recs = read_jsonl(resolve_dir(val_file)) if val_file else load_split("val", 3000, seed, data_dir)
    else:
        train_recs = load_split("train", max_train, seed, data_dir)
        val_recs = load_split("val", 3000, seed, data_dir)
    if data_dir or train_file:
        from .sealed import assert_no_sealed
        assert_no_sealed(train_recs, "train")
        if not val_file:          # val_file(G-dev)은 모델 선택용 봉인 평가셋이라 검사하지 않는다
            assert_no_sealed(val_recs, "val")
    if task == "m1":
        train_recs = [r for r in train_recs if r["mentions"]] + [r for r in train_recs if not r["mentions"]][: len(train_recs) // 5]
    tr = build(task, tok, train_recs, max_len, seed=seed)
    va = build(task, tok, val_recs, max_len, seed=seed)
    n_out = len(TAGS) if task == "m1" else len(MODALITIES) if task == "m2" else len(REL_LABELS)
    hidden = hidden or (128 if encoder == "bilstm" else 192)
    kw = dict(kind=encoder, hidden=hidden, emb=128, layers=layers, heads=4, ff=hidden * 4,
              dropout=0.2 if encoder == "bilstm" else 0.1, max_len=max_len + 8)
    if icfg:
        kw = icfg["model_kw"]
    if pcfg:
        kw = dict(kind="transformer", **pcfg["model_kw"])
    if encoder == "transformer" and not icfg and not pcfg:
        if emb_init is None:
            emb_init = os.environ.get("MACROPATH_EMB_INIT") == "1"
        kw["emb_init"] = bool(emb_init)   # config.json의 model_kw에 남는다 -> 어떤 초기화로 학습했는지 추적 가능
    Model = Tagger if task == "m1" else SentenceClassifier if task == "m2" else RelationClassifier
    model = Model(len(tok), n_out, **kw).to(dev)
    if init_from:
        model.load_state_dict(torch.load(Path(init_from) / "best.pt", map_location=dev))
    if pcfg:
        model.enc.load_state_dict(torch.load(Path(init_encoder) / "encoder.pt", map_location=dev))
        lr = lr or 2e-4
    lr = lr or ((3e-4 if init_from else 1e-3) if encoder == "bilstm" else 5e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * ((len(tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(total, 1), pct_start=0.1)
    # M1은 토큰의 90% 이상이 O라서, 그대로 두면 '전부 O'로 수렴한 채 멈추기 쉽다 -> O 가중치를 낮춘다
    if task == "m1":
        w = torch.ones(n_out, device=dev)
        w[0] = o_weight
        loss_fn = nn.CrossEntropyLoss(weight=w, ignore_index=-100)
    else:
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    name = f"{task}_{encoder}_{tokenizer}_s{seed}" + (f"_{tag}" if tag else "")
    out = (Path(exp_root) if exp_root else EXP) / name
    out.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)
    log(f"[{name}] device={dev} train={len(tr):,} val={len(va):,} params={n_params(model):,} vocab={len(tok):,}")

    rng = random.Random(seed)
    best, bad, hist, t0 = -1, 0, [], time.time()
    if init_from:   # 시작 모델의 검증 점수를 기준으로: 미세조정이 나빠지기만 하면 시작 모델을 그대로 남긴다
        m0 = evaluate(task, va, predict(model, task, va, dev))
        best = m0["micro_f1" if task == "m1" else "macro_f1"]
        torch.save(model.state_dict(), out / "best.pt")
        hist.append({"epoch": 0, "loss": None, "val": best, "sec": 0.0})
        log(f"  ep0 (시작 모델) val {best:.4f}")
    key = "micro_f1" if task == "m1" else "macro_f1"
    for ep in range(1, epochs + 1):
        model.train()
        tot = n = 0
        for b in batches(tr, bs, True, rng):
            logits = forward(model, task, b, dev)
            if task == "m1":
                T = logits.size(1)
                y = torch.full((len(b), T), -100, dtype=torch.long)
                for i, e in enumerate(b):
                    y[i, :len(e["y"])] = torch.tensor(e["y"])
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.to(dev).reshape(-1))
            else:
                loss = loss_fn(logits, torch.tensor([e["y"] for e in b], device=dev))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item(); n += 1
        m = evaluate(task, va, predict(model, task, va, dev))
        hist.append({"epoch": ep, "loss": tot / max(n, 1), "val": m[key], "sec": time.time() - t0})
        log(f"  ep{ep} loss {tot/max(n,1):.4f} val {key} {m[key]:.4f} ({time.time()-t0:.0f}s)")
        if m[key] > best:
            best, bad = m[key], 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= patience and ep >= min_epochs:   # 초반 정체 구간에서 멈추지 않도록 최소 epoch 보장
                break
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    cfg = {"task": task, "encoder": encoder, "tokenizer": tokenizer, "seed": seed, "model_kw": kw, "n_out": n_out,
           "max_len": max_len, "params": n_params(model), "train_items": len(tr), "train_sec": time.time() - t0,
           "device": str(dev),
           "data_dir": _rel(resolve_dir(data_dir)) if data_dir else None, "tok_path": _rel(tok_path),
           # 재현용 학습 설정 (어블레이션 비교 시 무엇을 바꿨는지 남긴다)
           "train_kw": {"lr": lr, "epochs": epochs, "epochs_run": len(hist), "bs": bs, "patience": patience,
                        "min_epochs": min_epochs, "o_weight": o_weight if task == "m1" else None,
                        "max_train": max_train},
           "finetune": {"init_from": _rel(init_from), "train_file": train_file, "val_file": val_file,
                        "repeat": repeat, "mix_silver": mix_silver} if init_from or train_file else None,
           "init_encoder": _rel(init_encoder) if init_encoder else None}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")

    results = {"val_best": best}
    test = build(task, tok, load_split("test", None, seed, data_dir), max_len, seed=seed)
    results["test_silver"] = evaluate(task, test, predict(model, task, test, dev))
    if task == "m1":
        ho = build(task, tok, load_split("holdout", None, seed, data_dir), max_len, seed=seed)
        if ho:
            results["test_holdout"] = evaluate(task, ho, predict(model, task, ho, dev))
            results["test_holdout"]["n"] = len(ho)
    gold_path = ROOT / "data" / "gold" / "gold.jsonl"
    if gold_path.exists():
        gold = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        g = build(task, tok, gold, max_len, none_ratio=1e9, seed=seed)
        if g:
            results["test_gold"] = evaluate(task, g, predict(model, task, g, dev))
            results["test_gold"]["n"] = len(g)
    (out / "metrics.json").write_text(json.dumps({**cfg, **results}, ensure_ascii=False, indent=1), encoding="utf-8")
    ts = results["test_silver"]
    log(f"[{name}] TEST(silver) " + ", ".join(f"{k} {v:.4f}" for k, v in ts.items() if isinstance(v, float))
        + (f" | HOLDOUT micro-F1 {results['test_holdout']['micro_f1']:.4f}" if "test_holdout" in results else ""))
    return results


def _rel(p):
    """설정에 남길 경로: 프로젝트 기준 상대 경로 (Windows·Linux 어디서든 같은 값)."""
    if p is None:
        return None
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def load_model(run_dir):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    # v3부터 config에 tok_path가 남는다. 옛 실행(v1·v2)은 기본 토크나이저 폴더.
    tp = cfg.get("tok_path")
    tok = load_tokenizer(ROOT / tp if tp else ROOT / "data" / "tokenizers" / f"{cfg['tokenizer']}.json")
    Model = {"m1": Tagger, "m2": SentenceClassifier, "m3": RelationClassifier}[cfg["task"]]
    m = Model(len(tok), cfg["n_out"], **cfg["model_kw"])
    m.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    m.eval()
    return m, tok, cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="m1", choices=["m1", "m2", "m3"])
    p.add_argument("--encoder", default="bilstm", choices=["bilstm", "transformer"])
    p.add_argument("--tokenizer", default="char", choices=["char", "bpe"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--max_train", type=int, default=None)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--tag", default="")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--min_epochs", type=int, default=4)
    p.add_argument("--emb_init", action="store_true", help="Transformer 임베딩 초기화 std=d^-0.5 (V3.1)")
    p.add_argument("--exp_root", default=None, help="저장 폴더 (기본 experiments, 어블레이션은 experiments_ablation)")
    p.add_argument("--data_dir", default=None, help="데이터 폴더 (기본 data/processed, v3는 data/processed_v3)")
    p.add_argument("--init_from", default=None, help="미세조정: 시작할 실험 폴더 (과제·모델·토크나이저도 그대로)")
    p.add_argument("--train_file", default=None, help="미세조정 학습 파일 (data/finetune_v3/train.jsonl)")
    p.add_argument("--val_file", default=None, help="미세조정 검증 파일 (data/finetune_v3/val.jsonl)")
    p.add_argument("--repeat", type=int, default=1, help="미세조정 학습 파일을 몇 번 반복해 넣을지")
    p.add_argument("--mix_silver", type=int, default=0, help="초벌 라벨 학습 문장을 이만큼 섞음")
    p.add_argument("--init_encoder", default=None, help="BERT식 사전학습 인코더 폴더 (experiments_pretrain/mlm_char)")
    a = p.parse_args()
    run(a.task, a.encoder, a.tokenizer, a.seed, a.epochs, a.bs, lr=a.lr, max_train=a.max_train, hidden=a.hidden, layers=a.layers,
        tag=a.tag, patience=a.patience, min_epochs=a.min_epochs, emb_init=True if a.emb_init else None,
        exp_root=a.exp_root, data_dir=a.data_dir, init_from=a.init_from, train_file=a.train_file,
        val_file=a.val_file, repeat=a.repeat, mix_silver=a.mix_silver, init_encoder=a.init_encoder)
    # Windows + CUDA에서는 정상 종료 직후 파이썬 정리 단계에서 프로세스가 비정상 종료 코드를 내는 경우가 있다.
    # 결과(best.pt, config/history/metrics.json)는 위에서 이미 모두 저장했으므로, 정리 단계를 건너뛰고 0으로 끝낸다.
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
