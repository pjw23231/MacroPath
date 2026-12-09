"""데이터 파이프라인: 원문 -> 문장 말뭉치 -> 초벌 라벨 -> 문서 단위 분할 -> 토크나이저 학습.

    python -m macropath.data --raw data/raw/bok_minutes_raw.json.gz

결과 (data/processed/):
  corpus.jsonl    모든 문장 + 초벌 라벨 + 날짜 (인과 그래프 구축에 사용)
  train/val/test.jsonl   문서 단위 8:1:1 분할 (같은 회의의 문장이 섞이지 않음)
  holdout.jsonl   학습에서 완전히 뺀 표면형이 들어간 문장 (RQ3: 사전을 넘어서는가)
  stats.json      말뭉치 통계
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

# RQ3: 학습에서 완전히 숨길 표면형. 모델이 문맥만으로 이 표현의 변수 유형을 맞히는지 본다.
HOLDOUT_SURFACES = ["인플레이션", "국고채 금리", "설비투자", "집값", "코스피", "취업자수", "원자재 가격"]


def load_raw_bundle(path: Path) -> list[dict]:
    """브라우저에서 만든 묶음 파일: {"pdf_docs": [...], "hwp_docs": [{..., b64}]} -> 줄 단위 문서 목록."""
    from .hwp import extract_text
    with gzip.open(path, "rt", encoding="utf-8") as f:
        bundle = json.load(f)
    docs = list(bundle["pdf_docs"])
    bad = 0
    for h in bundle.get("hwp_docs", []):
        try:
            paras = extract_text(base64.b64decode(h["b64"]))
        except Exception:  # noqa: BLE001
            bad += 1
            continue
        # HWP는 문단 단위라 줄바꿈 복원이 필요 없다: 문단 하나를 한 줄로 넣는다.
        # 옛 의사록은 문장이 '…하였음'처럼 마침표 없이 끝나므로 문단 끝에 마침표를 붙여 문장 경계를 살린다.
        paras = [p if p.endswith((".", ":", ")")) else p + "." for p in paras]
        docs.append({"nttId": h["nttId"], "title": h["title"], "reg": h.get("reg"), "source": "hwp",
                     "pages": [paras]})
    if bad:
        print(f"[warn] HWP 파싱 실패 {bad}건")
    return docs


def write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path, limit=None):
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            out.append(json.loads(line))
    return out


def resolve_dir(d) -> Path:
    """데이터 폴더: 없으면 data/processed, 상대 경로는 프로젝트 폴더 기준 (노트북 폴더에서 실행해도 같은 곳)."""
    if not d:
        return PROC
    d = Path(d)
    return d if d.is_absolute() else ROOT / d


def load_split(name: str, limit=None, seed=0, data_dir=None):
    """data_dir 없으면 v1·v2 기본 폴더(data/processed). v3는 data/processed_v3."""
    rows = read_jsonl(resolve_dir(data_dir) / f"{name}.jsonl")
    if limit and len(rows) > limit:
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
    return rows


def tokenizer_dir(data_dir=None) -> Path:
    """데이터 폴더에 맞는 토크나이저 폴더: 기본 폴더면 data/tokenizers, 아니면 그 폴더 안 tokenizers (prepare와 같은 규칙)."""
    d = resolve_dir(data_dir)
    return ROOT / "data" / "tokenizers" if d.resolve() == PROC.resolve() else d / "tokenizers"


def prepare(raw_path: Path, seed: int = 42, bpe_vocab: int = 8000, retrain_tokenizers: bool = False,
            seg: str = "v2", out: Path | None = None, exclude_sealed: bool = False):
    """seg/out/exclude_sealed 기본값은 v1·v2와 같은 동작. v3는 seg='v3', out=data/processed_v3, exclude_sealed=True."""
    out = Path(out) if out else PROC
    out.mkdir(parents=True, exist_ok=True)
    from .corpus import build_corpus
    from .silver import label_sentence
    from .tokenizers import BPETokenizer, CharTokenizer

    docs = load_raw_bundle(raw_path)
    print(f"[docs] {len(docs)}개 문서")
    rows = build_corpus(docs, seg=seg)
    # 같은 문장이 여러 회의록에 반복되는 경우(정형 문구 등): 한 번만 남긴다 -> 분할 간 누수와 그래프 지지 수 부풀림 방지
    seen, dedup = set(), []
    for r in sorted(rows, key=lambda r: (r["meeting_date"] or "", r["sid"])):
        if r["text"] not in seen:
            seen.add(r["text"])
            dedup.append(r)
    print(f"[corpus] {len(rows):,}개 문장 -> 중복 제거 {len(dedup):,}개")
    rows = dedup
    for r in rows:
        r.update(label_sentence(r["text"]))
    write_jsonl(rows, out / "corpus.jsonl")

    # 봉인 평가 문서는 학습·검증·테스트 어디에도 넣지 않는다 (corpus.jsonl에는 남겨 라벨링 대기열에 쓴다)
    sealed = set()
    if exclude_sealed:
        from .sealed import sealed_doc_ids
        sealed = sealed_doc_ids()
        assert sealed, "봉인 목록(data/sealed/sealed_docs.json)이 없습니다. 먼저 python -m macropath.sealed select"
        n0 = len(rows)
        rows = [r for r in rows if r["doc_id"] not in sealed]
        print(f"[sealed] 봉인 문서 {len(sealed)}개의 {n0 - len(rows):,}문장을 학습 데이터에서 뺌")

    # 문서 단위 분할
    doc_ids = sorted({r["doc_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(doc_ids)
    n = len(doc_ids)
    split_of = {d: ("train" if i < 0.8 * n else "val" if i < 0.9 * n else "test") for i, d in enumerate(doc_ids)}
    parts = {"train": [], "val": [], "test": [], "holdout": []}
    for r in rows:
        if any(s in r["text"] for s in HOLDOUT_SURFACES):
            parts["holdout"].append(r)
        else:
            parts[split_of[r["doc_id"]]].append(r)
    for k, v in parts.items():
        write_jsonl(v, out / f"{k}.jsonl")

    # 토크나이저: 학습 문장으로만 (홀드아웃 표면형이 BPE 어휘에 직접 들어가지 않도록)
    # 기본 폴더(data/processed) 밖에 만들 때는 토크나이저도 그 폴더 안에 따로 만든다 -> 봉인 문서 글자가 어휘에 섞이지 않음
    tok_dir = ROOT / "data" / "tokenizers" if out == PROC else out / "tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)
    train_texts = [r["text"] for r in parts["train"]]
    # 이미 학습된 모델이 쓰는 토크나이저를 덮어쓰지 않는다 (다시 만들려면 --retrain_tokenizers)
    if retrain_tokenizers or not (tok_dir / "char.json").exists():
        CharTokenizer.train(train_texts).save(tok_dir / "char.json")
    if retrain_tokenizers or not (tok_dir / "bpe.json").exists():
        BPETokenizer.train(train_texts, str(tok_dir / "bpe"), vocab_size=bpe_vocab).save(tok_dir / "bpe.json")

    # 통계
    var_c, dir_c, mod_c, rel_c, years = Counter(), Counter(), Counter(), Counter(), Counter()
    for r in rows:
        years[r["year"]] += 1
        mod_c[r["modality"]] += 1
        for m in r["mentions"]:
            var_c[m["var"]] += 1
            dir_c[m["dir"]] += 1
        for rel in r["relations"]:
            rel_c[rel["label"]] += 1
    stats = {"docs": len(docs), "sentences": len(rows), "split_sentences": {k: len(v) for k, v in parts.items()},
             "split_docs": Counter(split_of.values()), "with_mentions": sum(1 for r in rows if r["mentions"]),
             "variables": dict(var_c.most_common()), "directions": {str(k): v for k, v in dir_c.items()},
             "modality": dict(mod_c), "relations": dict(rel_c), "years": dict(sorted(years.items(), key=lambda x: str(x[0]))),
             "holdout_surfaces": HOLDOUT_SURFACES, "seg": seg, "excluded_sealed_docs": len(sealed)}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("docs", "sentences", "split_sentences", "with_mentions", "relations")},
                     ensure_ascii=False))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(ROOT / "data" / "raw" / "bok_minutes_raw.json.gz"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retrain_tokenizers", action="store_true")
    p.add_argument("--seg", choices=["v2", "v3"], default="v2", help="문장 분할 판 (v3: 제목·서식 분리)")
    p.add_argument("--out", default=None, help="출력 폴더 (기본 data/processed). v3는 data/processed_v3 권장")
    p.add_argument("--exclude_sealed", action="store_true", help="봉인 평가 문서를 학습·검증·테스트에서 뺀다")
    a = p.parse_args()
    prepare(Path(a.raw), a.seed, retrain_tokenizers=a.retrain_tokenizers, seg=a.seg,
            out=Path(a.out) if a.out else None, exclude_sealed=a.exclude_sealed)
