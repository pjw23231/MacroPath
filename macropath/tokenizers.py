"""토크나이저 (RQ1). 모두 이 프로젝트 말뭉치로 직접 학습하며, 사전학습 가중치는 쓰지 않는다.

- CharTokenizer : 음절(글자) 단위. 라벨 정렬이 가장 단순하다.
- BPETokenizer  : SentencePiece BPE를 의사록 말뭉치로 직접 학습. 어절보다 짧고 글자보다 긴 단위.
두 토크나이저 모두 encode(text) -> (ids, offsets) 를 돌려준다. offsets[i] = i번째 토큰이 덮는 글자 구간 [s, e).
관계 분류(M3)용 표지 문자 ⟪ ⟫ ⟨ ⟩ 는 항상 독립 토큰이다.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Tuple

PAD, UNK, CLS = "<pad>", "<unk>", "<cls>"
MARKERS = ["⟪", "⟫", "⟨", "⟩"]   # head 시작/끝, tail 시작/끝


class CharTokenizer:
    kind = "char"

    def __init__(self, itos: List[str]):
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}

    @classmethod
    def train(cls, texts: Iterable[str], min_freq: int = 3):
        c = Counter()
        for t in texts:
            c.update(t)
        chars = [ch for ch, n in c.most_common() if n >= min_freq and ch not in MARKERS]
        return cls([PAD, UNK, CLS] + MARKERS + chars)

    def encode(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        ids = [self.stoi.get(ch, 1) for ch in text]
        return ids, [(i, i + 1) for i in range(len(text))]

    def __len__(self):
        return len(self.itos)

    def save(self, path: Path):
        Path(path).write_text(json.dumps({"kind": "char", "itos": self.itos}, ensure_ascii=False), encoding="utf-8")


class BPETokenizer:
    kind = "bpe"

    def __init__(self, model_file: str):
        import sentencepiece as spm
        self.model_file = str(model_file)
        self.sp = spm.SentencePieceProcessor(model_proto=Path(self.model_file).read_bytes())
        # id 0..: sentencepiece 내부 id 그대로 사용 (pad=0, unk=1 로 학습)

    @classmethod
    def train(cls, texts: Iterable[str], out_prefix: str, vocab_size: int = 8000):
        import sentencepiece as spm
        tmp = Path(out_prefix + ".train.txt")
        tmp.write_text("\n".join(texts), encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(tmp), model_prefix=out_prefix, vocab_size=vocab_size, model_type="bpe",
            character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,
            user_defined_symbols=[CLS] + MARKERS, input_sentence_size=300000, shuffle_input_sentence=True)
        tmp.unlink(missing_ok=True)
        return cls(out_prefix + ".model")

    def encode(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        try:  # sentencepiece >= 0.2.1
            pieces = self.sp.encode(text, return_type="proto")
        except (TypeError, ValueError):
            pieces = self.sp.encode(text, out_type="immutable_proto")
        # proto의 begin/end는 UTF-8 바이트 위치다 -> 글자 위치로 바꾼다
        b2c, pos = [], 0
        for ci, ch in enumerate(text):
            b2c.extend([ci] * len(ch.encode("utf-8")))
        b2c.append(len(text))
        ids, offs = [], []
        for p in pieces.pieces:
            ids.append(p.id)
            s, e = b2c[min(p.begin, len(b2c) - 1)], b2c[min(p.end, len(b2c) - 1)]
            # '▁' (공백)로 시작하는 조각은 실제 글자 구간에서 앞 공백을 뺀다
            while s < e and text[s] == " ":
                s += 1
            offs.append((s, max(s, e)))
        return ids, offs

    @property
    def cls_id(self):
        return self.sp.piece_to_id(CLS)

    def __len__(self):
        return self.sp.get_piece_size()

    def save(self, path: Path):
        Path(path).write_text(json.dumps({"kind": "bpe", "model_file": Path(self.model_file).name}), encoding="utf-8")


def load_tokenizer(path: Path):
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["kind"] == "char":
        return CharTokenizer(d["itos"])
    return BPETokenizer(str(path.parent / d["model_file"]))


def cls_id(tok) -> int:
    return tok.stoi[CLS] if isinstance(tok, CharTokenizer) else tok.cls_id
