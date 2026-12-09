"""초벌 라벨 레코드 -> M1/M2/M3 학습 샘플."""
from __future__ import annotations

import random
from typing import Dict, List

from .lexicon import VAR_LIST

DIR_TYPES = ["UP", "DOWN", "FLAT"]
ENT_TYPES = [f"VAR_{v}" for v in VAR_LIST] + [f"DIR_{d}" for d in DIR_TYPES]
TAGS = ["O"] + [f"{p}-{t}" for t in ENT_TYPES for p in ("B", "I")]
TAG2ID = {t: i for i, t in enumerate(TAGS)}
MODALITIES = ["FACT", "FORECAST", "CONDITION", "OTHER"]
REL_LABELS = ["NONE", "FWD", "BWD"]

# 국내/해외 구분. 유가·미국금리는 그 자체가 해외 변수라 항상 해외로 둔다.
REGIONS = ["국내", "해외"]
FIXED_REGION = {"유가": "해외", "미국금리": "해외"}


def region_of(m: Dict) -> str:
    return FIXED_REGION.get(m["var"]) or m.get("region") or "국내"


def pairable(a: Dict, b: Dict) -> bool:
    """관계를 판단할 언급 쌍인가: 변수가 다르거나, 같은 변수라도 지역이 다르면 (예: 엔화 → 원/달러 환율)."""
    return a["var"] != b["var"] or region_of(a) != region_of(b)


def node_name(var: str, region: str = "국내") -> str:
    """그래프 노드 이름. 해외 언급은 '해외 경기'처럼 별도 노드 (유가·미국금리는 이름 그대로)."""
    if var in FIXED_REGION or region != "해외":
        return var
    return f"해외 {var}"


def char_spans(rec: Dict) -> List[tuple]:
    """(s, e, type) 개체 구간 목록 (글자 단위). 방향 단서가 변수 언급과 겹치면 버린다."""
    spans = [(m["s"], m["e"], f"VAR_{m['var']}") for m in rec["mentions"]]
    for m in rec["mentions"]:
        if m.get("ds") is not None and m.get("dir") in DIR_TYPES:
            s, e = m["ds"], m["de"]
            if not any(not (e <= a or s >= b) for a, b, _ in spans):
                spans.append((s, e, f"DIR_{m['dir']}"))
    return sorted(spans)


def tags_for_offsets(offsets, spans) -> List[int]:
    """토큰 구간(offsets)에 BIO 태그 id를 붙인다. 개체 시작을 처음 덮는 토큰이 B."""
    tags = [0] * len(offsets)
    for s, e, typ in spans:
        first = True
        for i, (a, b) in enumerate(offsets):
            if b <= s or a >= e or a == b:
                continue
            tags[i] = TAG2ID[("B-" if first else "I-") + typ]
            first = False
    return tags


def decode_spans(text: str, offsets, tag_ids) -> List[tuple]:
    """BIO 태그 id -> (s, e, type) 글자 구간."""
    spans, cur = [], None
    for (a, b), t in zip(offsets, tag_ids):
        tag = TAGS[t]
        if tag == "O" or a == b:
            if cur:
                spans.append(cur)
                cur = None
            continue
        p, typ = tag[:1], tag[2:]
        if p == "B" or cur is None or cur[2] != typ:
            if cur:
                spans.append(cur)
            cur = [a, b, typ]
        else:
            cur[1] = b
    if cur:
        spans.append(cur)
    return [tuple(x) for x in spans]


def marked_text(text: str, h: Dict, t: Dict) -> tuple[str, int, int]:
    """head를 ⟪⟫, tail을 ⟨⟩로 감싼 문장과 두 시작 표지의 글자 위치."""
    ins = sorted([(h["s"], "⟪"), (h["e"], "⟫"), (t["s"], "⟨"), (t["e"], "⟩")], key=lambda x: (x[0], x[1] in "⟫⟩"))
    out, prev, hpos, tpos, shift = [], 0, None, None, 0
    for pos, mk in ins:
        out.append(text[prev:pos])
        if mk == "⟪":
            hpos = pos + shift
        if mk == "⟨":
            tpos = pos + shift
        out.append(mk)
        shift += 1
        prev = pos
    out.append(text[prev:])
    return "".join(out), hpos, tpos


def relation_samples(records: List[Dict], none_ratio: float = 2.0, seed: int = 0) -> List[Dict]:
    """M3 샘플. NONE이 압도적으로 많으므로 원인 관계 수의 none_ratio배까지만 남긴다."""
    rng = random.Random(seed)
    pos, neg = [], []
    for r in records:
        ms = r["mentions"]
        for rel in r["relations"]:
            h, t = ms[rel["h"]], ms[rel["t"]]
            txt, hp, tp = marked_text(r["text"], h, t)
            item = {"sid": r["sid"], "text": txt, "hpos": hp, "tpos": tp, "label": REL_LABELS.index(rel["label"])}
            (neg if rel["label"] == "NONE" else pos).append(item)
    rng.shuffle(neg)
    return pos + neg[: int(len(pos) * none_ratio)]
