"""의사록 원문(PDF에서 뽑은 줄 단위 텍스트) -> 문장 말뭉치.

1) 줄바꿈 복원: PDF는 줄 끝에서 단어를 자르기도 한다 ("높|다고", "인|상이").
   말뭉치 자체에서 어절 빈도를 세어, 줄 경계에서 두 조각을 붙인 어절이
   실제로 자주 쓰이는 어절이면 붙이고, 아니면 띄운다 (비지도 학습).
2) 문장 분리: '~음.', '~다.', '~습니다.' 와 '□' 글머리표 기준.
3) 메타데이터: 회의일(제목에서), 등록일(공개일), 문서 ID — v2(시장 데이터 연결)에 필요.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

PAGE_NO = re.compile(r"^-\s*\d+\s*-$")
INLINE_PAGE_NO = re.compile(r"\s-\s?\d{1,3}\s?-\s")
HANGUL = re.compile(r"[가-힣]")
# 줄 앞에 오면 앞 어절에 붙는 것이 거의 확실한 조사/어미 조각
ATTACH_START = re.compile(r"^(은|는|이|가|을|를|의|에|에서|에게|으로|로|와|과|도|만|까지|부터|보다|처럼|"
                          r"하|했|한|할|함|하였|되|된|될|됨|되었|다|고|며|면|음|임|었|았|였|겠|습니|니다|"
                          r"적|적인|적으로|화|성|률|세|폭|권|상|중|간|내|외|등)")
TITLE_DATE = re.compile(r"\((\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})\.?\)\s*$")
TITLE_YEAR_NO = re.compile(r"(\d{4})년도?\s*제\s*(\d+)\s*차")
SENT_END = re.compile(r"(?<=[다음함됨임요])\.(?=\s|$)|(?<=습니다)\.(?=\s|$)|(?<=[음함됨임])\s*;(?=\s)")
# 옛 의사록(2011년 이전)은 문장이 '…하였음'으로 끝나고 마침표가 없다: 줄 끝의 이런 종결형을 문장 경계로 본다
LINE_FINAL = re.compile(r"(하였음|였음|었음|았음|있음|없음|보임|생각됨|판단됨|예상됨|우려됨|전망됨|필요함|바람직함|물었음|밝혔음|답변하였음|설명하였음)[\s\)」』]*$")


def meeting_date(title: str) -> str | None:
    m = TITLE_DATE.search(title)
    if not m:
        return None
    y, mo, d = m.groups()
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"


def _tokens(line: str) -> list[str]:
    return line.split()


def build_eojeol_counts(docs: Iterable[dict]) -> Counter:
    """줄 내부(경계가 아닌 곳)의 어절만 센다 — 띄어쓰기가 믿을 만한 위치."""
    c = Counter()
    for d in docs:
        for page in d["pages"]:
            for line in page:
                toks = _tokens(line)
                if len(toks) > 2:
                    c.update(toks[1:-1])
    return c


def should_join(left: str, right: str, counts: Counter) -> bool:
    """줄 끝 어절 left와 다음 줄 첫 어절 right를 붙여야 하는가."""
    if not left or not right:
        return False
    if not (HANGUL.search(left[-1]) and HANGUL.search(right[0])):
        return False
    merged = left + right
    cm, cl, cr = counts.get(merged, 0), counts.get(left, 0), counts.get(right, 0)
    if cm >= 2 and cm >= 0.2 * min(cl, cr):
        return True
    if ATTACH_START.match(right) and cl < 5:
        return True
    # 둘 다 흔한 독립 어절이면 띄운다
    if cl >= 5 and cr >= 5:
        return False
    # 왼쪽이 한 글자짜리 조각이면 거의 확실히 잘린 것
    if len(left) == 1 and cl < 50:
        return True
    return cm > 0


def join_lines(lines: list[str], counts: Counter) -> str:
    out = ""
    for line in lines:
        line = line.strip()
        if not line or PAGE_NO.match(line):
            continue
        if not out:
            out = line
            continue
        left = out.split()[-1] if out.split() else ""
        right = line.split()[0]
        if LINE_FINAL.search(out) and not ATTACH_START.match(line):
            out = out.rstrip() + ". " + line
            continue
        out = out + ("" if should_join(left, right, counts) else " ") + line
    return out


def split_sentences(text: str) -> list[str]:
    text = INLINE_PAGE_NO.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    parts = []
    for chunk in re.split(r"\s*□\s*|\s*○\s*", text):
        for s in SENT_END.split(chunk):
            s = s.strip(" -·")
            if len(s) >= 15:
                parts.append(s)
    return parts


def build_corpus(raw_docs: list[dict], min_len: int = 20, max_len: int = 300, seg: str = "v2") -> list[dict]:
    """raw_docs: [{nttId, title, reg, pages:[[line,...],...]}] -> 문장 레코드 목록.

    seg="v2": 기존 분할 (v1·v2 재현용, 기본값). seg="v3": segment_v3 분할 — 제목·서식·정형 문구·깨진 추출물을 빼고
    문장마다 소제목(heading)을 붙인다.
    """
    counts = build_eojeol_counts(raw_docs)
    rows = []
    for d in raw_docs:
        text = join_lines([ln for page in d["pages"] for ln in page], counts)
        mdate = meeting_date(d["title"])
        ym = TITLE_YEAR_NO.search(d["title"])
        reg = d.get("reg", "").replace(".", "-") if d.get("reg") else None
        if seg == "v3":
            from .segment_v3 import split_sentences_v3
            pieces = [(x["text"], x["heading"]) for x in split_sentences_v3(text) if x["kind"] == "sentence"]
        else:
            pieces = [(s, None) for s in split_sentences(text)]
        for i, (s, heading) in enumerate(pieces):
            if min_len <= len(s) <= max_len:
                extra = {"heading": heading} if seg == "v3" else {}
                rows.append({**extra,
                    "sid": f"{d['nttId']}-{i:04d}",
                    "doc_id": d["nttId"],
                    "meeting_date": mdate,
                    "release_date": reg,          # 의사록 공개일 (회의 약 2주 후)
                    "year": int(mdate[:4]) if mdate else (int(ym.group(1)) if ym else None),
                    "title": d["title"],
                    "text": s,
                })
    return rows


def load_raw(path: Path) -> list[dict]:
    p = Path(path)
    if p.suffix == ".gz":
        import gzip
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(p.read_text(encoding="utf-8"))
