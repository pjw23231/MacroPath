"""공공 경제 문서 수집기 (대한민국 정책브리핑 korea.kr 보도자료).

두 묶음을 모은다.
  greenbook : 재정경제부(옛 재정경제부·기획재정부) 「최근 경제동향」(그린북) 월간 보고서, 2007~
  press     : 경제 부처 보도자료 (재정경제부, 금융위원회, 산업통상부, 국가데이터처) 첨부 원문

이용 근거
  - 보도자료 화면에 공공누리 마크가 있으면 그 유형을 그대로 기록한다 (대부분 "텍스트에 한하여 제1유형",
    일부는 AI유형 추가). 사진·이미지는 받지 않는다 (정책브리핑 저작권정책: 텍스트 외 자료는 제외).
  - 마크가 없는 옛 자료(대략 2017년 이전)는 국가 부처가 작성한 보도자료라 저작권법 제24조의2(공공저작물의
    자유이용)를 근거로 기록한다. 학습에 쓸지는 license 칸으로 골라낼 수 있다.
  - robots.txt: /briefing/ 경로 허용. 요청 사이 간격(기본 1초)을 둔다.

결과: data/raw_public/{name}.jsonl — 문서 한 줄씩
  {nttId, source, dept, title, reg, url, file_name, license, marks, pages:[[문단,...]]}
  data.py/corpus.py의 원문 형식(nttId, title, reg, pages)과 같아 그대로 문장 말뭉치로 만들 수 있다.

    python -m macropath.collect_public greenbook
    python -m macropath.collect_public press --start 2008-01-01 --end 2026-12-08 --per_month 4

요청 헤더의 연락처는 환경변수 MACROPATH_CONTACT에 넣으면 붙는다 (없으면 생략).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import time
import zipfile
from datetime import date
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw_public"
BASE = "https://www.korea.kr"


def user_agent() -> str:
    c = os.environ.get("MACROPATH_CONTACT")
    return "MacroPath-research/1.0 (university NLP course project" + (f"; {c}" if c else "") + ")"


DEPTS = {"A00041": "재정경제부", "C00003": "금융위원회", "A00015": "산업통상부", "A00038": "국가데이터처"}
MARKS = {"open_type_00.png": "KOGL-0", "open_type_01.png": "KOGL-1", "open_type_02.png": "KOGL-2",
         "open_type_03.png": "KOGL-3", "open_type_04.png": "KOGL-4", "open_type_ai.png": "KOGL-AI"}
NO_MARK = "저작권법24조의2"
GREEN_FILE = re.compile(r"경제\s*동향|그린북")
GREEN_HINT = re.compile(r"경제\s*동향|그린북")
SKIP_FILE = re.compile(r"주요\s*경제\s*지표|\.(zip|jpg|jpeg|png|gif|xlsx?|pptx?)$", re.I)
EXT_ORDER = {"hwpx": 0, "hwp": 1, "pdf": 2}


# ---------------------------------------------------------------- 페이지 해석
def _soup(html: str):
    from bs4 import BeautifulSoup
    return BeautifulSoup(html, "html.parser")


def fix_surrogates(s: str) -> str:
    """HWP(UTF-16)·PDF 추출에서 생기는 서로게이트 문자 정리: 짝이 맞으면 한 글자로 합치고, 외톨이는 버린다."""
    if not re.search("[\ud800-\udfff]", s):
        return s
    return s.encode("utf-16", "surrogatepass").decode("utf-16", "replace").replace("\ufffd", "")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", fix_surrogates(s or "")).strip()


def parse_list(html: str) -> list[dict]:
    """보도자료 목록 -> [{news_id, title, lead, date, dept}] (본문 목록 div.list_type만, 옆 인기기사 제외)."""
    out = []
    for a in _soup(html).select("div.list_type li > a"):
        m = re.search(r"newsId=(\d+)", a.get("href", ""))
        if not m:
            continue
        src = [_clean(s.get_text()) for s in a.select(".source > span")]
        lead = a.select_one(".lead")
        out.append({"news_id": m.group(1),
                    "title": _clean(a.strong.get_text()) if a.strong else "",
                    "lead": _clean(lead.get_text()) if lead else "",
                    "date": src[0] if src else None,
                    "dept": src[1] if len(src) > 1 else None})
    return out


def parse_view(html: str) -> dict:
    """보도자료 화면 -> {title, date, marks, files:[{file_id, name, ext}]}"""
    s = _soup(html)
    t = s.select_one("#titleText")
    info = s.select_one(".article_head .info span")
    marks = sorted({MARKS.get(img.get("src", "").rsplit("/", 1)[-1], "KOGL-?")
                    for img in s.select(".kogl_wrap img") if "open_type" in img.get("src", "")})
    files, seen = [], set()
    for a in s.select(".filedown a[href*='download.do']"):
        m = re.search(r"fileId=(\d+)", a.get("href", ""))
        name = _clean(a.get_text())
        if not m or name in ("내려받기", "") or m.group(1) in seen:
            continue
        seen.add(m.group(1))
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        files.append({"file_id": m.group(1), "name": name, "ext": ext})
    return {"title": t.get("value") if t else None,
            "date": _clean(info.get_text()).replace(".", "-") if info else None,
            "marks": marks, "files": files}


def license_of(marks: list[str]) -> str:
    return "+".join(marks) if marks else NO_MARK


# ---------------------------------------------------------------- 첨부 원문 -> 문단
def _hwpx_paras(raw: bytes) -> list[str]:
    z = zipfile.ZipFile(io.BytesIO(raw))
    secs = sorted((n for n in z.namelist() if re.match(r"Contents/section\d+\.xml$", n)),
                  key=lambda n: int(re.search(r"(\d+)", n.rsplit("/", 1)[-1]).group(1)))
    paras = []
    for n in secs:
        xml = z.read(n).decode("utf-8", "ignore")
        for p in re.findall(r"<hp:p[ >].*?</hp:p>", xml, flags=re.S):
            txt = "".join(re.findall(r"<hp:t(?:\s[^>]*)?>(.*?)</hp:t>", p, flags=re.S))
            txt = re.sub(r"<[^>]+>", "", txt)
            txt = (txt.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
                   .replace("&apos;", "'").replace("&amp;", "&"))
            if txt.strip():
                paras.append(txt.strip())
    return paras


def _pdf_lines(raw: bytes) -> list[str]:
    """PDF 줄 목록. pypdfium2(PDFium)를 먼저 쓴다.

    그린북 PDF에서 pypdf는 'ʼ18.9월' 같은 위첨자·숫자를 줄 끝으로 밀어내 문장 순서가 뒤섞였다
    ('월 산업활동동향은 … 우리경제는18.9 .'). PDFium은 글자 순서를 그대로 지킨다. 없으면 pypdf로 대신한다.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None
    lines = []
    if pdfium is not None:
        doc = pdfium.PdfDocument(raw)
        try:
            for i in range(len(doc)):
                tp = doc[i].get_textpage()
                lines.extend(tp.get_text_range().splitlines())
                tp.close()
        finally:
            doc.close()
        return lines
    from pypdf import PdfReader
    for page in PdfReader(io.BytesIO(raw)).pages:
        lines.extend((page.extract_text() or "").splitlines())
    return lines


HEADING = re.compile(r"^\s*(?:[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]|[IVX]+\.|\d+\.\s|[가-하]\.\s|<[^>]{1,30}>\s*$|\[[^\]]{1,30}\]\s*$)")
# 글머리표: 보통 기호 + 한글 문서 글꼴의 사용자 정의 영역(PUA) 기호(그린북의 '󰊲', '󰊵' 등)
BULLET_CHARS = "\ufffe\ufffd□■○●◦◇◆▶▷►▪▫◾◽‣❍❑ㅇ\\-–·•*※\ue000-\uf8ff\U000f0000-\U000ffffd"
BULLET = re.compile(rf"^\s*(?:[{BULLET_CHARS}]|\d+[.)]\s|[가-하][.)]\s|[①-⑳]|\(\d+\)|<[^>]{{1,20}}>)")
# 줄 가운데 들어간 글머리표(PDF가 두 항목을 한 줄로 붙인 경우): 그 앞에서 끊는다. '-'·'·'·'*'은 본문에도 쓰여 제외.
INLINE_BULLET = re.compile("\\s+(?=[\ufffe□■○●▪◾❑‣\ue000-\uf8ff\U000f0000-\U000ffffd]\\s*\\S)")
# 표·그림의 출처·주석 줄
SOURCE_LINE = re.compile(r"^\s*[*※]?\s*(?:자료|출처|주|註)\s*\d*\s*[:：)｣]")
HANGUL = re.compile(r"[가-힣]")


def _keep(p: str) -> bool:
    """본문으로 남길 줄: 8자 이상이고 한글 비율 30% 이상. 2~7자 한글 줄(소제목 '생산', '물가')도 남긴다."""
    h = len(HANGUL.findall(p))
    if len(p) < 8:
        return len(p) >= 2 and h == len(p.replace(" ", ""))
    return h / len(p) >= 0.3


def bulletize(lines: list[str], wrapped: bool) -> list[str]:
    """줄 목록 -> 문단 목록. 보고서는 □·○·- 같은 글머리표 항목이 문장 단위다.

    wrapped=True(PDF): 글머리표로 시작하지 않는 줄은 앞 항목의 이어진 줄로 보고 붙인다.
    문단 끝에 마침표가 없으면 붙여 문장 경계를 살린다 (data.py의 HWP 처리와 같은 방식).
    """
    paras: list[str] = []
    split_lines = []
    for ln in lines:
        split_lines.extend(INLINE_BULLET.split(_clean(ln.replace("\x00", " "))))
    for ln in split_lines:
        ln = _clean(ln)
        if not ln or SOURCE_LINE.match(ln):
            continue
        if (wrapped and paras and not BULLET.match(ln) and not HEADING.match(ln) and _keep(ln)
                and _keep(paras[-1]) and len(paras[-1]) >= 20 and not paras[-1].endswith((".", "다", ":"))):
            paras[-1] = paras[-1] + ("" if paras[-1].endswith("-") else " ") + ln
        else:
            paras.append(ln)
    out = []
    for p in paras:
        if HEADING.match(p) and len(p) < 30:   # 목차·소제목 (예: "Ⅰ. 최근 경제동향", "1. 생산")
            continue
        while BULLET.match(p):
            q = BULLET.sub("", p, count=1).strip()
            if q == p:
                break
            p = q
        if SOURCE_LINE.match(p):
            continue
        if _keep(p):
            out.append(p if p.endswith((".", ":", ")", "?")) else p + ".")
    return out


def extract_paras(raw: bytes, ext: str) -> list[str]:
    if raw[:2] == b"PK":
        return bulletize(_hwpx_paras(raw), wrapped=False)
    if raw[:4] == b"\xd0\xcf\x11\xe0" or raw[:17] == b"HWP Document File":
        from .hwp import extract_text
        return bulletize(extract_text(raw), wrapped=False)
    if raw[:4] == b"%PDF":
        return bulletize(_pdf_lines(raw), wrapped=True)
    if not raw:
        raise ValueError("빈 파일 (서버가 내용 없이 응답)")
    raise ValueError(f"모르는 형식: {ext} {raw[:8]!r}")


# ---------------------------------------------------------------- 문단 -> 문장 (보고서용)
# 보고서는 '…전월대비 1.2% 증가.'처럼 명사로 끝나는 글머리표 항목이 한 문장이다. 의사록용 v3 분할은 이런 조각을
# 제목으로 보고 버리거나 다음 항목과 붙이므로, 수집 문서는 문단(글머리표 항목) 단위로 따로 나눈다.
NOUN_END = ("증가|감소|상승|하락|확대|축소|둔화|개선|악화|유지|지속|전환|회복|부진|호조|기록|보합|반등|반락|등락|"
            "안정|불안|상존|강화|완화|추진|시행|마련|발표|개최|점검|논의|확정|도입|지원|공급|조정|변동|급등|급락|"
            "흑자|적자|증대|감축|위축|확산|진정|정체|횡보|강세|약세|절상|절하|순유입|순유출|순매수|순매도|발행|상환|"
            "모습|흐름|상황|양상|가능성|계획|방침|기대|부담|요인|지속세|오름세|내림세|증가세|감소세|회복세|둔화세|하락세|상승세")
REPORT_END = re.compile(rf"(?:{NOUN_END})\s*[\.\)」』]*$")
# 보도자료 머리·꼬리의 정형 문구 (보도 시점, 배포, 문의처, 인사말)
PRESS_BOILER = re.compile(r"보도하여\s*주시기|보도\s*시점|엠바고|배포\s*일시|담당\s*부서|담당자|문의\s*[:：(]|"
                          r"감사(?:드립니다|합니다)|홈페이지|첨부\s*파일|붙임\s*\d|별첨")
TRAIL_PAREN = re.compile(r"\s*[(\[（][^()\[\]（）]*[)\]）]\s*\.?$")


def _strip_trailing_paren(s: str) -> str:
    """끝의 괄호 설명 떼기: '…청년실업률은 감소(ʼ17.9월: 9.2 → ʼ18.9월: 8.8%)' -> '…감소' (종결 판정용)."""
    for _ in range(3):
        t = TRAIL_PAREN.sub("", s)
        if t == s:
            break
        s = t
    return s


def _scrambled(s: str) -> bool:
    """글자 순서가 뒤섞인 PDF 추출물: 한 글자짜리 어절이 25% 넘게 많다 ('수출은5 , EU對中 對 對美 對․')."""
    toks = s.split()
    if re.search(r"[가-힣]\d+\s+,\s|\S\s+,\s+\S", s):   # '수출은5 , EU' 처럼 쉼표 앞에 띄어쓰기: PDF 순서 뒤섞임
        return True
    return len(toks) >= 6 and sum(len(t) == 1 for t in toks) / len(toks) > 0.25
REPORT_SPLIT = re.compile("|".join(rf"(?<={w}\.)\s+" for w in ["다", "요", "음", "함", "됨", "임", "큼", "냄", "짐"]
                                   + NOUN_END.split("|")))


def para_sentences(para: str) -> list[str]:
    """글머리표 항목 하나 -> 문장들 ('…증가하였다. 다만 …감소.'처럼 한 항목에 둘이 들어 있으면 나눔)."""
    return [x.strip() for x in REPORT_SPLIT.split(para) if x and x.strip()]


_ECON = None
# 거시 변수로 세지 않는 표면형: 맨 '투자'(투자자·투자 협약 등 기업·개인 투자), 지명·고유명사의 '경기'(경기도·경기일보)
WEAK_SURFACES = {"투자"}
GYEONGGI = re.compile(r"경기(?=도|일보|장|교육|북부|남부|권|·?인천|신용보증|지역|\s*\()")


def econ_vars(s: str) -> int:
    """문장에 나오는 거시 변수 수 (lexicon.VARIABLES 표면형 기준). 평가 문장을 뽑을 때 경제 문장만 고르는 데 쓴다.

    맨 '투자'만 있는 문장(투자자·투자 유치 등)과 지명 '경기(도)'는 세지 않는다. 설비투자·건설투자·경기 회복은 센다.
    """
    global _ECON
    if _ECON is None:
        from .lexicon import VARIABLES
        _ECON = {k: [w for w in sorted(v, key=len, reverse=True) if w not in WEAK_SURFACES] for k, v in VARIABLES.items()}
    t = GYEONGGI.sub("", s)
    return sum(any(w in t for w in ws) for ws in _ECON.values() if ws)


def doc_sentences(doc: dict, min_len: int = 15, max_len: int = 300) -> list[dict]:
    """수집 문서 -> 문장 레코드 (corpus.build_corpus(seg='v3')와 같은 칸 + source/license/dept).

    v3와 같은 필터를 쓴다: 깨진 추출물·정형 문구·항목(이름: 값) 제외. 서술어(다·음·함…)나 보고서식 명사 종결
    (증가·하락·확대…)로 끝나는 조각만 문장으로 둔다. 짧고 서술어 없는 조각은 소제목으로 보고 뒤 문장의 heading이 된다.
    """
    from .segment_v3 import BOILER, ITEM, META, PREDICATE_END, _garbled
    rows, heading, i = [], None, 0
    for para in doc["pages"][0]:
        # 수집 때 못 나눈 줄 가운데 글머리표('￾', '‣')도 여기서 나눈다 (다시 수집하지 않아도 되게)
        pieces = []
        for piece in INLINE_BULLET.split(para):
            while BULLET.match(piece):
                q = BULLET.sub("", piece, count=1).strip()
                if q == piece:
                    break
                piece = q
            if piece:
                pieces.append(piece)
        for s in (x for piece in pieces for x in para_sentences(piece)):
            core = _strip_trailing_paren(s.rstrip(". ")).rstrip(". ")
            if (_garbled(s) or _scrambled(s) or META.search(s) or BOILER.search(s) or SOURCE_LINE.match(s)
                    or PRESS_BOILER.search(s)):
                continue
            if not (PREDICATE_END.search(core) or REPORT_END.search(core)):
                if len(core) <= 40:
                    heading = core
                continue
            if ITEM.match(core) and len(core) <= 80:
                continue
            if min_len <= len(s) <= max_len:
                rows.append({"heading": heading, "sid": f"{doc['nttId']}-{i:04d}", "doc_id": doc["nttId"],
                             "econ": econ_vars(s),
                             "meeting_date": None, "release_date": doc["reg"], "year": int(doc["reg"][:4]),
                             "title": doc["title"], "text": s, "source": doc["source"], "dept": doc.get("dept"),
                             "license": doc["license"]})
                i += 1
    return rows


# ---------------------------------------------------------------- 내려받기
class Client:
    """요청 간격을 두고, 받은 화면·첨부를 data/raw_public/cache에 저장해 다시 받지 않는다."""

    def __init__(self, delay: float = 1.0, cache: Path = OUT / "cache"):
        import requests
        self.s = requests.Session()
        self.s.headers["User-Agent"] = user_agent()
        self.delay, self.cache, self._last = delay, cache, 0.0
        (cache / "html").mkdir(parents=True, exist_ok=True)
        (cache / "files").mkdir(parents=True, exist_ok=True)

    def _wait(self):
        dt = time.time() - self._last
        if dt < self.delay:
            time.sleep(self.delay - dt)
        self._last = time.time()

    def _get(self, url: str) -> bytes:
        for k in range(3):
            self._wait()
            try:
                r = self.s.get(url, timeout=60)
                r.raise_for_status()
                return r.content
            except Exception:  # noqa: BLE001
                if k == 2:
                    raise
                time.sleep(5 * (k + 1))
        raise RuntimeError(url)

    def html(self, path: str, use_cache: bool = True) -> str:
        url = BASE + path
        f = self.cache / "html" / (hashlib.sha1(url.encode()).hexdigest() + ".html")
        if use_cache and f.exists():
            return f.read_text(encoding="utf-8")
        t = self._get(url).decode("utf-8", "ignore")
        f.write_text(t, encoding="utf-8")
        return t

    def size(self, file_id: str) -> int:
        """첨부 크기(바이트). 본문을 받지 않고 응답 머리만 읽는다."""
        f = self.cache / "files" / file_id
        if f.exists():
            return f.stat().st_size
        self._wait()
        with self.s.get(f"{BASE}/common/download.do?fileId={file_id}&tblKey=GMN", stream=True, timeout=60) as r:
            return int(r.headers.get("content-length") or 0)

    def file(self, file_id: str) -> bytes:
        f = self.cache / "files" / file_id
        if f.exists() and f.stat().st_size > 0:
            return f.read_bytes()
        b = self._get(f"{BASE}/common/download.do?fileId={file_id}&tblKey=GMN")
        if b:  # 빈 응답(서버에 파일 없음)은 캐시하지 않는다
            f.write_bytes(b)
        return b


def list_path(dept: str, start: str, end: str, page: int, word: str = "") -> str:
    return (f"/briefing/pressReleaseList.do?pageIndex={page}&repCodeType={dept[0]}&repCode={dept}"
            f"&startDate={start}&endDate={end}&srchWord={quote(word)}&period=")


def iter_list(cl: Client, dept: str, start: str, end: str, word: str = "", max_pages: int = 3000):
    """목록을 끝까지 넘긴다. 목록 화면은 새 글이 올라오면 바뀌므로 캐시를 쓰지 않는다."""
    seen = set()
    for page in range(1, max_pages + 1):
        items = [x for x in parse_list(cl.html(list_path(dept, start, end, page, word), use_cache=False))
                 if x["news_id"] not in seen]
        if not items:
            return
        for x in items:
            seen.add(x["news_id"])
            yield x


def make_doc(cl: Client, item: dict, view: dict, f: dict, source: str) -> dict | None:
    raw = cl.file(f["file_id"])
    try:
        paras = extract_paras(raw, f["ext"])
    except ImportError:
        raise  # 라이브러리가 없으면 건너뛰지 말고 바로 멈춘다 (pip install pypdf 후 다시 실행)
    except Exception as e:  # noqa: BLE001
        print(f"  [건너뜀] {item['news_id']} {f['name']}: {type(e).__name__} {e}")
        return None
    if len(paras) < 5:
        print(f"  [건너뜀] {item['news_id']} {f['name']}: 문단 {len(paras)}개")
        return None
    return {"nttId": f"kr{item['news_id']}-{f['file_id']}", "source": source,
            "dept": item.get("dept") or "", "title": view.get("title") or item["title"],
            "reg": (view.get("date") or item.get("date") or "").replace(".", "-"),
            "url": f"{BASE}/briefing/pressReleaseView.do?newsId={item['news_id']}",
            "file_name": f["name"], "file_sha1": hashlib.sha1(raw).hexdigest(),
            "license": license_of(view["marks"]), "marks": view["marks"], "pages": [paras]}


def candidates(files: list[dict], pattern: re.Pattern | None = None) -> list[dict]:
    """원문 첨부 후보 (형식 hwpx > hwp > pdf 순). 앞의 것이 배포용(암호화) 문서라 글이 안 나오면 다음 것을 쓴다."""
    c = [f for f in files if f["ext"] in EXT_ORDER and not SKIP_FILE.search(f["name"])
         and (pattern is None or pattern.search(f["name"]))]
    return sorted(c, key=lambda f: EXT_ORDER[f["ext"]])


def pick_file(files: list[dict], pattern: re.Pattern | None = None) -> dict | None:
    c = candidates(files, pattern)
    return c[0] if c else None


def make_doc_any(cl, item: dict, view: dict, files: list[dict], source: str, ok=None) -> dict | None:
    """후보 첨부를 차례로 시도해 처음 성공한 문서. ok(doc)가 주어지면 그 검사도 통과해야 한다."""
    for f in files:
        d = make_doc(cl, item, view, f, source)
        if d and (ok is None or ok(d)):
            return d
    return None


GREEN_MIN_BYTES = 100_000
GREEN_MIN_SENTS = 20
GREEN_WORDS = ("광공업생산", "소비자물가", "취업자", "수출", "설비투자", "소매판매", "건설투자", "경상수지")


def looks_greenbook(paras: list[str]) -> bool:
    """그린북 본문인지: 경기 지표 이름이 5개 이상 나오고 문단이 30개 이상."""
    text = " ".join(paras).replace(" ", "")
    return len(paras) >= 30 and sum(w in text for w in GREEN_WORDS) >= 5


def greenbook_candidates(cl: "Client", files: list[dict]) -> list[dict]:
    """그린북 첨부 후보: 이름에 '경제동향/그린북'이 있는 것, 없으면 100KB 이상 첨부를 큰 것부터."""
    c = candidates(files, GREEN_FILE)
    if c:
        return c
    sized = [(cl.size(f["file_id"]), f) for f in candidates(files)]
    return [f for n, f in sorted(sized, key=lambda x: -x[0]) if n >= GREEN_MIN_BYTES]


def pick_greenbook(cl: "Client", files: list[dict]) -> dict | None:
    """그린북 첨부 고르기.

    1) 이름에 '경제동향/그린북'이 있으면 그것 (hwpx > hwp > pdf).
    2) 없으면(2010~2016년 첨부는 '20150708102333160.hwp'처럼 시각으로만 이름이 붙음) 가장 큰 첨부를 고르되,
       100KB 미만이면 보도 참고 한 장짜리로 보고 버린다 (그린북 본문은 수백 KB 이상).
    """
    f = pick_file(files, GREEN_FILE)
    if f:
        return f
    c = [f for f in files if f["ext"] in EXT_ORDER and not SKIP_FILE.search(f["name"])]
    if not c:
        return None
    sized = [(cl.size(f["file_id"]), f) for f in c]
    n, f = max(sized, key=lambda x: x[0])
    return f if n >= GREEN_MIN_BYTES else None


# ---------------------------------------------------------------- 묶음별 수집
def collect_greenbook(cl: Client, start: str = "2005-01-01", end: str | None = None) -> list[dict]:
    """그린북: 재정경제부 보도자료 중 첨부 이름에 '경제동향/그린북'이 있는 것, 발표 월당 하나."""
    end = end or date.today().isoformat()
    docs, months = [], set()
    for it in iter_list(cl, "A00041", start, end, "최근 경제동향"):
        if not GREEN_HINT.search(it["title"] + " " + it["lead"]):
            continue
        ym = (it["date"] or "")[:7]
        if ym in months:
            continue
        view = parse_view(cl.html(f"/briefing/pressReleaseView.do?newsId={it['news_id']}"))
        fs = greenbook_candidates(cl, view["files"])
        if not fs:
            continue
        # 본문이 그림으로만 된 PDF(2008년 일부)는 문장이 거의 안 나온다 -> 같은 달 다른 게시물·첨부를 찾는다
        d = make_doc_any(cl, it, view, fs, "greenbook",
                         ok=lambda d: looks_greenbook(d["pages"][0]) and len(doc_sentences(d)) >= GREEN_MIN_SENTS)
        if not d:
            print(f"  [건너뜀] {it['news_id']} {fs[0]['name']}: 그린북 본문 문장이 {GREEN_MIN_SENTS}개 미만")
            continue
        f = next(x for x in fs if d["nttId"].endswith(x["file_id"]))
        if d:
            months.add(ym)
            docs.append(d)
            print(f"  {d['reg']} {d['title'][:40]} ({f['ext']}, 문단 {len(d['pages'][0])}, {d['license']})")
    return docs


def total_count(html: str) -> int:
    m = re.search(r"총\s*([\d,]+)\s*건", _soup(html).get_text(" "))
    return int(m.group(1).replace(",", "")) if m else 0


def month_ranges(start: str, end: str):
    y, m = int(start[:4]), int(start[5:7])
    while f"{y:04d}-{m:02d}" <= end[:7]:
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        last = (date(ny, nm, 1).toordinal() - 1)
        yield f"{y:04d}-{m:02d}", max(start, f"{y:04d}-{m:02d}-01"), min(end, date.fromordinal(last).isoformat())
        y, m = ny, nm


def collect_press(cl: Client, depts=tuple(DEPTS), start: str = "2008-01-01", end: str | None = None,
                  per_month: int = 4, pages_per_month: int = 2, seed: int = 20261210,
                  title_filter: str | None = None) -> list[dict]:
    """경제 부처 보도자료: 부처·월마다 per_month건을 골라 첨부 원문을 받는다 (그린북 제외).

    월별 목록에서 첫 쪽과 무작위로 고른 다른 쪽(pages_per_month-1개)을 읽어 후보를 만들고, 그중 무작위로 고른다.
    목록 전체를 넘기면 부처당 수천 쪽이라 이렇게 줄인다 (월 안에서 날짜가 고르게 섞이도록 쪽을 무작위로 고름).
    """
    end = end or date.today().isoformat()
    tf = re.compile(title_filter) if title_filter else None
    rng = random.Random(seed)
    docs = []
    for dept in depts:
        n0 = len(docs)
        for ym, s, e in month_ranges(start, end):
            first = cl.html(list_path(dept, s, e, 1), use_cache=e < date.today().isoformat())
            n_pages = max(1, -(-total_count(first) // 20))
            pages = [1] + rng.sample(range(2, n_pages + 1), min(pages_per_month - 1, n_pages - 1))
            pool = parse_list(first)
            for pg in pages[1:]:
                pool += parse_list(cl.html(list_path(dept, s, e, pg)))
            pool = [x for x in {x["news_id"]: x for x in pool}.values()
                    if not GREEN_HINT.search(x["title"]) and not (tf and not tf.search(x["title"]))]
            pool.sort(key=lambda x: x["news_id"])
            rng.shuffle(pool)
            got = 0
            for it in pool:
                if got >= per_month:
                    break
                view = parse_view(cl.html(f"/briefing/pressReleaseView.do?newsId={it['news_id']}"))
                fs = [f for f in candidates(view["files"]) if not GREEN_FILE.search(f["name"])]
                d = make_doc_any(cl, it, view, fs, "press")
                if d:
                    d["dept"] = d["dept"] or DEPTS.get(dept, dept)
                    docs.append(d)
                    got += 1
        print(f"[{DEPTS.get(dept, dept)}] 문서 {len(docs) - n0}건")
    return docs


def save(docs: list[dict], name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.jsonl"
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for d in sorted(docs, key=lambda d: (d["reg"], d["nttId"])):
            d["pages"] = [[fix_surrogates(x) for x in pg] for pg in d["pages"]]
            d["title"] = fix_surrogates(d["title"])
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return p


def load(name: str) -> list[dict]:
    with (OUT / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def summary(docs: list[dict]) -> dict:
    from collections import Counter
    return {"docs": len(docs), "paras": sum(len(d["pages"][0]) for d in docs),
            "license": dict(Counter(d["license"] for d in docs)),
            "by_year": dict(sorted(Counter(d["reg"][:4] for d in docs).items())),
            "by_dept": dict(Counter(d["dept"] for d in docs))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["greenbook", "press"])
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--per_month", type=int, default=4)
    ap.add_argument("--depts", default=",".join(DEPTS))
    ap.add_argument("--delay", type=float, default=1.0)
    a = ap.parse_args()
    cl = Client(delay=a.delay)
    if a.what == "greenbook":
        docs = collect_greenbook(cl, a.start or "2005-01-01", a.end)
    else:
        docs = collect_press(cl, tuple(a.depts.split(",")), a.start or "2008-01-01", a.end, a.per_month)
    p = save(docs, a.what)
    print(p, json.dumps(summary(docs), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
