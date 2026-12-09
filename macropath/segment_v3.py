"""v3 문장 분할: v2 분할(corpus.split_sentences)의 세 가지 문제를 고친다.

1) 옛 의사록의 명사형 어미('…큼.', '…나타냄.', '…지속됨.')에서 문장이 나뉘지 않던 문제
   -> 마침표 앞 글자가 받침 'ㅁ'인 한글이면 문장 끝으로 본다 ('다', '요', '습니다'와 함께).
2) '1. 국내외 경제동향. (1) 국내경제. 1998년 11월중 …'처럼 번호 붙은 제목이 본문 앞에 붙던 문제
   -> 번호 표지 앞에서 끊고, 짧고 서술어가 없는 조각은 제목(heading)으로 분리해 뒤 문장의 문맥으로만 남긴다.
3) 의결사항 항목('가. 출자금액 : 7,000억원'), 정형 문구('<붙임> …(생략)'), 앞머리 서식(일자·장소·출석위원),
   글꼴이 깨진 추출물이 문장으로 섞이던 문제
   -> kind='item' / 'boilerplate' / 'meta' / 'garbled' / 'heading'으로 표시한다. 학습·평가 표본은 kind='sentence'만 쓴다.

v1·v2 재현을 위해 corpus.split_sentences는 그대로 두고, build_corpus(seg='v3')일 때만 이 모듈을 쓴다.
"""
from __future__ import annotations

import re

INLINE_PAGE_NO = re.compile(r"\s-\s?\d{1,3}\s?-\s")
# 번호 표지: '1.', '가.', '(1)', '( 3 )', '(１)', '①', '<붙임>' 등 (공백 뒤 또는 맨 앞)
ENUM = r"(?:\d{1,2}\.|[가-하]\.|\(\s?[\d１-９]{1,2}\s?\)|[①-⑳]|<[^<>]{1,40}>)"
ENUM_START = re.compile(rf"^{ENUM}\s*")
SPLIT_BEFORE_ENUM = re.compile(rf"(?<=[\.\)」』])\s+(?={ENUM}\s)")
PREDICATE_END = re.compile(r"(다|요|니다|음|함|됨|임|큼|냄|짐|옴|줌|봄|킴|김|늚|많음|있음|없음|바람|필요|예정|전망|우려|예상|판단|"
                           r"것임|생략|가결|의결)\s*[\.\)」』]*$")
# 의사록 앞머리 서식(일자·장소·출석위원·참여자, 한 글자씩 띄운 이름)
META = re.compile(r"(의사록\s*한\s?국\s?은\s?행|일\s자\s|일\s시\s|장\s소\s|출석위원|결석위원|참\s?여\s?자|"
                  r"통화정책방향\s?관련\s?보고내용|(?:[가-힣] ){3,}[가-힣](?:\s|$|\.))")
BOILER = re.compile(r"(\(생략\)|생략\)|<붙임>|붙임과 같이|조사통계월보|홈페이지|원안대로 가결|의결문 작성)")
ITEM = re.compile(r"^[^:：]{1,20}\s?[:：]\s?\S")


def _is_m_final(ch: str) -> bool:
    """받침이 'ㅁ'인 한글 음절인가 (큼, 냄, 함, 됨, 음 …)."""
    o = ord(ch) - 0xAC00
    return 0 <= o < 11172 and o % 28 == 16


def _split_periods(chunk: str) -> list[str]:
    """'. ' 앞 글자가 문장 끝(받침 ㅁ, 다, 요)이면 끊는다. 옛 의사록의 '…하였음; …'도 끊는다(v2와 같음)."""
    out, start = [], 0
    for m in re.finditer(r"[\.;]\s+", chunk):
        i = m.start()
        prev = chunk[i - 1] if i > 0 else ""
        if (chunk[i] == "." and prev in "다요") or _is_m_final(prev):
            out.append(chunk[start:i + 1])
            start = m.end()
    out.append(chunk[start:])
    return out


def _peel_heading(piece: str) -> tuple[str | None, str]:
    """번호로 시작하는 조각에서 앞의 제목을 떼어 낸다: '(1) 국내경제. 1998년 …' -> ('(1) 국내경제', '1998년 …')."""
    if not ENUM_START.match(piece):
        return None, piece
    m = re.search(r"\.\s+", piece[ENUM_START.match(piece).end():])
    if m:
        cut = ENUM_START.match(piece).end() + m.start()
        head, rest = piece[:cut].strip(), piece[cut + 1:].strip()
        if len(head) <= 40 and not PREDICATE_END.search(head):
            return head, rest
    if len(piece) <= 40 and not PREDICATE_END.search(piece.rstrip(". ")):
        return piece.rstrip(". "), ""
    return None, piece


def _garbled(s: str) -> bool:
    """깨진 글꼴 추출물: 통상 한글 2,350자(KS X 1001) 밖 음절이 많다 ('딬몔뭉' 등)."""
    hangul = [c for c in s if "가" <= c <= "힣"]
    if len(hangul) < 5:
        return False
    rare = 0
    for c in hangul:
        try:
            c.encode("euc-kr")
        except UnicodeEncodeError:
            rare += 1
    return rare / len(hangul) > 0.1


def _kind(s: str) -> str:
    if _garbled(s):
        return "garbled"
    if META.search(s):
        return "meta"
    if len(s) <= 45 and not PREDICATE_END.search(s.rstrip(". ")):
        return "heading"
    if BOILER.search(s):
        return "boilerplate"
    body = ENUM_START.sub("", s)
    if ITEM.match(body) and len(body) <= 80:
        return "item"
    return "sentence"


def split_sentences_v3(text: str, min_len: int = 15) -> list[dict]:
    """반환: [{'text', 'kind', 'heading'}] — heading은 이 조각 앞에서 가장 최근에 나온 제목."""
    text = INLINE_PAGE_NO.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    out, heading = [], None
    for chunk in re.split(r"\s*□\s*|\s*○\s*", text):
        for part in SPLIT_BEFORE_ENUM.split(chunk):
            for piece in _split_periods(part):
                piece = piece.strip(" -·")
                while piece:
                    head, rest = _peel_heading(piece)
                    if head is None:
                        break
                    if not META.search(head) and not _garbled(head):
                        heading = head
                    piece = rest
                piece = piece.rstrip(" ;")
                if len(piece) >= min_len:
                    kind = _kind(piece)
                    if kind == "heading":
                        heading = piece.rstrip(". ")
                    out.append({"text": piece, "kind": kind, "heading": heading})
    return out
