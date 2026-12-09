"""HWP 5.0 본문 텍스트 추출 (1999~2005년 의사록은 HWP로만 공개됨).

HWP 5.0은 OLE 복합 문서이고, 본문은 BodyText/Section{n} 스트림에 레코드 단위로 들어 있다.
각 스트림은 (FileHeader의 압축 플래그가 켜져 있으면) raw deflate로 압축되어 있다.
레코드 헤더 4바이트: tag(10bit) | level(10bit) | size(12bit, 0xFFF면 다음 4바이트가 크기).
문단 텍스트는 tag 67 (HWPTAG_PARA_TEXT), UTF-16LE.
"""
from __future__ import annotations

import io
import re
import struct
import zlib

import olefile

HWPTAG_PARA_TEXT = 67
# 제어 문자: 이 코드들은 뒤에 14바이트(7 wchar)의 추가 데이터가 붙는다
_EXTENDED = {1, 2, 3, 11, 12, 14, 15, 16, 17, 18, 21, 22, 23}
_INLINE = {4, 5, 6, 7, 8, 9, 19, 20}


def _para_text(data: bytes) -> str:
    out, i, n = [], 0, len(data) // 2
    while i < n:
        ch = struct.unpack_from("<H", data, i * 2)[0]
        if ch in _EXTENDED or ch in _INLINE:
            i += 8
            continue
        if ch == 10 or ch == 13:
            out.append("\n")
        elif ch == 24 or ch == 30 or ch == 31:
            out.append(" ")
        elif ch >= 32:
            out.append(chr(ch))
        i += 1
    return "".join(out)


def _hwp3_char(c: int):
    if 32 <= c < 127:
        return chr(c)
    if c == 13:
        return "\n"
    if c >= 0x8000:  # 한글 조합형(johab) 2바이트
        try:
            ch = bytes([c >> 8, c & 0xFF]).decode("johab")
            if "\uac00" <= ch <= "\ud7a3":
                return ch
        except UnicodeDecodeError:
            return None
        return None
    if 0x2000 <= c < 0x8000:  # HWP 고유 기호·한자 코드: 자리만 남긴다
        return "\x00"
    return None


def extract_text_hwp3(raw: bytes) -> list[str]:
    """HWP 3.0 (1999~2003년 의사록).

    구조: 서명 30B + 문서정보 128B(124: 압축 플래그, 126: 정보블록 길이) + 요약 1008B + 정보블록 + 본문.
    본문은 raw deflate 압축이고, 글자는 2바이트 조합형 코드(hchar), 문단 끝은 13.
    문단 구조체(글자모양·줄 정보)를 모두 해석하는 대신, 조합형 한글이 연속되는 구간을 찾아 텍스트를 복원한다.
    구조체 바이트가 우연히 한글로 읽히는 짧은 조각은 한글 밀도·길이 조건으로 걸러낸다.
    """
    info = raw[30:158]
    compressed = info[124] != 0
    info_len = struct.unpack_from("<H", info, 126)[0]
    body = raw[30 + 128 + 1008 + info_len:]
    data = zlib.decompress(body, -15) if compressed else body
    runs, i, n = [], 0, len(data) - 1
    while i < n:
        j, buf, hangul = i, [], 0
        while j < n:
            ch = _hwp3_char(struct.unpack_from("<H", data, j)[0])
            if ch is None:
                break
            buf.append(ch)
            hangul += "\uac00" <= ch <= "\ud7a3"
            j += 2
        if hangul >= 3:
            runs.append("".join(buf))
            i = j
        else:
            i += 1
    text = "".join(runs).replace("\x00", " ")
    paras = []
    for p in text.split("\n"):
        p = re.sub(r"\s+", " ", p).strip()
        h = sum("\uac00" <= c <= "\ud7a3" for c in p)
        if len(p) >= 8 and h / max(len(p), 1) >= 0.3 and " " in p:
            paras.append(p)
    return paras


def extract_text(raw: bytes) -> list[str]:
    """HWP 바이트 -> 문단 목록 (HWP 3.0 / 5.0 자동 판별)."""
    if raw[:17] == b"HWP Document File":
        return extract_text_hwp3(raw)
    ole = olefile.OleFileIO(io.BytesIO(raw))
    header = ole.openstream("FileHeader").read()
    compressed = bool(header[36] & 1)
    sections = sorted([e for e in ole.listdir() if e[0] == "BodyText"], key=lambda e: int(e[1].replace("Section", "")))
    paras = []
    for sec in sections:
        data = ole.openstream(sec).read()
        if compressed:
            data = zlib.decompress(data, -15)
        pos = 0
        while pos + 4 <= len(data):
            hdr = struct.unpack_from("<I", data, pos)[0]
            tag, size = hdr & 0x3FF, (hdr >> 20) & 0xFFF
            pos += 4
            if size == 0xFFF:
                size = struct.unpack_from("<I", data, pos)[0]
                pos += 4
            if tag == HWPTAG_PARA_TEXT:
                t = _para_text(data[pos:pos + size]).strip()
                if t:
                    paras.append(t)
            pos += size
    ole.close()
    return paras
