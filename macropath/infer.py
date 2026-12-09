"""학습된 M1·M2·M3를 묶어 문장 -> {변수 언급, 문장 유형, 인과 관계} 로 바꾸는 추론 파이프라인.

사전(lexicon) 없이 모델만으로 동작한다. 그래서 사전에 없는 표현(예: '집값', '취업자수')도 잡을 수 있는지가
RQ3(사전 너머 일반화)의 핵심이고, 이 파이프라인으로 만든 그래프가 '모델 그래프'다.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import torch

from .silver import assign_region
from .tasks import MODALITIES, REL_LABELS, decode_spans, marked_text, pairable
from .tokenizers import cls_id
from .train import load_model, pad

DIR_WINDOW_AFTER = 25   # 변수 뒤 이 글자 수 안의 방향 단서를 그 변수의 방향으로 본다
DIR_WINDOW_BEFORE = 6   # '높아진 환율'처럼 앞에 오는 방향 단서


_JOSA = re.compile(r"(으로|에서|이|가|은|는|을|를|의|에|도|와|과|로)$")
# '가'로 끝나는 변수 표현: 조사로 보고 떼면 '소비자물가' -> '소비자물'처럼 잘린다 (2026-12-08 감사에서 발견)
_KEEP_GA = re.compile(r"(물가|유가|주가|단가|원가|지가|평가|증가|국가|고가|저가|시가|외가)$")


def _clean_var_spans(text: str, spans):
    """BPE 조각 때문에 생기는 문제 정리: ① 공백 하나로 떨어진 같은 변수 구간 합치기 ('국고채'+'금리가')
    ② 조각에 붙어 온 조사 떼기 ('금리가' -> '금리')."""
    merged = []
    for s, e, t in spans:
        if merged and merged[-1][2] == t and text[merged[-1][1]:s].strip() == "" and s - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], e, t)
        else:
            merged.append((s, e, t))
    out = []
    for s, e, t in merged:
        m = _JOSA.search(text[s:e])
        if m and m.group(0) == "가" and _KEEP_GA.search(text[s:e]):
            m = None
        if m and e - s - len(m.group(0)) >= 2:
            e -= len(m.group(0))
        out.append((s, e, t))
    return out


def _link_directions(text: str, var_spans, dir_spans) -> List[Dict]:
    """M1이 따로 찾은 VAR 구간과 DIR 구간을 위치로 짝짓는다."""
    var_spans = _clean_var_spans(text, var_spans)
    out = []
    used = set()
    for k, (s, e, typ) in enumerate(var_spans):
        nxt_s = var_spans[k + 1][0] if k + 1 < len(var_spans) else len(text)
        cand = [(ds, de, d) for ds, de, d in dir_spans if e <= ds < min(nxt_s + 2, e + DIR_WINDOW_AFTER)
                and (ds, de) not in used]
        if not cand:
            cand = [(ds, de, d) for ds, de, d in dir_spans if s - DIR_WINDOW_BEFORE <= de <= s and (ds, de) not in used]
        d = None
        if cand:
            ds, de, d = min(cand, key=lambda c: abs(c[0] - e))
            used.add((ds, de))
        out.append({"s": s, "e": e, "surface": text[s:e], "var": typ[4:], "dir": d[4:] if d else None})
    return out


class Pipeline:
    def __init__(self, m1_dir: Path, m2_dir: Optional[Path] = None, m3_dir: Optional[Path] = None):
        self.m1, self.t1, self.c1 = load_model(m1_dir)
        self.m2 = self.m3 = None
        if m2_dir:
            self.m2, self.t2, self.c2 = load_model(m2_dir)
        if m3_dir:
            self.m3, self.t3, self.c3 = load_model(m3_dir)

    @torch.no_grad()
    def mentions(self, texts: List[str]) -> List[List[Dict]]:
        enc = [self.t1.encode(t) for t in texts]
        L = self.c1.get("max_len", 200)
        ids = [e[0][:L] for e in enc]
        x, mask, lens = pad([a if a else [0] for a in ids])
        logits = self.m1(x, mask, lens)
        pred = logits.argmax(-1).tolist()
        out = []
        for t, (ii, offs), p in zip(texts, enc, pred):
            spans = decode_spans(t, offs[:L], p[:len(offs[:L])])
            var_spans = [s for s in spans if s[2].startswith("VAR_")]
            dir_spans = [s for s in spans if s[2].startswith("DIR_")]
            ms = _link_directions(t, var_spans, dir_spans)
            assign_region(t, ms)          # 국내/해외는 규칙으로 (macropath/silver.py, gold 정확도 약 95%)
            out.append(ms)
        return out

    @torch.no_grad()
    def modality(self, texts: List[str]) -> List[str]:
        if not self.m2:
            return [None] * len(texts)
        L = self.c2.get("max_len", 200)
        ids = [[cls_id(self.t2)] + self.t2.encode(t)[0][:L - 1] for t in texts]
        x, mask, lens = pad(ids)
        return [MODALITIES[i] for i in self.m2(x, mask, lens).argmax(-1).tolist()]

    @torch.no_grad()
    def relations(self, text: str, ms: List[Dict]) -> List[Dict]:
        rels = []
        if not self.m3 or len(ms) < 2:
            return rels
        L = self.c3.get("max_len", 200)
        items = []
        for a in range(len(ms)):
            for b in range(a + 1, len(ms)):
                if not pairable(ms[a], ms[b]):
                    continue
                txt, hp, tp = marked_text(text, ms[a], ms[b])
                ids, offs = self.t3.encode(txt)
                hi = next((i for i, (x, y) in enumerate(offs) if x <= hp < max(y, x + 1)), None)
                ti = next((i for i, (x, y) in enumerate(offs) if x <= tp < max(y, x + 1)), None)
                if hi is None or ti is None or hi >= L or ti >= L:
                    continue
                items.append((a, b, ids[:L], hi, ti))
        if not items:
            return rels
        x, mask, lens = pad([it[2] for it in items])
        hp = torch.tensor([it[3] for it in items])
        tp = torch.tensor([it[4] for it in items])
        pred = self.m3(x, mask, lens, hp, tp).argmax(-1).tolist()
        for it, p in zip(items, pred):
            rels.append({"h": it[0], "t": it[1], "label": REL_LABELS[p]})
        return rels

    def __call__(self, text: str) -> Dict:
        return self.batch([text])[0]

    @torch.no_grad()
    def _relations_batch(self, texts, mss, chunk=256):
        """여러 문장의 변수 쌍을 한꺼번에 M3에 넣는다 (문장마다 따로 돌리면 수십 배 느리다)."""
        out = [[] for _ in texts]
        if not self.m3:
            return out
        L = self.c3.get("max_len", 200)
        items = []
        for k, (text, ms) in enumerate(zip(texts, mss)):
            for a in range(len(ms)):
                for b in range(a + 1, len(ms)):
                    if not pairable(ms[a], ms[b]):
                        continue
                    txt, hp, tp = marked_text(text, ms[a], ms[b])
                    ids, offs = self.t3.encode(txt)
                    hi = next((i for i, (x, y) in enumerate(offs) if x <= hp < max(y, x + 1)), None)
                    ti = next((i for i, (x, y) in enumerate(offs) if x <= tp < max(y, x + 1)), None)
                    if hi is None or ti is None or hi >= L or ti >= L:
                        continue
                    items.append((k, a, b, ids[:L], hi, ti))
        for i in range(0, len(items), chunk):
            part = items[i:i + chunk]
            x, mask, lens = pad([it[3] for it in part])
            pred = self.m3(x, mask, lens, torch.tensor([it[4] for it in part]),
                           torch.tensor([it[5] for it in part])).argmax(-1).tolist()
            for it, p in zip(part, pred):
                out[it[0]].append({"h": it[1], "t": it[2], "label": REL_LABELS[p]})
        return out

    def batch(self, texts: List[str]) -> List[Dict]:
        ms = self.mentions(texts)
        mods = self.modality(texts)
        rels = self._relations_batch(texts, ms)
        return [{"text": t, "mentions": m, "modality": md, "relations": r}
                for t, m, md, r in zip(texts, ms, mods, rels)]
