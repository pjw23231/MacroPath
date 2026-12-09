"""v3 맹검 라벨링 도구.

실행:  streamlit run apps/annotate_v3.py

- 평가 대기열은 빈 표에서 시작한다. 규칙(silver) 라벨·모델 예측·기존 gold 라벨은 화면에 나오지 않는다.
- 파일럿 등 학습용 대기열은 초안(data/gold_v3/draft_*.jsonl)이 있으면 채워서 보여 주고, 검토 후 저장한다.
- 대기열: 파일럿(pilot), G-test·G-dev·G-time(봉인 평가), B(기존 gold 맹검 재라벨)
- 저장: data/gold_v3/labels_{대기열}.jsonl, 문장마다 걸린 시간도 함께 기록 (라벨링 속도 추정용)
- 지침: docs/labeling_guide_v3.md
"""
from __future__ import annotations

import datetime as dt
import html
import re
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from macropath.gold_v3 import QUEUES, load_drafts, load_labels, load_queue, save_labels  # noqa: E402
from macropath.schema_v3 import (ASPECT_HELP, ASPECTS, CONCEPT_HELP, CONCEPTS, COUNTRIES, DIRECTION_HELP,  # noqa: E402
                                 DIRECTIONS, ENTITY_HELP, ENTITY_TYPES, FACTUALITY, FACTUALITY_HELP, REL_HELP,
                                 REL_TYPES, SCHEMA_VERSION, SENT_MODALITY)

MOD_HELP = {"FACT": "이미 일어난 일·현재 상태", "FORECAST": "전망·예상·우려",
            "CONDITION": "가정 (~할 경우, ~하면)", "OTHER": "질문·당부·절차 등"}
NUM_KINDS = ["수준", "변화폭", "비교기준", "목표치", "기타"]
NUM_UNITS = ["%", "%p", "%대", "bp", "원", "달러", "억달러", "조원", "억원", "엔", "p", "기타"]
PALETTE = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fecaca", "#e9d5ff", "#fed7aa", "#a5f3fc", "#fbcfe8"]
QUEUE_LABEL = {"pilot": "파일럿 100문장", "train3": "train3 (학습용, 어려운 현상 150문장)", "G-test": "G-test (봉인 평가)", "G-dev": "G-dev (봉인 개발)",
               "G-time": "G-time (최근 1년)", "B": "B (기존 gold 맹검 재라벨)", "OOD-src": "OOD-src (공공문서, 봉인 평가)", "OOD-src-time": "OOD-src-time (공공문서 T0 이후, 봉인 평가)", "OOD-news": "OOD-news (신문, 봉인 평가)", "OOD-news-causal": "OOD-news-causal (신문 인과 문장, 봉인 평가)"}
GUIDE = ROOT / "docs" / "labeling_guide_v3.md"

st.set_page_config(page_title="MacroPath v3 맹검 라벨링", page_icon="🏷️", layout="wide")


def _occurrences(text, surf):
    out, i = [], text.find(surf)
    while i >= 0:
        out.append(i)
        i = text.find(surf, i + 1)
    return out


def shown(text, m):
    """표에 보일 표현. 같은 표현이 문장에 여러 번 나오고 첫 번째가 아니면 '표현#n' (n번째)."""
    occ = _occurrences(text, m["surface"])
    k = occ.index(m["s"]) + 1 if m["s"] in occ else 1
    return m["surface"] if k == 1 else f"{m['surface']}#{k}"


def split_nth(surf):
    """'오름#2' -> ('오름', 2). 번호가 없으면 (표현, None)."""
    mt = re.match(r"^(.*?)#(\d+)$", surf)
    return (mt.group(1).strip(), int(mt.group(2))) if mt else (surf, None)


def locate(text, surf, used, nth=None):
    """표현의 문장 내 위치. nth가 있으면 그 번째 위치(같은 표현이 여러 번 나올 때).
    없으면 이미 잡힌 구간과 겹치는 위치는 건너뛰고, 단어 첫머리 위치를 먼저 고른다."""
    if nth:
        occ = _occurrences(text, surf)
        return occ[nth - 1] if 0 < nth <= len(occ) else -1
    cands, start = [], 0
    while True:
        i = text.find(surf, start)
        if i < 0:
            break
        if not any(i < ue and us < i + len(surf) for us, ue in used):
            cands.append(i)
        start = i + 1
    if not cands:
        return -1
    head = [i for i in cands if i == 0 or not text[i - 1].isalnum()]
    return (head or cands)[0]


def highlight(text, mentions):
    out, pos = [], 0
    for i, m in sorted(enumerate(mentions), key=lambda x: x[1]["s"]):
        if m["s"] < pos:
            continue
        out.append(html.escape(text[pos:m["s"]]))
        c = PALETTE[i % len(PALETTE)]
        tag = m["concept"] if m["type"] == "변수" else m["type"]
        ctry = "" if m["country"] == "국내" else f" {m['country']}"
        out.append(f'<span style="background:{c};padding:2px 4px;border-radius:4px">{html.escape(text[m["s"]:m["e"]])}'
                   f'<sub style="font-size:11px;color:#444"> [{i}]{ctry} {tag} {m["direction"]}</sub></span>')
        pos = m["e"]
    out.append(html.escape(text[pos:]))
    return f'<div style="font-size:19px;line-height:2.2">{"".join(out)}</div>'


# ---------------------------------------------------------------- 사이드바: 대기열
with st.sidebar:
    st.title("🏷️ v3 맹검 라벨링")
    avail = [q for q in QUEUES if load_queue(q)]
    if not avail:
        st.error("대기열이 없습니다. python -m macropath.gold_v3 pilot 또는 python -m macropath.sealed queue")
        st.stop()
    queue = st.radio("대기열", avail, format_func=QUEUE_LABEL.get)

items = load_queue(queue)
labels = load_labels(queue)
drafts = load_drafts(queue)  # 평가 대기열이면 항상 빈 dict
if st.session_state.get("queue") != queue:
    st.session_state.queue = queue
    st.session_state.idx = next((i for i, r in enumerate(items) if r["qid"] not in labels), 0)

with st.sidebar:
    st.progress(len(labels) / len(items), text=f"{len(labels)} / {len(items)} 문장 완료")
    secs = [r.get("elapsed_sec", 0) for r in labels.values() if r.get("elapsed_sec")]
    if secs:
        med = sorted(secs)[len(secs) // 2]
        st.caption(f"문장당 중앙값 {med:.0f}초 · 남은 {len(items) - len(labels)}문장 약 {med * (len(items) - len(labels)) / 60:.0f}분")
    jump = st.number_input("문장 번호로 이동", 0, len(items) - 1, st.session_state.idx)
    if jump != st.session_state.idx:
        st.session_state.idx = int(jump)
    only_todo = st.checkbox("남은 문장만 순서대로", value=True)
    st.divider()
    st.markdown("**판정 요약** (자세한 내용: docs/labeling_guide_v3.md)")
    st.markdown("- **넣을 대상**: 문장이 그것에 대해 말하거나 관계에 참여하면 (화제만이면 제외)\n"
                "- **표현**: 문장 그대로. 변수는 이름만(`가계대출`), 지표 특정어는 포함(`소비자물가 상승률`), "
                "정책·사건·위험은 행위어 포함(`기준금리 인상`, `인플레이션 우려`)\n"
                "- **유형**: 변수 / 정책조치 / 사건충격 / 위험요인\n"
                "- **측면**: '상승률 둔화'는 변화율·하락, '상승압력'은 압력·부담\n"
                "- **방향**: 움직임이 명시될 때만. '부진'·'호조' 같은 상태는 없음 + 메모 `상태: 부진`\n"
                "- **사실성**: 실현 / 전망 / 조건 / 부정 / 불확실(판단 유보일 때만). 일반론은 없음·실현 + 메모 `일반론`\n"
                "- **관계**: 문장이 연결을 말할 때만. 나열은 관계 아님\n"
                "- 판정이 어려우면 **판정 어려움**에 체크하고 메모")
    with st.expander("개념 설명"):
        st.markdown("\n".join(f"- **{k}**: {v}" for k, v in CONCEPT_HELP.items()))
    with st.expander("측면 · 사실성 · 관계 설명"):
        st.markdown("\n".join(f"- **{k}**: {v}" for k, v in ASPECT_HELP.items()))
        st.markdown("\n".join(f"- **{k}**: {v}" for k, v in FACTUALITY_HELP.items()))
        st.markdown("\n".join(f"- **{k}**: {v}" for k, v in REL_HELP.items()))
    if GUIDE.exists():
        with st.expander("지침 전체"):
            st.markdown(GUIDE.read_text(encoding="utf-8"))

rec = items[st.session_state.idx]
prev = labels.get(rec["qid"])  # 같은 대기열에서 이미 저장한 라벨
base = prev or drafts.get(rec["qid"])  # 저장 전이면 초안(학습용 대기열만)
key = rec["qid"]
if st.session_state.get("t_key") != key:
    st.session_state.t_key, st.session_state.t0 = key, time.time()

# ---------------------------------------------------------------- 문장
st.markdown(f"#### #{st.session_state.idx} · `{rec['qid']}`"
            + ("  ✅ 저장됨" if prev else "  📝 초안 — 검토 후 저장" if base else ""))
if rec.get("heading"):
    st.caption(f"소제목: {rec['heading']}")
for c in rec.get("context", []):
    st.markdown(f'<div style="color:#888;font-size:15px">{html.escape(c)}</div>', unsafe_allow_html=True)

# ① 언급
st.markdown("**① 언급** — 표현을 문장에 있는 그대로 적고 한 줄에 하나씩. 번호는 적은 순서(첫 줄이 [0]). 대명사·생략('이는', '동 지표')은 '지시'에 체크하고 가리키는 개념을 고른다. "
            "같은 표현이 문장에 여러 번 나오면 `오름#2`처럼 몇 번째인지 붙인다.")
cols = ["표현", "유형", "개념", "국가", "측면", "방향", "사실성", "지시", "핵심"]
if base:
    mdf = pd.DataFrame([{"표현": shown(rec["text"], m), "유형": m["type"], "개념": m["concept"], "국가": m["country"],
                         "측면": m["aspect"], "방향": m["direction"], "사실성": m["factuality"],
                         "지시": m.get("anaphor", False), "핵심": m.get("core", False)} for m in base["mentions"]])
else:
    mdf = pd.DataFrame(columns=cols).astype({"지시": bool, "핵심": bool})
edited = st.data_editor(
    mdf, num_rows="dynamic", use_container_width=True, key=f"m_{key}",
    column_config={"유형": st.column_config.SelectboxColumn(options=ENTITY_TYPES, required=True, default="변수"),
                   "개념": st.column_config.SelectboxColumn(options=CONCEPTS, required=True),
                   "국가": st.column_config.SelectboxColumn(options=COUNTRIES, required=True, default="국내"),
                   "측면": st.column_config.SelectboxColumn(options=ASPECTS, required=True),
                   "방향": st.column_config.SelectboxColumn(options=DIRECTIONS, required=True),
                   "사실성": st.column_config.SelectboxColumn(options=FACTUALITY, required=True),
                   "지시": st.column_config.CheckboxColumn(default=False),
                   "핵심": st.column_config.CheckboxColumn(default=False, help="이 문장에서 꼭 전해야 할 정보")})

mentions, errors, used = [], [], []
for _, row in edited.iterrows():
    surf = row.get("표현")
    if not isinstance(surf, str) or not surf.strip():
        continue
    surf, nth = split_nth(surf.strip())
    s = locate(rec["text"], surf, used, nth)
    if s < 0:
        errors.append(f"'{surf}'{f' {nth}번째' if nth else ''}를 문장에서 찾지 못했습니다 (띄어쓰기까지 문장과 같게)")
        continue
    missing = [c for c in ("유형", "개념", "측면", "방향", "사실성") if not isinstance(row.get(c), str)]
    if missing:
        errors.append(f"'{surf}': {', '.join(missing)}을(를) 고르세요")
        continue
    used.append((s, s + len(surf)))
    mentions.append({"s": s, "e": s + len(surf), "surface": surf, "type": row["유형"], "concept": row["개념"],
                     "country": row.get("국가") if isinstance(row.get("국가"), str) else "국내",
                     "aspect": row["측면"], "direction": row["방향"], "factuality": row["사실성"],
                     "anaphor": bool(row.get("지시")), "core": bool(row.get("핵심"))})
# 번호는 표에 적은 순서 그대로 둔다 (위치순으로 다시 매기면 언급을 추가할 때 관계 번호가 어긋난다)
st.markdown(highlight(rec["text"], mentions), unsafe_allow_html=True)

c1, c2 = st.columns([1, 2])
with c1:
    st.markdown("**② 문장 유형**")
    mod = st.radio("문장 유형", SENT_MODALITY, key=f"mod_{key}", label_visibility="collapsed",
                   index=SENT_MODALITY.index(base["modality"]) if base else 0,
                   format_func=lambda x: f"{x} — {MOD_HELP[x]}")
with c2:
    st.markdown("**③ 관계** — 문장이 두 언급의 연결을 말할 때만 한 줄씩. 번호는 위 강조 표시의 [번호]")
    if len(mentions) < 2:
        st.caption("언급이 2개 이상일 때 적습니다.")
    rdf = pd.DataFrame([{"원인": r["cause"], "결과": r["effect"], "유형": r["type"], "핵심": r.get("core", False)}
                        for r in base["relations"]]) if base and base.get("relations") else \
        pd.DataFrame(columns=["원인", "결과", "유형", "핵심"]).astype({"핵심": bool})
    redit = st.data_editor(
        rdf, num_rows="dynamic", use_container_width=True, key=f"r_{key}",
        # 설정을 언급 수에 따라 바꾸면 Streamlit이 표를 새로 만들어 입력이 지워진다 -> 범위는 아래 코드에서 검사
        column_config={"원인": st.column_config.NumberColumn(min_value=0, max_value=99, step=1, help="대조는 앞 언급"),
                       "결과": st.column_config.NumberColumn(min_value=0, max_value=99, step=1, help="대조는 뒤 언급"),
                       "유형": st.column_config.SelectboxColumn(options=REL_TYPES, required=True, default="인과"),
                       "핵심": st.column_config.CheckboxColumn(default=False)})
relations = []
for _, row in redit.iterrows():
    if pd.isna(row.get("원인")) or pd.isna(row.get("결과")):
        continue
    a, b = int(row["원인"]), int(row["결과"])
    if a == b or a >= len(mentions) or b >= len(mentions):
        errors.append(f"관계 {a}→{b}: 언급 번호가 맞지 않습니다")
        continue
    relations.append({"cause": a, "effect": b, "type": row.get("유형") or "인과", "core": bool(row.get("핵심"))})

# ④ 숫자
with st.expander("④ 숫자 (문장에 수치가 있을 때)", expanded=bool(base and base.get("numbers"))):
    ndf = pd.DataFrame([{"숫자": n["surface"], "값": n["value"], "단위": n["unit"], "종류": n["kind"],
                         "언급번호": -1 if n.get("ref") is None else n["ref"]} for n in base.get("numbers", [])]) \
        if base else pd.DataFrame(columns=["숫자", "값", "단위", "종류", "언급번호"])
    nedit = st.data_editor(
        ndf, num_rows="dynamic", use_container_width=True, key=f"n_{key}",
        column_config={"값": st.column_config.NumberColumn(format="%g"),
                       "단위": st.column_config.SelectboxColumn(options=NUM_UNITS, required=True),
                       "종류": st.column_config.SelectboxColumn(options=NUM_KINDS, required=True),
                       "언급번호": st.column_config.NumberColumn(min_value=-1, step=1, help="연결된 언급 [번호], 없으면 -1")})
numbers, nused = [], []
for _, row in nedit.iterrows():
    surf = row.get("숫자")
    if not isinstance(surf, str) or not surf.strip():
        continue
    s = locate(rec["text"], surf.strip(), nused)
    if s < 0:
        errors.append(f"숫자 '{surf}'를 문장에서 찾지 못했습니다")
        continue
    nused.append((s, s + len(surf.strip())))
    ref = None if pd.isna(row.get("언급번호")) or int(row["언급번호"]) < 0 else int(row["언급번호"])
    numbers.append({"s": s, "e": s + len(surf.strip()), "surface": surf.strip(),
                    "value": None if pd.isna(row.get("값")) else float(row["값"]),
                    "unit": row.get("단위") or "%", "kind": row.get("종류") or "수준", "ref": ref})

d1, d2 = st.columns([1, 3])
hard = d1.checkbox("판정 어려움", value=bool(base and base.get("hard")), key=f"hard_{key}")
note = d2.text_input("메모 (판정 근거, 목록에 없는 개념, 문장 분할 문제 등)", value=base.get("note", "") if base else "",
                     key=f"note_{key}")
for e in errors:
    st.warning(e)

st.divider()
b1, b2, b3 = st.columns(3)


def go_next():
    i = st.session_state.idx + 1
    if only_todo:
        done = load_labels(queue)
        while i < len(items) and items[i]["qid"] in done:
            i += 1
    st.session_state.idx = min(i, len(items) - 1)


if b1.button("💾 저장하고 다음", type="primary", use_container_width=True, disabled=bool(errors)):
    out = {k: rec.get(k) for k in ("qid", "set", "sid", "doc_id", "meeting_date", "text")}
    elapsed = time.time() - st.session_state.t0 + (prev.get("elapsed_sec", 0) if prev else 0)
    out |= {"mentions": mentions, "relations": relations, "numbers": numbers, "modality": mod, "hard": hard,
            "note": note, "schema": SCHEMA_VERSION, "elapsed_sec": round(elapsed, 1),
            "labeled_at": dt.datetime.now().isoformat(timespec="seconds")}
    labels[rec["qid"]] = out
    save_labels(queue, labels)
    go_next()
    st.rerun()
if b2.button("건너뛰기", use_container_width=True):
    go_next()
    st.rerun()
if b3.button("◀ 이전", use_container_width=True):
    st.session_state.idx = max(0, st.session_state.idx - 1)
    st.rerun()
