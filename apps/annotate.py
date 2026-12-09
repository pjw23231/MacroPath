"""정답(gold) 라벨 검수 도구.

실행:  streamlit run apps/annotate.py
- 약한 라벨(사전 규칙)이 미리 채워져 있고, 사람이 고치기만 하면 된다.
- 저장하면 data/gold/gold.jsonl 에 문장 단위로 기록된다 (같은 문장을 다시 저장하면 덮어씀).
- 검수 후보는 학습에 쓰지 않은 test / holdout 분할에서 뽑았다 (python -m macropath.gold).
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from macropath.gold import GOLD, POOL, POOL_V2, make_pool, make_pool_v2  # noqa: E402
from macropath.lexicon import VAR_LIST  # noqa: E402
from macropath.tasks import FIXED_REGION, MODALITIES, REGIONS, REL_LABELS, pairable, region_of  # noqa: E402

DIRS = ["UP", "DOWN", "FLAT", "NONE"]
DIR_KO = {"UP": "▲상승", "DOWN": "▼하락", "FLAT": "─유지", "NONE": "방향없음"}
MOD_HELP = {"FACT": "이미 일어난 일·현재 상태", "FORECAST": "전망·예상·우려",
            "CONDITION": "가정 (~할 경우, ~하면)", "OTHER": "질문·당부·절차 등"}
REL_HELP = {"NONE": "인과 아님", "FWD": "앞 → 뒤 (앞이 원인)", "BWD": "뒤 → 앞 (뒤가 원인)"}
NUM_KINDS = ["LEVEL", "CHANGE", "PREV", "TARGET", "OTHER"]
NUM_KIND_KO = {"LEVEL": "수준(그 변수의 값)", "CHANGE": "변화폭(bp·%p, 가격의 % 변동)",
               "PREV": "비교 기준(이전값·이전 전망)", "TARGET": "목표치", "OTHER": "기타(변수 밖 지표 등)"}
NUM_UNITS = ["%", "%p", "%대", "bp", "원", "달러", "억달러", "조원", "억원", "엔", "p"]
PALETTE = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fecaca", "#e9d5ff", "#fed7aa", "#a5f3fc", "#fbcfe8"]

st.set_page_config(page_title="MacroPath 라벨 검수", page_icon="🏷️", layout="wide")


@st.cache_data
def load_pool(which: str):
    path = POOL_V2 if which == "v2" else POOL
    if not path.exists():
        make_pool_v2() if which == "v2" else make_pool()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_gold():
    if not GOLD.exists():
        return {}
    return {r["sid"]: r for r in (json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip())}


def save_gold(gold: dict):
    GOLD.parent.mkdir(parents=True, exist_ok=True)
    GOLD.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in gold.values()) + "\n", encoding="utf-8")


def highlight(text, mentions):
    out, pos = [], 0
    for i, m in sorted(enumerate(mentions), key=lambda x: x[1]["s"]):
        if m["s"] < pos:
            continue
        out.append(html.escape(text[pos:m["s"]]))
        c = PALETTE[i % len(PALETTE)]
        d = DIR_KO.get(m.get("dir") or "NONE", "")
        rg = " 해외" if region_of(m) == "해외" and m["var"] not in FIXED_REGION else ""
        out.append(f'<span style="background:{c};padding:2px 4px;border-radius:4px">{html.escape(text[m["s"]:m["e"]])}'
                   f'<sub style="font-size:11px;color:#444"> [{i}]{rg} {m["var"]} {d}</sub></span>')
        pos = m["e"]
    out.append(html.escape(text[pos:]))
    return f'<div style="font-size:19px;line-height:2.2">{"".join(out)}</div>'


POOL_LABEL = {"v2": "2차 검수 (추가 후보)", "v1": "1차 검수 (380문장)"}
with st.sidebar:
    st.title("🏷️ 라벨 검수")
    which = st.radio("검수 묶음", ["v2", "v1"], format_func=POOL_LABEL.get,
                     help="2차 후보는 1차에서 부족했던 인과 문장, 숫자 문장, 사전 밖 표현 문장 위주로 뽑았습니다. "
                          "새로 만들려면: python -m macropath.gold --v2")

pool = load_pool(which)
gold = load_gold()
if st.session_state.get("pool_which") != which:
    st.session_state.pool_which = which
    done = set(gold)
    st.session_state.idx = next((i for i, r in enumerate(pool) if r["sid"] not in done), 0)

with st.sidebar:
    n_done = sum(r["sid"] in gold for r in pool)
    st.progress(n_done / len(pool), text=f"{n_done} / {len(pool)} 문장 완료 (gold 전체 {len(gold)})")
    st.caption("저장할 때마다 data/gold/gold.jsonl 에 바로 기록됩니다. 쉬어 가며 하세요.")
    jump = st.number_input("문장 번호로 이동", 0, len(pool) - 1, st.session_state.idx)
    if jump != st.session_state.idx:
        st.session_state.idx = int(jump)
    only_todo = st.checkbox("남은 문장만 순서대로", value=True)
    st.divider()
    st.markdown("**규칙 요약**")
    st.markdown("- 변수: 문장에서 거시 변수를 가리키는 **표현 그대로** (예: '국고채 금리' → 시장금리)\n"
                "- 방향: 그 문장 안에서 변수가 움직인 방향. 방향 언급이 없으면 '방향없음'\n"
                "- 지역: 한국 것이면 국내, 다른 나라·세계 것이면 해외. 같은 변수라도 지역이 다르면 관계를 표시\n"
                "- 관계: **문장이 인과를 말할 때만** FWD/BWD. 단순 나열은 NONE\n"
                "- 확신이 없으면 약한 라벨을 그대로 두고 메모에 남기기")
    st.download_button("gold.jsonl 내려받기", GOLD.read_bytes() if GOLD.exists() else b"", "gold.jsonl")

rec = pool[st.session_state.idx]
base = gold.get(rec["sid"], rec["silver"] | {"sid": rec["sid"]})
st.markdown(f"#### #{st.session_state.idx} · {rec['meeting_date']} 회의 · `{rec['sid']}`"
            + ("  ✅ 검수됨" if rec["sid"] in gold else ""))
if rec.get("focus"):
    st.caption("이 문장을 뽑은 이유: " + " · ".join(rec["focus"])
   )

# 1) 변수 언급
st.markdown("**① 변수 언급** — 잘못된 행은 '삭제' 체크, 빠진 표현은 아래 빈 행에 표현을 적으세요. "
            "지역은 그 변수가 한국 것이면 국내, 다른 나라·세계 것이면 해외 (유가·미국금리는 항상 해외)")
mdf = pd.DataFrame([{"표현": rec["text"][m["s"]:m["e"]], "변수": m["var"], "방향": m.get("dir") or "NONE",
                     "지역": region_of(m), "삭제": False} for m in base["mentions"]])
if mdf.empty:
    mdf = pd.DataFrame(columns=["표현", "변수", "방향", "지역", "삭제"])
edited = st.data_editor(
    mdf, num_rows="dynamic", use_container_width=True, key=f"m_{rec['sid']}",
    column_config={"변수": st.column_config.SelectboxColumn(options=VAR_LIST, required=True),
                   "방향": st.column_config.SelectboxColumn(options=DIRS, required=True),
                   "지역": st.column_config.SelectboxColumn(options=REGIONS),
                   "삭제": st.column_config.CheckboxColumn()})

mentions, errors, used = [], [], []


def locate(text, surf, used):
    """표현의 문장 내 위치를 찾는다.
    1) 이미 잡힌 구간과 겹치는 위치는 건너뛴다
       (예: '원/엔 환율'을 잡았으면 다음 '환율'은 그 뒤쪽으로)
    2) 앞 글자가 한글·영문·숫자인 위치(다른 단어 속, 예: '순수출' 안의 '수출')보다
       단어 첫머리인 위치를 먼저 고르고, 그런 위치가 없을 때만 단어 속 위치를 쓴다."""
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
    head = [i for i in cands if i == 0 or not (text[i - 1].isalnum())]
    return (head or cands)[0]


rows = [r for _, r in edited.iterrows() if isinstance(r.get("표현"), str) and r["표현"].strip()]
# 삭제 체크한 행은 위치를 차지하지 않는다 (짧은 표현 '금리'가 '여수신금리' 안의 글자를 가져가는 문제 방지).
# '순수출' 안의 '수출' 같은 경우는 locate()의 '단어 첫머리 우선' 규칙이 막아 준다.
for row in rows:
    if row.get("삭제"):
        continue
    surf = row["표현"].strip()
    s = locate(rec["text"], surf, used)
    if s < 0:
        errors.append(f"'{surf}'를 문장에서 찾지 못했습니다")
        continue
    used.append((s, s + len(surf)))
    var = row["변수"] or VAR_LIST[0]
    reg = row.get("지역") if row.get("지역") in REGIONS else "국내"
    mentions.append({"s": s, "e": s + len(surf), "surface": surf, "var": var,
                     "dir": None if row["방향"] == "NONE" else row["방향"], "region": FIXED_REGION.get(var, reg)})
mentions.sort(key=lambda m: m["s"])
for e in errors:
    st.warning(e)
st.markdown(highlight(rec["text"], mentions), unsafe_allow_html=True)

c1, c2 = st.columns([1, 2])
with c1:
    # 2) 양태
    st.markdown("**② 문장 유형**")
    mod = st.radio("양태", MODALITIES, index=MODALITIES.index(base["modality"]), key=f"mod_{rec['sid']}",
                   format_func=lambda x: f"{x} — {MOD_HELP[x]}", label_visibility="collapsed")
    note = st.text_input("메모 (선택)", value=base.get("note", ""), key=f"note_{rec['sid']}")

with c2:
    # 3) 관계: 언급 쌍마다
    st.markdown("**③ 인과 관계** — 앞 변수와 뒤 변수 사이")
    old = {(r["h"], r["t"]): r["label"] for r in base.get("relations", [])}
    old_spans = {i: (m["s"], m["e"]) for i, m in enumerate(base["mentions"])}
    span_to_new = {(m["s"], m["e"]): j for j, m in enumerate(mentions)}
    prev = {}
    for (h, t), lab in old.items():
        if h in old_spans and t in old_spans:
            nh, nt = span_to_new.get(old_spans[h]), span_to_new.get(old_spans[t])
            if nh is not None and nt is not None:
                prev[(nh, nt)] = lab
    relations = []
    if len(mentions) < 2:
        st.caption("변수가 2개 이상일 때 관계를 표시합니다.")
    for a in range(len(mentions)):
        for b in range(a + 1, len(mentions)):
            ma, mb = mentions[a], mentions[b]
            if not pairable(ma, mb):
                continue
            na = ("해외 " if region_of(ma) == "해외" and ma["var"] not in FIXED_REGION else "") + ma["var"]
            nb = ("해외 " if region_of(mb) == "해외" and mb["var"] not in FIXED_REGION else "") + mb["var"]
            lab = st.radio(f"[{a}] {ma['surface']}({na})  ·  [{b}] {mb['surface']}({nb})", REL_LABELS,
                           index=REL_LABELS.index(prev.get((a, b), "NONE")), horizontal=True,
                           format_func=lambda x: f"{x} {REL_HELP[x]}", key=f"r_{rec['sid']}_{ma['s']}_{mb['s']}")
            relations.append({"h": a, "t": b, "label": lab})

# 4) 숫자: 값·단위·종류·연결 변수
st.markdown("**④ 숫자** — 문장 속 숫자마다 종류와 연결된 변수 번호(①의 [번호], 변수 밖이면 -1)")
st.caption(" · ".join(f"{k}: {v}" for k, v in NUM_KIND_KO.items()))
ndf = pd.DataFrame([{"숫자": rec["text"][n["s"]:n["e"]], "값": n["value"], "단위": n["unit"], "종류": n["kind"],
                     "변수번호": -1 if n.get("ref") is None else n["ref"], "삭제": False}
                    for n in base.get("numbers", [])])
if ndf.empty:
    ndf = pd.DataFrame(columns=["숫자", "값", "단위", "종류", "변수번호", "삭제"])
nedit = st.data_editor(
    ndf, num_rows="dynamic", use_container_width=True, key=f"n_{rec['sid']}",
    column_config={"값": st.column_config.NumberColumn(format="%g"),
                   "단위": st.column_config.SelectboxColumn(options=NUM_UNITS, required=True),
                   "종류": st.column_config.SelectboxColumn(options=NUM_KINDS, required=True),
                   "변수번호": st.column_config.NumberColumn(min_value=-1, max_value=max(len(mentions) - 1, 0), step=1),
                   "삭제": st.column_config.CheckboxColumn()})
numbers, nused = [], []
for _, row in nedit.iterrows():
    surf = row.get("숫자")
    if not isinstance(surf, str) or not surf.strip() or row.get("삭제"):
        continue
    s = locate(rec["text"], surf.strip(), nused)
    if s < 0:
        errors.append(f"숫자 '{surf}'를 문장에서 찾지 못했습니다")
        st.warning(errors[-1])
        continue
    nused.append((s, s + len(surf.strip())))
    ref = None if pd.isna(row.get("변수번호")) or int(row["변수번호"]) < 0 else int(row["변수번호"])
    if ref is not None and ref >= len(mentions):
        errors.append(f"숫자 '{surf}'의 변수번호 {ref}가 ①에 없습니다")
        st.warning(errors[-1])
        continue
    numbers.append({"s": s, "e": s + len(surf.strip()), "surface": surf.strip(),
                    "value": None if pd.isna(row.get("값")) else float(row["값"]),
                    "unit": row.get("단위") or "%", "kind": row.get("종류") or "LEVEL", "ref": ref})
numbers.sort(key=lambda n: n["s"])

st.divider()
b1, b2, b3, b4 = st.columns(4)


def go_next():
    i = st.session_state.idx + 1
    if only_todo:
        g = load_gold()
        while i < len(pool) and pool[i]["sid"] in g:
            i += 1
    st.session_state.idx = min(i, len(pool) - 1)


if b1.button("💾 저장하고 다음", type="primary", use_container_width=True, disabled=bool(errors)):
    out = {k: rec[k] for k in ("sid", "doc_id", "meeting_date", "release_date", "year", "title", "text")}
    out |= {"mentions": mentions, "modality": mod, "relations": relations, "numbers": numbers, "note": note,
            "split": rec.get("split"), "batch": rec.get("batch", 1),
            "silver": rec["silver"]}
    gold[rec["sid"]] = out
    save_gold(gold)
    go_next()
    st.rerun()
if b2.button("건너뛰기", use_container_width=True):
    go_next()
    st.rerun()
if b3.button("◀ 이전", use_container_width=True):
    st.session_state.idx = max(0, st.session_state.idx - 1)
    st.rerun()
if b4.button("약한 라벨로 되돌리기", use_container_width=True):
    gold.pop(rec["sid"], None)
    save_gold(gold)
    st.rerun()
