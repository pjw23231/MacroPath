"""사전 기반 초벌(silver) 라벨링.

문장 하나에서
  mentions  : 거시 변수 언급 [{s, e, surface, var, dir, ds, de}]   (M1 학습용, 글자 단위 위치)
              dir = UP/DOWN/FLAT/None, (ds, de) = 방향 단서 위치
  modality  : FACT / FORECAST / CONDITION / OTHER                  (M2 학습용)
  relations : [{h, t, label}]  label = FWD(h→t) / BWD(t→h) / NONE  (M3 학습용)
를 만든다. 라벨은 규칙이므로 틀릴 수 있다 — 그래서 '초벌'이다.
"""
from __future__ import annotations

import re
from typing import Dict, List

from .tasks import node_name, pairable
from .lexicon import CAUSAL_FWD, DIRECTION, INVERSE_SELF_DIR, MODALITY, PRE_MODIFIERS, surface_index

_SURF = surface_index()
_DIR_CUES = sorted([(c, d) for d, cs in DIRECTION.items() for c in cs], key=lambda x: -len(x[0]))
# 원인 단서: 사전의 연결 표현 + '방향명사(으)로' 꼴 ("기준금리 인상으로 시장금리가 상승")
_CAUSAL_RE = re.compile("|".join(re.escape(c) for c in sorted(CAUSAL_FWD, key=len, reverse=True))
                        + r"|(?<=상승|하락|인상|인하|확대|축소|증가|감소|둔화|개선|악화|강세|약세|급등|급락|부진|회복)(으로|로)\s"
                        + r"|(?<=[르하되지오가리])면(?=\s|,)")       # 조건 어미 '-면': "유가가 오르면 물가가"
_CONDITION_RE = re.compile(r"(할|될|는|은) 경우|한다면|된다면|하게 되면|(?<=[르하되지오가리])면(?=\s|,)|가정하면|할 시|시나리오")
_BAD_NEXT = {"투자": "자", "소비": "자", "경기": "도", "수출": "입", "고용": "주", "금리": "차"}
# 다른 낱말의 일부로 잡히는 경우 (gold 검수에서 반복된 오탐): 뒤에 오는 말 / 앞에 오는 말로 거른다
_SKIP_NEXT = {"투자": ("심리", "은행", "유인", "하는", "하고", "수요", "자금수요"),
              "수출": ("업체", "기업", "대금", "네고", "규제", "제한", "의존", "입"),
              "물가": ("격",), "GDP": ("갭", "대비", "디플"), "금리": ("스프레드", "메리트", "차"),
              "경기": ("부양", "동행", "선행", "민감", " 중립"), "성장": ("동력", "기여", "단계", "모델", "기반"),
              "소비": ("행태", "자"), "고용": ("주",)}
_SKIP_PREV = {"주가": ("주", "차 "), "투자": ("국제", "기관", "배당 ", "개인", "외국인의 "),
              "금리": ("가산", "중립", "실질"), "근원물가": ("비",), "소비": ("온라인 ",), "실업": ("구직",)}
_FLIP = {"UP": "DOWN", "DOWN": "UP", "FLAT": "FLAT", None: None}
_CLAUSE_STOP = re.compile(r"(?<!\d),|,(?!\d)|[;:]|\s(하고|하며|하지만|이지만|반면|그리고)\s")


# 금리 표현의 변수 결정: 미국 문맥이면 미국금리, 그 밖의 해외 문맥이면 기준금리/시장금리(지역=해외),
# 정책 결정 문맥이면 기준금리
_FOREIGN = re.compile(r"(미국|미 |美|연준|FOMC|ECB|유럽|유로|일본|독일|영국|프랑스|중국|주요국|선진국|신흥국|신흥시장국|"
                      r"글로벌|세계|각국|해외|폴란드|덴마크|인도네시아|인도|캐나다|호주|스웨덴|러시아|브라질|터키|"
                      r"아시아|중남미|외국|국제금융|일부 국가|취약국|타국|다른 나라)")
_US = re.compile(r"(미국|미 |美|연준|FOMC|연방)")
_RATE_SURF = {"금리", "정책금리", "기준금리", "국채금리", "국채 금리", "장기금리", "단기금리", "장기시장금리", "시장금리", "저금리",
              "장기국채금리", "국채수익률"}
_POLICY_NEXT = re.compile(r"^\s?(인상|인하|조정|동결|정책|결정|목표)")
_POLICY_PRE = re.compile(r"(중앙은행|ECB|일본은행|BOJ|BOE)")
_CTX_CUT = re.compile(r"[,.;:]|하였으며|했으며|하였고|반면|한편|가운데|면서|으로|로 |따라|따른|힘입어|영향|불구")


def _pre_ctx(text: str, s: int, width: int = 14) -> str:
    """언급 바로 앞의 같은 마디 문맥 (쉼표·접속·원인 표현에서 끊는다)."""
    return _CTX_CUT.split(text[max(0, s - width):s])[-1]


def _rate_var(text: str, m: Dict) -> str:
    if m["surface"] not in _RATE_SURF:
        return m["var"]
    pre = text[max(0, m["s"] - 14):m["s"]]
    pre = re.split(r"[,.]|하였으며|했으며|하였고|반면|한편", pre)[-1]
    nxt = text[m["e"]:m["e"] + 4]
    if _FOREIGN.search(pre):
        if _US.search(pre):
            return "미국금리"
        m["region"] = "해외"
        if m["surface"] in ("정책금리", "기준금리", "저금리") or _POLICY_PRE.search(pre) or \
                (m["surface"] == "금리" and _POLICY_NEXT.match(nxt)):
            return "기준금리"
        return "시장금리"
    if m["surface"] == "금리" and _POLICY_NEXT.match(nxt):
        return "기준금리"
    return m["var"]


# 국내/해외 구분 ------------------------------------------------------------
# 표현 자체에 나라·세계가 들어 있으면 해외, 우리 것임이 드러나면 국내
_SURF_FOREIGN = re.compile(r"(미국|美|세계|글로벌|중국|일본|日|유로|유럽|독일|주요국|선진국|신흥|엔화|엔/|위안|크로나|"
                           r"(?<!원/)달러화|Nasdaq|나스닥|국제금융시장|해외 경기)")
_SURF_DOMESTIC = re.compile(r"(국내|우리|한국|원/|원화|코스피|종합주가|국고채|콜금리|외국인|해외증권|해외투자|해외직접투자|"
                            r"해외차입|대외 외화차입|명목실효환율)")
_CTX_DOMESTIC = re.compile(r"(국내|우리|한국|원/달러|코스피|국고채)")
# 해외 주어 ("미국은 …", "유로지역도 …", "일부 신흥국이 …", "독일의 …"): 그 뒤 같은 문장 마디의 언급은 해외
_SUBJ_FOREIGN = re.compile(r"(미국|중국|일본|유로지역|유럽|독일|영국|프랑스|러시아|인도|브라질|이스라엘|체코|스위스|"
                           r"인도네시아|아르헨티나|터키|아세안|선진국|신흥국|신흥시장국|주요국|국제금융시장|미국경제|미국 경제)"
                           r"(?:과 \S+?)?(?:\S{0,4}?)(은|는|이|가|도|의|에서는|의 경우|을 중심으로|를 중심으로)\s")
_SCOPE_END = re.compile(r"\.\s|반면|한편|우리|국내|한국|원/달러|코스피|국고채")
_FIXED = {"유가": "해외", "미국금리": "해외"}


def assign_region(text: str, ms: List[Dict]) -> None:
    """언급마다 region(국내/해외)을 붙인다. 순서: 고정 변수 → 표현 자체 → 바로 앞 문맥 → 해외 주어의 범위 → 국내."""
    scopes = []
    for sm in _SUBJ_FOREIGN.finditer(text):
        end = _SCOPE_END.search(text, sm.end())
        stop = end.start() if end else len(text)
        if sm.group(2) == "의":                     # '독일의 …'는 바로 뒤 명사구까지만 ('주요국의 정책 … 등이' 뒤는 제외)
            d = re.search(r"\s등|,", text[sm.end():])
            stop = min(stop, sm.end() + min(20, d.start() if d else 20))
        scopes.append((sm.start(), stop))
    for m in ms:
        if m["var"] in _FIXED:
            m["region"] = _FIXED[m["var"]]
            continue
        if m.get("region") == "해외":                       # 외국 금리 재분류에서 이미 정해짐
            continue
        surf = m["surface"]
        if _SURF_DOMESTIC.search(surf) or m["var"] == "자본유출입":
            m["region"] = "해외" if m["var"] == "자본유출입" and re.search(r"글로벌|신흥", surf) else "국내"
            continue
        if _SURF_FOREIGN.search(surf):
            m["region"] = "해외"
            continue
        pre = _pre_ctx(text, m["s"], 16)
        f = _FOREIGN.search(pre)
        if f and not _CTX_DOMESTIC.search(pre[f.end():]):
            m["region"] = "해외"
            continue
        if any(a <= m["s"] < b for a, b in scopes):
            m["region"] = "해외"
            continue
        m["region"] = "국내"


def find_mentions(text: str) -> List[Dict]:
    taken = [False] * len(text)
    out = []
    for surface, var, inv in _SURF:
        start = 0
        while True:
            i = text.find(surface, start)
            if i < 0:
                break
            j = i + len(surface)
            start = i + 1
            if any(taken[i:j]):
                continue
            nxt = text[j:j + 1]
            if _BAD_NEXT.get(surface) == nxt:
                continue
            if any(text.startswith(x, j) for x in _SKIP_NEXT.get(surface, ())) or \
                    any(text[:i].endswith(x) for x in _SKIP_PREV.get(surface, ())):
                continue
            for k in range(i, j):
                taken[k] = True
            out.append({"s": i, "e": j, "surface": surface, "var": var, "inv": inv})
    for m in out:
        m["var"] = _rate_var(text, m)
    out.sort(key=lambda m: m["s"])
    assign_region(text, out)
    return out


# 복합 방향: '증가세가 둔화'(=DOWN), '하락세가 확대'(=DOWN), '상승세 지속'(=UP)
_COMPOUND = [
    (re.compile(r"(증가|상승|오름|확대|개선|회복)\s?(세|폭|속도|률|율)?[가이은는도]?\s?(어느 정도\s|다소\s|크게\s|점차\s)?(둔화|축소|약화|완화|주춤|꺾|제약)"), "DOWN"),
    (re.compile(r"^[을를가이은는도]?\s?(계속\s)?(이어가|이어갈|이어갔|이어지|지속)"), "CONT"),
    (re.compile(r"(개선|회복|증가)[이가]?\s?(지연|더디|미흡|제약|제한)"), "DOWN"),
    (re.compile(r"(증가|상승)\s?(규모|폭)[가이]?\s?(줄어|축소|둔화)"), "DOWN"),
    (re.compile(r"(소폭\s)?(증가|상승)에\s?그"), "DOWN"),
    (re.compile(r"(부진|하방압력|하락압력|하락세)[이가을를]?\s?(일부\s|다소\s)?(완화|개선)"), "UP"),
    (re.compile(r"(하락|감소|내림|둔화|위축|부진)세?[가이]?\s?(확대|지속|심화|장기화)"), "DOWN"),
    (re.compile(r"(하락|감소|내림)세?[가이]?\s?(둔화|축소|완화|진정)"), None),
    (re.compile(r"(상승|증가|오름)세?[가이]?\s?(확대|지속|강화|가속)"), "UP"),
]
_BLOCK_NOUN = re.compile(r"부담|우려|위험|리스크|불확실성|변동성|연체|심리|기대|전망|가능성|압박|비용|격차|차이")
_COORD = re.compile(r"^\s*(,|·|와|과|및|이나|나|또는)?\s*$|^(의|에서의)?\s*(,|·|와|과|및)\s*$")


def _first_cue(seg: str):
    for rx, d in _COMPOUND:
        if d == "CONT":
            continue
        mm = rx.search(seg)
        if mm and mm.start() < 6:
            return (mm.start(), mm.group(0), d) if d else (mm.start(), mm.group(0), "SKIP")
    best = None
    for cue, d in _DIR_CUES:
        p = seg.find(cue)
        if p >= 0 and (best is None or p < best[0]):
            best = (p, cue, d)
    return best


_CLAUSE_END = re.compile(r"(하였고|했고|되었고|하였으며|했으며|되었으며|였음\s|했음\s|되었음\s|하였음\s|하였다\.|했다\.|였다\.)")
_SELF_UP = ("경기회복", "경기 회복", "경제회복", "성장세", "회복세", "증가세", "오름세", "상승세")
_PRICE_STABLE = re.compile(r"^\s?(안정목표|안정의|안정 노력|안정을|안정과|목표)")
_CONT_RX = re.compile(r"^[을를가이은는도의]?\s?(계속\s|꾸준히\s)?(이어가|이어갈|이어갔|이어지|지속|확대)")


def attach_direction(text: str, mentions: List[Dict], window: int = 22) -> None:
    _attach_direction(text, mentions, window)
    for m in mentions:
        nxt = text[m["e"]:m["e"] + 12]
        if m["var"] == "물가" and _PRICE_STABLE.match(nxt):
            m["dir"], m["ds"], m["de"] = None, None, None
        elif m["dir"] is None and m["surface"].endswith(_SELF_UP) and _CONT_RX.match(nxt):
            m["dir"] = "UP"
        elif m["dir"] is None and m["surface"] in ("경기회복", "경기 회복", "경제회복") and \
                not re.match(r"^\s?(이|가|은|는)?\s?(불투명|지연|더디|미약)", nxt):
            m["dir"] = "UP"
        elif m["dir"] is None and m["surface"] == "성장" and re.match(r"^(하였|했|하여|할|한다)", nxt):
            m["dir"] = "UP"
    for m in mentions:
        # 소제목("나. 주가 코스피는 …")의 언급은 방향 없음
        if re.search(r"(^|\s)[가-하1-9]\s?\.\s?$", text[max(0, m["s"] - 4):m["s"]]):
            m["dir"], m["ds"], m["de"] = None, None, None
            continue
        # 주제어의 최종 추세: "하락하였다가 … 반등", "상승한 후 … 하락"
        if re.match(r"^(은|는)", text[m["e"]:m["e"] + 1]):
            win = text[m["e"]:m["e"] + 110]
            turn = re.search(r"(하였다가|했다가|하다가|되다가|한 후|된 후|한 이후|하였으나|했으나)", win)
            if turn:
                b = _first_cue(win[turn.end():turn.end() + 45])
                if b and b[2] not in ("SKIP", None) and re.search(r"(하였음|했음|되었음|하였다|했다|되었다|했습니다|마감)", win[turn.end():]):
                    m["dir"] = _FLIP[b[2]] if m.get("inv") else b[2]
    # 나열된 언급은 뒤 언급의 방향을 함께 받는다: "소비 및 투자 여력 감소", "생산 소비 투자 및 수출 모두 활기"
    for a in range(len(mentions) - 2, -1, -1):
        m, n = mentions[a], mentions[a + 1]
        gap = text[m["e"]:n["s"]]
        if m["dir"] is None and n["dir"] is not None and len(gap) <= 6 and _COORD.match(gap.replace(" 및 ", "및")) \
                and not m.get("inv") and not n.get("inv"):
            m["dir"] = n["dir"]


def _attach_direction(text: str, mentions: List[Dict], window: int = 22) -> None:
    """각 언급에 방향(UP/DOWN/FLAT)을 붙인다. 세 가지 위치를 차례로 본다.
    ① 언급 바로 뒤 같은 절 (물가 '상승') ② 원인 단서 뒤 술어 ("환율은 …의 영향으로 '상승'")
    ③ 언급 앞 관형어 ('높아진' 환율)
    """
    for idx, m in enumerate(mentions):
        m["dir"], m["ds"], m["de"], m["gov"] = None, None, None, None
        if m["surface"] in INVERSE_SELF_DIR:
            d = INVERSE_SELF_DIR[m["surface"]]
            m["dir"] = _FLIP[d] if m["inv"] else d
            continue
        # ① 바로 뒤
        limit = min(len(text), m["e"] + window)
        if idx + 1 < len(mentions):
            limit = min(limit, mentions[idx + 1]["s"] + 2)
        seg = text[m["e"]:limit]
        stop = _CLAUSE_STOP.search(seg)
        if stop:
            seg = seg[:stop.start()]
        best = _first_cue(seg)
        # 방향 단서 앞에 다른 명사(부담·우려 등)가 끼면 방향은 그 명사의 것이다: "가계부채 상환부담 증가"
        if best and _BLOCK_NOUN.search(seg[:best[0]]):
            best = None
        base = m["e"]
        # ② 주제어(은/는/이/가) + 원인 단서 뒤 술어
        if re.match(r"^(은|는|이|가|도)", text[m["e"]:m["e"] + 1]):
            # 이 주제어의 술어를 이끄는 원인 단서(governing cue)를 찾는다: 뒤에 방향 단서가 바로 오는 단서
            # 다른 주제어의 절로 넘어가지 않도록 절 끝(…하였고/…하였으며/…음 )까지만 본다
            end = min(len(text), m["e"] + 120)
            ce = _CLAUSE_END.search(text, m["e"], end)
            if ce:
                end = ce.end()
            for cm in _CAUSAL_RE.finditer(text, m["e"], end):
                seg2 = text[cm.end():cm.end() + 25]
                stop = _CLAUSE_STOP.search(seg2)
                if stop:
                    seg2 = seg2[:stop.start()]
                b2 = _first_cue(seg2)
                if b2 and b2[0] <= 15:
                    m["gov"] = (cm.start(), cm.end())
                    if not best:
                        best, base = b2, cm.end()
                    break
        if best:
            p, cue, d = best
            if d == "SKIP":
                continue
            m["dir"] = _FLIP[d] if m["inv"] else d
            m["ds"], m["de"] = base + p, base + p + len(cue)
            continue
        # ③ 앞 관형어
        pre = text[max(0, m["s"] - 6):m["s"]].strip()
        for d, mods in PRE_MODIFIERS.items():
            for mod in mods:
                if pre.endswith(mod):
                    m["dir"] = _FLIP[d] if m["inv"] else d
                    m["ds"], m["de"] = m["s"] - len(mod) - (len(text[max(0, m["s"] - 6):m["s"]]) - len(pre)), m["s"]
                    break
            if m["dir"]:
                break


# 문장 끝의 말하기 행위(질문·당부·의견·결정)는 내용과 상관없이 OTHER (gold 검수 기준)
_SPEECH_TAIL = re.compile(r"(물었|물어보|질의|당부|요청하|견해를|의견을|입장을|언급하|강조하|지적하|제안|주장하|첨언|덧붙|소개하|"
                          r"생각함|생각됨|판단함|판단임|바람직|필요가 있|필요함|해야 할|해야 하|하겠음|겠음|결정하였|결정한다|의결|"
                          r"표명하|피력하|개진하|밝혔|평가하였|설명하였음$|답신|어야 합니다|어야 함|의견임|하겠음)")
_ANSWER_TAIL = re.compile(r"(고|다고|라고) (답변|설명)하였음\s*$|(고|다고|라고) (답변|설명)했")
_ANALYTIC_IF = re.compile(r"(제외할|구분할|감안하|고려하|살펴보|비추어 보|비교하|보|나누어 보)(면|ㄹ 경우| 경우)")
_FUT_TAIL = re.compile(r"(전망|예상|예측|될 것|할 것|을 것|ㄹ 것|가능성|우려|것으로 보이|것으로 보인다|것으로 보입니다|으로 보임|기대됨)")
_PAST_TAIL = re.compile(r"(였음|했음|되었음|하였다|였다|했다|되었다|했습니다|였습니다|됐다|추정됨|나타남|그쳤음)")


def modality(text: str) -> str:
    t = text.strip()
    tail = t[-40:]
    if _SPEECH_TAIL.search(tail) and not _ANSWER_TAIL.search(tail):
        # 질문이나 의견이라도 핵심이 가정이면(~할 경우 …인지 물었음) CONDITION
        if _CONDITION_RE.search(t) and not _ANALYTIC_IF.search(t) and re.search(r"(물었|물어보|질의)", tail):
            return "CONDITION"
        return "OTHER"
    body = _ANSWER_TAIL.split(t)[0] if _ANSWER_TAIL.search(tail) else t
    btail = body[-30:]
    if _CONDITION_RE.search(body) and not _ANALYTIC_IF.search(body) and _FUT_TAIL.search(btail):
        return "CONDITION"
    if re.search(r"(한|된|했던|였던) 것으로 (보임|추정됨|보인다)", btail) or \
            re.search(r"(였음|했음|되었음|하였다|였다|했다|되었다|했습니다|였습니다|됐다|그쳤음|나타내었음|보였음)\s*$", btail):
        return "FACT"
    if _FUT_TAIL.search(btail):
        return "FORECAST"
    return "FACT"


def _coordinated(text: str, mentions: List[Dict], a: int, upto: int) -> bool:
    """mentions[a] 뒤부터 위치 upto 사이에 끼어 있는 다른 언급들이 모두 a와 나열(,·와/과/및) 관계인가."""
    prev_end = mentions[a]["e"]
    for x in mentions[a + 1:]:
        if x["s"] >= upto:
            break
        gap = text[prev_end:x["s"]]
        gap = re.sub(r"^(의|등의|등)\s*", "", gap.strip())
        if len(gap) > 8 or not _COORD.match(gap):
            return False
        prev_end = x["e"]
    return True


def _first_after(text: str, mentions: List[Dict], pos: int, b: int) -> bool:
    """mentions[b]가 위치 pos 뒤에 오는 첫 언급이거나, 첫 언급과 나열 관계로 이어진 언급인가."""
    after = [i for i, x in enumerate(mentions) if x["s"] >= pos]
    if not after or after[0] > b:
        return False
    return after[0] == b or _coordinated(text, mentions, after[0], mentions[b]["s"] + 1)


_POST = re.compile(r"^(과|와)?\s?[^\s]{0,6}?(에|을|를)\s?(영향|기여|도움|제약|견인|높이|낮추|부추|끌어)")


def _post_target(text: str, mentions: List[Dict], b: int) -> bool:
    """mentions[b] 바로 뒤(또는 나열된 뒤 언급 뒤)에 '…에 영향/…을 제약' 같은 결과 표지가 오는가."""
    j = b
    while j + 1 < len(mentions) and _COORD.match(text[mentions[j]["e"]:mentions[j + 1]["s"]]):
        j += 1
    return bool(_POST.match(text[mentions[j]["e"]:mentions[j]["e"] + 14]))


_BREAK = re.compile(r"(으나|지만|반면|한편|\.\s)")


def relations(text: str, mentions: List[Dict], max_gap: int = 90) -> List[Dict]:
    """FWD: h ... [원인 단서] t  (h가 원인; h와 단서 사이 다른 변수는 h와 나열 관계,
            t는 단서 뒤 첫 언급이거나 그와 나열된 언급, 단서와 t 사이에 역접·문장 경계가 없어야 함)
    BWD: h(주제어) ... t ... [h의 술어를 이끄는 단서] ... h의 방향  (t가 h의 원인)"""
    rels = []
    for a in range(len(mentions)):
        for b in range(a + 1, len(mentions)):
            h, t = mentions[a], mentions[b]
            if not pairable(h, t) or t["s"] - h["e"] > max_gap:
                continue
            label = "NONE"
            gov = h.get("gov")
            if gov and h["e"] <= t["s"] and t["e"] <= gov[0]:
                label = "BWD"
            elif _post_target(text, mentions, b) and t["s"] - h["e"] <= 60 and not _BREAK.search(text, h["e"], t["s"]) \
                    and re.match(r"^\S{0,4}?(은|는|이|가|도|의)\s", text[h["e"]:h["e"] + 6]) \
                    and all(x["s"] < h["s"] or x["s"] >= t["s"] or _coordinated(text, mentions, a, t["s"]) for x in mentions):
                label = "FWD"
            else:
                for cm in _CAUSAL_RE.finditer(text, h["e"], t["s"]):
                    if cm.start() - h["e"] > 45 or t["s"] - cm.end() > 35:
                        continue
                    if _BREAK.search(text, cm.end(), t["s"]):
                        continue
                    if _coordinated(text, mentions, a, cm.start()) and _first_after(text, mentions, cm.end(), b):
                        label = "FWD"
                        break
            rels.append({"h": a, "t": b, "label": label})
    return rels


def label_sentence(text: str) -> Dict:
    ms = find_mentions(text)
    attach_direction(text, ms)
    rels = relations(text, ms)
    for m in ms:
        m.pop("inv", None)
        m.pop("gov", None)
    return {"mentions": ms, "modality": modality(text), "relations": rels}


def causal_edges(rec: Dict) -> List[Dict]:
    """라벨된 문장 하나에서 (원인 변수, 방향) -> (결과 변수, 방향) 간선 목록."""
    out = []
    ms = rec["mentions"]
    for r in rec["relations"]:
        if r["label"] == "NONE":
            continue
        c, e = (ms[r["h"]], ms[r["t"]]) if r["label"] == "FWD" else (ms[r["t"]], ms[r["h"]])
        if c.get("dir") in ("UP", "DOWN") and e.get("dir") in ("UP", "DOWN"):
            out.append({"cause": node_name(c["var"], c.get("region", "국내")), "cdir": c["dir"],
                        "effect": node_name(e["var"], e.get("region", "국내")), "edir": e["dir"]})
    return out
