"""정답(gold) 평가셋: 검수할 문장 뽑기 + 검수 결과 읽기.

원칙: 사람이 최종 확인한 라벨만 gold로 쓴다.
검수 후보는 학습에 쓰지 않는 test / holdout 분할에서만 뽑는다.
"""
from __future__ import annotations

import argparse
import re
import random
from pathlib import Path

from .data import PROC, ROOT, read_jsonl, write_jsonl

GOLD_DIR = ROOT / "data" / "gold"
POOL = GOLD_DIR / "pool.jsonl"
GOLD = GOLD_DIR / "gold.jsonl"


def make_pool(n: int = 400, seed: int = 7, holdout_share: float = 0.25):
    """관계가 있는 문장 / 변수만 있는 문장 / 변수가 없는 문장 / 조건문을 섞어 뽑는다.

    변수가 없는 문장도 일부 넣어야 '사전이 놓친 표현'(재현율)을 잴 수 있다.
    """
    rng = random.Random(seed)
    test = read_jsonl(PROC / "test.jsonl")
    hold = read_jsonl(PROC / "holdout.jsonl")
    n_hold = int(n * holdout_share)
    n_test = n - n_hold

    def strat(rows, k):
        rel = [r for r in rows if r["relations"]]
        cond = [r for r in rows if r["modality"] == "CONDITION" and not r["relations"]]
        men = [r for r in rows if r["mentions"] and not r["relations"] and r["modality"] != "CONDITION"]
        none = [r for r in rows if not r["mentions"]]
        quota = [(rel, 0.40), (men, 0.30), (cond, 0.10), (none, 0.20)]
        out = []
        for group, share in quota:
            rng.shuffle(group)
            out += group[:int(k * share)]
        return out

    for r in test:
        r["split"] = "test"
    for r in hold:
        r["split"] = "holdout"
    pool = strat(test, n_test) + strat(hold, n_hold)
    rng.shuffle(pool)
    for i, r in enumerate(pool):
        r["pool_idx"] = i
        r["silver"] = {"mentions": r["mentions"], "modality": r["modality"], "relations": r["relations"]}
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(pool, POOL)
    print(f"검수 후보 {len(pool)}문장 -> {POOL}")
    return pool


POOL_V2 = GOLD_DIR / "pool_v2.jsonl"
HOLDOUT_TARGET = 20      # 사전에서 뺀 표현마다 gold에 이만큼은 있도록 채운다
NUM_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%p|%포인트|%|bp|조\s*원|억\s*달러|억\s*원|원)")


def _is_causal(r):
    return any(x["label"] != "NONE" for x in r["relations"])


def make_pool_v2(seed: int = 11, n_causal: int = 220, n_causal_num: int = 90, n_num: int = 60,
                 n_none: int = 30, n_cond: int = 20):
    """2차 검수 후보. 1차 380문장에서 부족했던 것만 골라 뽑는다.

    - 인과 관계: 1차 gold의 실제 인과 관계가 100쌍뿐이라 M3 점수의 오차가 컸다.
      약한 라벨이 인과(FWD/BWD)라고 본 문장은 1차에서 문장당 실제 인과가 약 1쌍 나왔으므로 이 문장 위주로 뽑는다.
    - 숫자: 숫자 인식 확장(FTI 결합)을 채점할 문장. 인과 문장과 겹치게 먼저 뽑는다.
    - 사전 밖 표현: 1차 holdout은 '인플레이션'에 몰려 있고 '집값'·'국고채 금리'·'원자재 가격'은 0개였다.
      표현마다 HOLDOUT_TARGET개가 되도록 채운다.
    - 변수 없는 문장, 조건문: 재현율과 M2 '조건' 채점용으로 조금.
    1차 gold와 1차 후보(pool.jsonl)에 있던 문장은 뺀다.
    """
    from .data import HOLDOUT_SURFACES
    rng = random.Random(seed)
    used = {r["sid"] for r in load_gold()} | ({r["sid"] for r in read_jsonl(POOL)} if POOL.exists() else set())
    test = [r for r in read_jsonl(PROC / "test.jsonl") if r["sid"] not in used]
    hold = [r for r in read_jsonl(PROC / "holdout.jsonl") if r["sid"] not in used]
    for r in test:
        r["split"] = "test"
    for r in hold:
        r["split"] = "holdout"
    picked, seen = [], set()

    def take(rows, k, why):
        rows = [r for r in rows if r["sid"] not in seen]
        rng.shuffle(rows)
        for r in rows[:k]:
            seen.add(r["sid"])
            r["focus"] = list(why)
            picked.append(r)

    # 1) 인과 + 숫자, 2) 나머지 인과
    take([r for r in test if _is_causal(r) and NUM_RE.search(r["text"])], n_causal_num, ["인과", "숫자"])
    take([r for r in test if _is_causal(r)], n_causal - n_causal_num, ["인과"])
    # 3) 사전 밖 표현: 표현별로 부족한 만큼 (인과 문장 먼저)
    have = {s: sum(s in g["text"] for g in load_gold() if g.get("split") == "holdout") for s in HOLDOUT_SURFACES}
    for s in HOLDOUT_SURFACES:
        need = max(0, HOLDOUT_TARGET - have[s])
        rows = [r for r in hold if s in r["text"]]
        causal = [r for r in rows if _is_causal(r)]
        before = len(picked)
        take(causal, need, ["사전 밖 표현", s])
        take(rows, need - (len(picked) - before), ["사전 밖 표현", s])
    # 4) 숫자만 (인과 아님), 5) 변수 없는 문장, 6) 조건문
    take([r for r in test if NUM_RE.search(r["text"]) and r["mentions"] and not _is_causal(r)], n_num, ["숫자"])
    take([r for r in test if not r["mentions"]], n_none, ["변수 없음"])
    take([r for r in test if r["modality"] == "CONDITION" and not _is_causal(r)], n_cond, ["조건문"])

    rng.shuffle(picked)
    # 숫자 라벨 칸은 다음 단계(숫자 인식)에서 생기므로, 숫자 문장은 뒤로 보내 나중에 한 번에 검수한다
    picked.sort(key=lambda r: "숫자" in r["focus"])
    for i, r in enumerate(picked):
        r["pool_idx"] = i
        r["batch"] = 2
        r["silver"] = {"mentions": r["mentions"], "modality": r["modality"], "relations": r["relations"]}
    write_jsonl(picked, POOL_V2)
    print(f"2차 검수 후보 {len(picked)}문장 -> {POOL_V2}")
    return picked


def load_gold():
    return read_jsonl(GOLD) if GOLD.exists() else []


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--v2", action="store_true", help="2차 검수 후보(pool_v2.jsonl)를 만든다")
    a = p.parse_args()
    if a.v2:
        make_pool_v2()
    else:
        make_pool(a.n, a.seed)
