"""MacroPath Gold evaluation.

- No retraining.
- No modification of Gold annotations.
- Exclude normalized text overlap with train/val.
- Evaluate base and ablation checkpoints.
"""

from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from .data import ROOT, load_split
from .infer import Pipeline
from .silver import label_sentence
from .tasks import MODALITIES, REL_LABELS, marked_text
from .train import load_model, build, predict, enc_m3

ART = ROOT / "artifacts" / "gold_eval"
GOLD = ROOT / "data" / "gold" / "gold.jsonl"

DIRECTIONS = ["NONE", "UP", "DOWN", "FLAT"]

SELECTED = {
    "m1": ROOT / "experiments/m1_bilstm_char_s42_gpu_full",
    "m2": ROOT / "experiments/m2_bilstm_bpe_s42_gpu_full",
    "m3": ROOT / "experiments/m3_bilstm_char_s43_gpu_full",
}


def normalize(text):
    return re.sub(r"\s+", "", text)


def read_gold():
    return [
        json.loads(line)
        for line in GOLD.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def clean_gold(records):
    reference = (
        load_split("train")
        + load_split("val")
    )

    blocked_ids = {
        r["sid"] for r in reference
    }

    blocked_texts = {
        normalize(r["text"])
        for r in reference
    }

    kept, excluded = [], []

    for r in records:
        if (
            r["sid"] in blocked_ids
            or normalize(r["text"]) in blocked_texts
        ):
            excluded.append(r)
        else:
            kept.append(r)

    return kept, excluded


def prf(tp, fp, fn):
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / max(
            2 * tp + fp + fn, 1
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
    }


def compare_sets(golds, preds):
    tp = fp = fn = 0

    for g, p in zip(golds, preds):
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)

    return prf(tp, fp, fn)


def direction(m):
    return m.get("dir") or "NONE"


def mention_key(m):
    return (
        m["s"],
        m["e"],
        m["var"]
    )


def joint_key(m):
    return (
        *mention_key(m),
        direction(m)
    )


def classification(y, p, labels):
    if not y:
        return {
            "n": 0,
            "accuracy": None,
            "macro_f1": None,
        }

    return {
        "n": len(y),
        "accuracy": float(
            accuracy_score(y, p)
        ),
        "macro_f1": float(
            f1_score(
                y, p,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),
        "per_class": classification_report(
            y, p,
            labels=labels,
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y, p,
            labels=labels
        ).tolist(),
        "labels": list(labels),
    }


def eval_m1(gold, predicted):
    g_var, p_var = [], []
    g_joint, p_joint = [], []
    y_dir, p_dir = [], []

    variable_types = set()

    for r, ms in zip(gold, predicted):

        gm = {
            mention_key(m): m
            for m in r["mentions"]
        }

        pm = {
            mention_key(m): m
            for m in ms
        }

        g_var.append(set(gm))
        p_var.append(set(pm))

        g_joint.append({
            joint_key(m)
            for m in gm.values()
        })

        p_joint.append({
            joint_key(m)
            for m in pm.values()
        })

        variable_types.update(
            m["var"] for m in gm.values()
        )

        variable_types.update(
            m["var"] for m in pm.values()
        )

        for key in sorted(gm.keys() & pm.keys()):
            y_dir.append(direction(gm[key]))
            p_dir.append(direction(pm[key]))

    var_score = compare_sets(g_var, p_var)
    joint_score = compare_sets(
        g_joint, p_joint
    )

    per_variable = {}

    for var in sorted(variable_types):
        per_variable[var] = compare_sets(
            [
                {x for x in s if x[2] == var}
                for s in g_var
            ],
            [
                {x for x in s if x[2] == var}
                for s in p_var
            ]
        )

    dir_score = classification(
        y_dir, p_dir, DIRECTIONS
    )

    dir_score["matched_mentions"] = len(y_dir)

    dir_score["gold_mention_coverage"] = (
        len(y_dir)
        / max(var_score["support"], 1)
    )

    return {
        "variable": var_score,
        "direction": dir_score,
        "joint": joint_score,
        "per_variable": per_variable,
    }


def eval_m2(gold, predicted):
    return classification(
        [r["modality"] for r in gold],
        predicted,
        MODALITIES
    )


def causal_pairs(record, strict=False):
    ms = record["mentions"]
    out = set()

    for rel in record["relations"]:
        label = rel["label"]

        if label not in ["FWD", "BWD"]:
            continue

        h = ms[rel["h"]]
        t = ms[rel["t"]]

        if label == "BWD":
            h, t = t, h

        if strict:
            out.add((
                mention_key(h),
                mention_key(t)
            ))
        else:
            out.add((
                h["var"],
                t["var"]
            ))

    return out


def eval_pipeline(gold, predicted):
    return {
        "m1": eval_m1(
            gold,
            [r["mentions"] for r in predicted]
        ),
        "m2": eval_m2(
            gold,
            [r["modality"] for r in predicted]
        ),
        "causal_pair": compare_sets(
            [causal_pairs(r) for r in gold],
            [causal_pairs(r) for r in predicted]
        ),
        "strict_causal_pair": compare_sets(
            [
                causal_pairs(r, strict=True)
                for r in gold
            ],
            [
                causal_pairs(r, strict=True)
                for r in predicted
            ]
        ),
    }


def eval_m3(model, tok, cfg, records, dev):

    items = []
    skipped = 0

    for r in records:
        ms = r["mentions"]

        for rel in r["relations"]:

            h = ms[rel["h"]]
            t = ms[rel["t"]]

            txt, hp, tp = marked_text(
                r["text"], h, t
            )

            item = enc_m3(
                tok,
                {
                    "text": txt,
                    "hpos": hp,
                    "tpos": tp,
                    "label": REL_LABELS.index(
                        rel["label"]
                    ),
                },
                cfg.get("max_len", 200)
            )

            if item is None:
                skipped += 1
                continue

            items.append(item)

    if not items:
        return {
            "n": 0,
            "skipped": skipped,
            "accuracy": None,
            "macro_f1": None,
            "causal_f1": None,
        }

    preds = predict(
        model, "m3", items, dev
    )

    y = [
        REL_LABELS[it["y"]]
        for it in items
    ]

    p = [
        REL_LABELS[i] for i in preds
    ]

    result = classification(
        y, p, REL_LABELS
    )

    result["causal_f1"] = float(
        f1_score(
            y, p,
            labels=["FWD", "BWD"],
            average="micro",
            zero_division=0
        )
    )

    result["skipped"] = skipped

    result["pair_coverage"] = (
        len(items)
        / max(len(items) + skipped, 1)
    )

    return result


def evaluate_checkpoint(path, records, dev):

    model, tok, cfg = load_model(path)
    task = cfg["task"]

    result = {
        "checkpoint": str(path),
        "name": path.name,
        "group": path.parent.name,
        "task": task,
        "encoder": cfg.get("encoder"),
        "tokenizer": cfg.get("tokenizer"),
        "seed": cfg.get("seed"),
    }

    splits = {
        "all": records,
        "test": [
            r for r in records
            if r["split"] == "test"
        ],
        "holdout": [
            r for r in records
            if r["split"] == "holdout"
        ],
    }

    start = time.perf_counter()

    if task == "m1":

        # Existing inference links DIR spans to VAR spans.
        # CPU inference avoids changing Pipeline internals.
        del model

        pipe = Pipeline(path)

        for name, rows in splits.items():

            pred = []

            for i in range(0, len(rows), 64):
                texts = [
                    r["text"]
                    for r in rows[i:i+64]
                ]

                pred.extend(
                    pipe.mentions(texts)
                )

            result[name] = eval_m1(
                rows, pred
            )

        del pipe

    elif task == "m2":

        model = model.to(dev)

        for name, rows in splits.items():

            items = build(
                "m2",
                tok,
                rows,
                cfg.get("max_len", 200)
            )

            preds = predict(
                model, "m2", items, dev
            )

            result[name] = eval_m2(
                rows,
                [MODALITIES[i] for i in preds]
            )

        del model

    elif task == "m3":

        model = model.to(dev)

        for name, rows in splits.items():

            result[name] = eval_m3(
                model, tok, cfg, rows, dev
            )

        del model

    result["seconds"] = (
        time.perf_counter() - start
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def flatten(result):
    rows = []

    for split in ["all", "test", "holdout"]:

        score = result[split]

        row = {
            "name": result["name"],
            "group": result["group"],
            "task": result["task"],
            "encoder": result["encoder"],
            "tokenizer": result["tokenizer"],
            "seed": result["seed"],
            "split": split,
        }

        if result["task"] == "m1":

            row.update({
                "variable_f1":
                    score["variable"]["f1"],
                "direction_accuracy":
                    score["direction"]["accuracy"],
                "direction_macro_f1":
                    score["direction"]["macro_f1"],
                "direction_coverage":
                    score["direction"][
                        "gold_mention_coverage"
                    ],
                "joint_f1":
                    score["joint"]["f1"],
            })

        else:

            row.update({
                "accuracy":
                    score.get("accuracy"),
                "macro_f1":
                    score.get("macro_f1"),
                "causal_f1":
                    score.get("causal_f1"),
                "n":
                    score.get("n"),
                "skipped":
                    score.get("skipped"),
            })

        rows.append(row)

    return rows


def main():

    ART.mkdir(
        parents=True,
        exist_ok=True
    )

    original = read_gold()
    gold, excluded = clean_gold(original)

    dev = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 80)
    print("MACROPATH GOLD EVALUATION")
    print("=" * 80)
    print("Device:", dev)
    print("Original Gold:", len(original))
    print("Excluded overlap:", len(excluded))
    print("Evaluation Gold:", len(gold))
    print("Split:", Counter(
        r["split"] for r in gold
    ))

    (ART / "excluded.json").write_text(
        json.dumps(
            excluded,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    paths = []

    for folder in [
        "experiments",
        "experiments_ablation"
    ]:

        paths.extend(
            p.parent
            for p in
            (ROOT / folder).glob("*/best.pt")
            if (
                (p.parent / "config.json").exists()
                and "_speed" not in p.parent.name
                and "_debug" not in p.parent.name
            )
        )

    paths = sorted(set(paths))

    print("Found checkpoints:", len(paths))

    print("\n[1] SILVER BASELINE")

    baseline = {}

    for name in ["all", "test", "holdout"]:

        rows = [
            r for r in gold
            if name == "all"
            or r["split"] == name
        ]

        preds = [
            label_sentence(r["text"])
            for r in rows
        ]

        baseline[name] = eval_pipeline(
            rows, preds
        )

    (ART / "silver_baseline.json").write_text(
        json.dumps(
            baseline,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    b = baseline["all"]

    print("Variable F1:", b["m1"]["variable"]["f1"])
    print("Joint F1:", b["m1"]["joint"]["f1"])
    print("Modality accuracy:", b["m2"]["accuracy"])
    print("Modality macro F1:", b["m2"]["macro_f1"])
    print("Causal pair F1:", b["causal_pair"]["f1"])

    print("\n[2] CHECKPOINT EVALUATION")

    results = []
    failures = []

    for i, path in enumerate(paths, 1):

        print(
            f"\n[{i}/{len(paths)}] {path.name}",
            flush=True
        )

        try:

            result = evaluate_checkpoint(
                path, gold, dev
            )

            results.append(result)

            score = result["all"]

            if result["task"] == "m1":

                print(
                    "Variable F1:",
                    round(score["variable"]["f1"], 4)
                )

                print(
                    "Joint F1:",
                    round(score["joint"]["f1"], 4)
                )

            else:

                print(
                    "Macro F1:",
                    score["macro_f1"]
                )

                if result["task"] == "m3":
                    print(
                        "Causal F1:",
                        score["causal_f1"]
                    )

            # Save after every checkpoint.
            (ART / "checkpoint_results.json").write_text(
                json.dumps(
                    results,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

        except Exception as exc:

            failures.append({
                "path": str(path),
                "error": repr(exc)
            })

            print("FAILED:", repr(exc))

    rows = [
        row
        for result in results
        for row in flatten(result)
    ]

    if rows:

        fields = list(dict.fromkeys(
            k for row in rows for k in row
        ))

        with (
            ART / "checkpoint_results.csv"
        ).open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fields
            )

            writer.writeheader()
            writer.writerows(rows)

    print("\n[3] SELECTED MODEL PIPELINE")

    if all(
        (p / "best.pt").exists()
        for p in SELECTED.values()
    ):

        pipe = Pipeline(
            SELECTED["m1"],
            SELECTED["m2"],
            SELECTED["m3"]
        )

        predictions = []

        for i in range(0, len(gold), 64):

            predictions.extend(
                pipe.batch([
                    r["text"]
                    for r in gold[i:i+64]
                ])
            )

        pipeline = {}

        for name in [
            "all", "test", "holdout"
        ]:

            indexes = [
                i
                for i, r in enumerate(gold)
                if name == "all"
                or r["split"] == name
            ]

            pipeline[name] = eval_pipeline(
                [gold[i] for i in indexes],
                [predictions[i] for i in indexes]
            )

        (ART / "selected_pipeline.json").write_text(
            json.dumps(
                pipeline,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        with (
            ART / "selected_predictions.jsonl"
        ).open(
            "w", encoding="utf-8"
        ) as f:

            for r, p in zip(
                gold, predictions
            ):

                f.write(json.dumps({
                    "sid": r["sid"],
                    "split": r["split"],
                    **p
                }, ensure_ascii=False) + "\n")

        print("\nSILVER VS SELECTED MODEL")

        s = baseline["all"]
        m = pipeline["all"]

        comparisons = [
            (
                "Variable F1",
                s["m1"]["variable"]["f1"],
                m["m1"]["variable"]["f1"]
            ),
            (
                "Joint F1",
                s["m1"]["joint"]["f1"],
                m["m1"]["joint"]["f1"]
            ),
            (
                "Modality accuracy",
                s["m2"]["accuracy"],
                m["m2"]["accuracy"]
            ),
            (
                "Modality macro F1",
                s["m2"]["macro_f1"],
                m["m2"]["macro_f1"]
            ),
            (
                "Causal pair F1",
                s["causal_pair"]["f1"],
                m["causal_pair"]["f1"]
            ),
            (
                "Strict causal pair F1",
                s["strict_causal_pair"]["f1"],
                m["strict_causal_pair"]["f1"]
            ),
        ]

        for name, a, b in comparisons:

            print(
                f"{name:25s} "
                f"Silver={a:.4f} "
                f"Model={b:.4f} "
                f"Delta={b-a:+.4f}"
            )

    else:

        print(
            "Selected model checkpoint missing."
        )

    (ART / "failures.json").write_text(
        json.dumps(
            failures,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 80)
    print("GOLD EVALUATION SUMMARY")
    print("=" * 80)
    print("Found:", len(paths))
    print("Completed:", len(results))
    print("Failed:", len(failures))
    print("Output:", ART)


if __name__ == "__main__":
    main()
