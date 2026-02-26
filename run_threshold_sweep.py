#!/usr/bin/env python3
"""Sweep score thresholds and collect P/R/F1 for each model.

Usage:
    python run_threshold_sweep.py [--top-k=20] [--output=output/recall_logs/threshold_sweep.csv]
"""

import csv
import json
import os
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent
SAMPLE_PATH = BASE_DIR / "output/aipqa/SG-AIP_validated_sample200.jsonl"
TEXT_OVERLAP_THRESHOLD = 0.3
TEXT_TYPES = {"text", "list", "code", "aside_text"}

MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
    "internvl3-5-1b",
    "llava",
    "qwen3-vl-flash",
    "qwen3-vl-plus",
]

THRESHOLDS = [round(t / 10, 1) for t in range(3, 10)]  # 0.3 to 0.9


def load_jsonl(path):
    items = []
    with open(path) as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def text_overlap(gold_text, node_text):
    if not gold_text or not node_text:
        return 0.0
    gold_words = set(gold_text.lower().split())
    node_words = set(node_text.lower().split())
    if not gold_words:
        return 0.0
    return len(gold_words & node_words) / len(gold_words)


def parse_evidence(sample):
    figures = {}
    interleaved = sample.get("answer_interleaved", {})
    if isinstance(interleaved, dict):
        for fig_id, fig_data in interleaved.get("figure", {}).items():
            img_path = fig_data.get("img_path", "")
            if img_path:
                figures[fig_id] = os.path.basename(img_path)

    parsed = []
    for item in sample.get("evidence", []):
        m = re.match(r"!\[.*?\]\((figure\d+)\)", item)
        if m:
            basename = figures.get(m.group(1), "")
            if basename:
                parsed.append(("image", basename))
        else:
            if item.strip():
                parsed.append(("text", item.strip()))
    return parsed


def compute_metrics(samples, results, score_threshold=None):
    results_by_qid = {r["q_id"]: r for r in results}

    total_gold = 0
    total_found = 0
    total_retrieved = 0

    for sample in samples:
        result = results_by_qid.get(sample["q_id"])
        if result is None:
            continue

        nodes = result.get("rag_retrieved_nodes", [])
        if score_threshold is not None:
            nodes = [n for n in nodes if (n.get("score") or 0) >= score_threshold]

        image_paths = [n["img_path"] for n in nodes if n.get("img_path")]
        retrieved_text  = sum(1 for n in nodes if n.get("type", "") in TEXT_TYPES)
        retrieved_image = len(image_paths)
        total_retrieved += retrieved_text + retrieved_image

        for etype, evalue in parse_evidence(sample):
            total_gold += 1
            if etype == "text":
                found = any(
                    text_overlap(evalue, n.get("text", "")) >= TEXT_OVERLAP_THRESHOLD
                    for n in nodes
                )
            else:
                found = any(os.path.basename(p) == evalue for p in image_paths)
            if found:
                total_found += 1

    precision = total_found / total_retrieved if total_retrieved > 0 else 0.0
    recall    = total_found / total_gold      if total_gold      > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "found": total_found, "gold": total_gold, "retrieved": total_retrieved}


def main():
    top_k = 20
    output_path = BASE_DIR / "output/recall_logs/threshold_sweep.csv"

    for arg in sys.argv[1:]:
        if arg.startswith("--top-k="):
            top_k = int(arg.split("=")[1])
        elif arg.startswith("--output="):
            output_path = Path(arg.split("=", 1)[1])

    samples = load_jsonl(SAMPLE_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for model in MODELS:
        results_path = BASE_DIR / f"output/aipqa/retrieval_only_{model}_top{top_k}.jsonl"
        if not results_path.exists():
            print(f"  SKIP {model}: {results_path} not found")
            continue

        results = load_jsonl(results_path)
        print(f"\n{model}")
        print(f"  {'threshold':>10}  {'P':>7}  {'R':>7}  {'F1':>7}  retrieved")

        for thr in THRESHOLDS:
            m = compute_metrics(samples, results, score_threshold=thr)
            print(f"  {thr:>10.1f}  {m['precision']:>7.1%}  {m['recall']:>7.1%}  {m['f1']:>7.1%}  {m['retrieved']}")
            rows.append({
                "model": model,
                "threshold": thr,
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "found": m["found"],
                "gold": m["gold"],
                "retrieved": m["retrieved"],
            })

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "threshold", "precision", "recall", "f1", "found", "gold", "retrieved"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()