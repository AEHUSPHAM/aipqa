#!/usr/bin/env python3
"""Calculate retrieval recall for RAG results against ground truth evidence.

Measures whether the retriever returned the correct evidence chunks,
independent of whether the generator produced the right answer.

Evidence matching:
  - Text items : word-level overlap >= TEXT_OVERLAP_THRESHOLD against any retrieved node text
  - Image items: basename of hash path must match a basename in rag_image_paths
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).parent
SAMPLE_PATH = BASE_DIR / "output/aipqa/SG-AIP_validated_sample200.jsonl"
DEFAULT_RESULTS_PATH = BASE_DIR / "output/aipqa/retrieval_only_gemini-2.5-flash-lite_top20.jsonl"

TEXT_OVERLAP_THRESHOLD = 0.3


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def text_overlap(gold_text: str, node_text: str) -> float:
    """Word-level overlap: fraction of gold words found in node text."""
    if not gold_text or not node_text:
        return 0.0
    gold_words = set(gold_text.lower().split())
    node_words = set(node_text.lower().split())
    if not gold_words:
        return 0.0
    return len(gold_words & node_words) / len(gold_words)


def parse_evidence(sample: dict) -> list[tuple[str, str]]:
    """Parse evidence list into (type, value) pairs.

    Returns list of:
      ("text",  "<evidence string>")
      ("image", "<hash-basename>.jpg")
    """
    figures = {}
    interleaved = sample.get("answer_interleaved", {})
    if isinstance(interleaved, dict):
        for fig_id, fig_data in interleaved.get("figure", {}).items():
            img_path = fig_data.get("img_path", "")
            if img_path:
                figures[fig_id] = os.path.basename(img_path)  # e.g. "<hash>.jpg"

    parsed = []
    for item in sample.get("evidence", []):
        m = re.match(r"!\[.*?\]\((figure\d+)\)", item)
        if m:
            fig_id = m.group(1)
            basename = figures.get(fig_id, "")
            if basename:
                parsed.append(("image", basename))
        else:
            if item.strip():
                parsed.append(("text", item.strip()))

    return parsed


def check_text_retrieved(gold_text: str, retrieved_nodes: list[dict]) -> bool:
    """Hit if any retrieved node text has overlap >= threshold."""
    for node in retrieved_nodes:
        if text_overlap(gold_text, node.get("text", "")) >= TEXT_OVERLAP_THRESHOLD:
            return True
    return False


def check_image_retrieved(gold_basename: str, image_paths: list[str]) -> bool:
    """Hit if gold image basename matches any retrieved image path basename."""
    for path in image_paths:
        if os.path.basename(path) == gold_basename:
            return True
    return False


def calculate_recall(results_path: Path | None = None, score_threshold: float | None = None):
    rpath = results_path or DEFAULT_RESULTS_PATH
    samples = load_jsonl(SAMPLE_PATH)
    results = load_jsonl(rpath)

    print(f"Sample path:      {SAMPLE_PATH}")
    print(f"Results path:     {rpath}")
    print(f"Score threshold:  {score_threshold if score_threshold is not None else 'none'}")
    print(f"Loaded {len(samples)} samples, {len(results)} results")

    results_by_qid = {r["q_id"]: r for r in results}

    total_gold = 0
    total_found = 0
    total_retrieved = 0   # for precision denominator
    by_type = defaultdict(lambda: {"gold": 0, "found": 0, "retrieved": 0})
    by_qtype = defaultdict(lambda: {"gold": 0, "found": 0, "retrieved": 0})
    per_question = []

    TEXT_TYPES = {"text", "list", "code", "aside_text"}

    for sample in samples:
        q_id = sample["q_id"]
        result = results_by_qid.get(q_id)
        if result is None:
            continue

        retrieved_nodes = result.get("rag_retrieved_nodes", [])
        if score_threshold is not None:
            retrieved_nodes = [n for n in retrieved_nodes if (n.get("score") or 0) >= score_threshold]
        image_paths = [n["img_path"] for n in retrieved_nodes if n.get("img_path")]
        question_type = sample.get("q_type", "unknown")

        # Count retrieved items per type
        q_retrieved_text  = sum(1 for n in retrieved_nodes if n.get("type", "") in TEXT_TYPES)
        q_retrieved_image = len(image_paths)
        q_retrieved = q_retrieved_text + q_retrieved_image
        total_retrieved += q_retrieved
        by_type["text"]["retrieved"]  += q_retrieved_text
        by_type["image"]["retrieved"] += q_retrieved_image
        by_qtype[question_type]["retrieved"] += q_retrieved

        evidence_items = parse_evidence(sample)

        q_gold = 0
        q_found = 0

        for etype, evalue in evidence_items:
            q_gold += 1
            total_gold += 1
            by_type[etype]["gold"] += 1
            by_qtype[question_type]["gold"] += 1

            if etype == "text":
                found = check_text_retrieved(evalue, retrieved_nodes)
            else:  # image
                found = check_image_retrieved(evalue, image_paths)

            if found:
                q_found += 1
                total_found += 1
                by_type[etype]["found"] += 1
                by_qtype[question_type]["found"] += 1

        recall    = q_found / q_gold      if q_gold      > 0 else 0.0
        precision = q_found / q_retrieved if q_retrieved  > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_question.append({
            "q_id": q_id,
            "question": sample.get("question", "")[:80],
            "gold_count": q_gold,
            "found_count": q_found,
            "retrieved_count": q_retrieved,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "question_type": question_type,
        })

    # ── print results ──────────────────────────────────────────────────────────
    overall_precision = total_found / total_retrieved if total_retrieved > 0 else 0.0
    overall_recall    = total_found / total_gold      if total_gold      > 0 else 0.0
    overall_f1        = (2 * overall_precision * overall_recall /
                         (overall_precision + overall_recall)
                         if (overall_precision + overall_recall) > 0 else 0.0)

    print(f"\n{'='*60}")
    print(f"OVERALL RETRIEVAL METRICS")
    print(f"{'='*60}")
    print(f"Gold evidence items: {total_gold}")
    print(f"Found in retrieved:  {total_found}")
    print(f"Total retrieved:     {total_retrieved}")
    print(f"Precision:           {overall_precision:.1%}")
    print(f"Recall:              {overall_recall:.1%}")
    print(f"F1:                  {overall_f1:.1%}")

    print(f"\n{'='*60}")
    print(f"METRICS BY EVIDENCE TYPE")
    print(f"{'='*60}")
    print(f"  {'type':10s}  {'P':>6}  {'R':>6}  {'F1':>6}  found/gold  retr")
    for etype in sorted(by_type.keys()):
        c = by_type[etype]
        p  = c["found"] / c["retrieved"] if c["retrieved"] > 0 else 0.0
        r  = c["found"] / c["gold"]      if c["gold"]      > 0 else 0.0
        f1 = 2*p*r/(p+r) if (p+r) > 0 else 0.0
        print(f"  {etype:10s}  {p:6.1%}  {r:6.1%}  {f1:6.1%}  "
              f"{c['found']:3d}/{c['gold']:3d}       {c['retrieved']:3d}")

    print(f"\n{'='*60}")
    print(f"METRICS BY QUESTION TYPE")
    print(f"{'='*60}")
    print(f"  {'type':25s}  {'P':>6}  {'R':>6}  {'F1':>6}")
    for qtype in sorted(by_qtype.keys()):
        c = by_qtype[qtype]
        p  = c["found"] / c["retrieved"] if c["retrieved"] > 0 else 0.0
        r  = c["found"] / c["gold"]      if c["gold"]      > 0 else 0.0
        f1 = 2*p*r/(p+r) if (p+r) > 0 else 0.0
        print(f"  {qtype:25s}  {p:6.1%}  {r:6.1%}  {f1:6.1%}")

    low_recall = [q for q in per_question if q["recall"] < 1.0 and q["gold_count"] > 0]
    low_recall.sort(key=lambda x: x["recall"])

    print(f"\n{'='*60}")
    print(f"LOW-RECALL QUESTIONS ({len(low_recall)} of {len(per_question)} with recall < 100%)")
    print(f"{'='*60}")
    for q in low_recall[:20]:
        print(f"  q_id={q['q_id']:4d}  P={q['precision']:.0%}  R={q['recall']:.0%}  "
              f"F1={q['f1']:.0%}  ({q['found_count']}/{q['gold_count']})  "
              f"[{q['question_type']}]  {q['question']}")
    if len(low_recall) > 20:
        print(f"  ... and {len(low_recall) - 20} more")

    full_recall_count = sum(1 for q in per_question if q["recall"] == 1.0 and q["gold_count"] > 0)
    zero_recall_count = sum(1 for q in per_question if q["recall"] == 0.0 and q["gold_count"] > 0)
    print(f"\n{'='*60}")
    print(f"QUESTION-LEVEL SUMMARY")
    print(f"{'='*60}")
    print(f"  Questions with 100% recall: {full_recall_count}/{len(per_question)}")
    print(f"  Questions with   0% recall: {zero_recall_count}/{len(per_question)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate retrieval recall")
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Path to retrieval results JSONL",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum similarity score to include a retrieved node (e.g. 0.75)",
    )
    args = parser.parse_args()
    calculate_recall(results_path=args.results, score_threshold=args.threshold)