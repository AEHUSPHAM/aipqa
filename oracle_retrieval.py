#!/usr/bin/env python3
"""Oracle retrieval: feed gold evidence directly to the LLM and measure answer accuracy.

This answers: given perfect retrieval, can the LLM produce the correct answer?
Outputs the same format as rag_query.py so evaluate_rag.py can judge the results.

Usage:
    GEMINI_API_KEY=... python oracle_retrieval.py
    python evaluate_rag.py --input output/single_aip/SG-AIP_oracle_results200.jsonl \
                           --output output/single_aip/SG-AIP_oracle_eval200.jsonl
"""

import json
import os
from pathlib import Path

from tqdm import tqdm

from google import genai
from google.genai import types

BASE_DIR = Path(__file__).parent
SAMPLE_PATH = BASE_DIR / "output/single_aip/SG-AIP_quotes15_sample200.jsonl"
OUTPUT_PATH = BASE_DIR / "output/single_aip/SG-AIP_oracle_results200.jsonl"
PATHRECORD_PATH = BASE_DIR / "test/SG-AIP/hybrid_auto/pathrecord.json"

QA_PROMPT = (
    "You are an expert Air Traffic Management (ATM) assistant.\n\n"
    "Given the following evidence (text and images), answer the question.\n"
    "Focus on actionable, operational details. Give a direct, concise answer.\n\n"
    "---------------------\n"
    "Text evidence:\n{text_evidence}\n"
    "---------------------\n"
    "Question: {question}\n"
    "Answer: "
)


def build_pathrecord_lookup() -> dict[str, str]:
    """hybrid_auto_imageN.jpg filename -> absolute hash-based img_path."""
    with open(PATHRECORD_PATH) as f:
        records = json.load(f)
    lookup = {}
    for rec in records:
        path2 = rec.get("path2", "")
        img_path = rec.get("img_path", "")
        if path2 and img_path:
            filename = os.path.basename(path2)
            lookup[filename] = img_path  # already absolute
    return lookup


def load_image_part(path: str) -> types.Part | None:
    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        return None
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    return types.Part.from_bytes(data=data, mime_type=mime)


def load_samples() -> list[dict]:
    samples = []
    with open(SAMPLE_PATH) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples


def collect_gold_evidence(sample: dict, pathrecord: dict[str, str]):
    """Extract gold text and image paths from a sample.

    Returns (text_parts: list[str], image_paths: list[str])
    """
    gold_ids = set(sample.get("gold_quotes", []))
    if not gold_ids:
        return [], []

    text_quotes_map = {q["quote_id"]: q for q in sample.get("text_quotes", [])}
    img_quotes_map = {q["quote_id"]: q for q in sample.get("img_quotes", [])}

    text_parts = []
    image_paths = []

    for gq_id in sample.get("gold_quotes", []):
        if gq_id in text_quotes_map:
            tq = text_quotes_map[gq_id]
            text_parts.append(tq.get("text", ""))
        elif gq_id in img_quotes_map:
            iq = img_quotes_map[gq_id]
            gt_filename = os.path.basename(iq.get("img_path", ""))
            abs_path = pathrecord.get(gt_filename, "")
            if abs_path:
                image_paths.append(abs_path)

    return text_parts, image_paths


def run_oracle():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY environment variable")

    client = genai.Client(api_key=api_key)
    pathrecord = build_pathrecord_lookup()
    samples = load_samples()

    print(f"Loaded {len(samples)} samples, {len(pathrecord)} pathrecord entries")
    print(f"Output: {OUTPUT_PATH}\n")

    with open(OUTPUT_PATH, "w") as out_f:
        for sample in tqdm(samples, desc="Oracle inference"):
            q_id = sample.get("q_id")
            question = sample.get("question", "")

            try:
                text_parts, image_paths = collect_gold_evidence(sample, pathrecord)

                # Build multimodal contents: images first, then text prompt
                contents = []
                for img_path in image_paths:
                    part = load_image_part(img_path)
                    if part is not None:
                        contents.append(part)

                text_evidence = "\n\n".join(text_parts) if text_parts else "(see images above)"
                prompt = QA_PROMPT.format(
                    text_evidence=text_evidence,
                    question=question,
                )
                contents.append(prompt)

                response = client.models.generate_content(
                    model="gemini-2.5-flash-lite",
                    contents=contents,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        max_output_tokens=2048,
                    ),
                )
                oracle_answer = response.text.strip()

            except Exception as e:
                oracle_answer = f"ERROR: {e}"

            result = {
                "q_id": q_id,
                "question": question,
                "gold_answer_short": sample.get("answer_short", ""),
                "gold_answer_interleaved": sample.get("answer_interleaved", ""),
                "rag_answer": oracle_answer,
                "rag_source_pages": [],
                "question_type": sample.get("question_type", ""),
                "evidence_modality_type": sample.get("evidence_modality_type", []),
                "gold_text_count": len(text_parts),
                "gold_image_count": len(image_paths),
            }
            out_f.write(json.dumps(result) + "\n")

    print(f"\nDone! Results saved to {OUTPUT_PATH}")
    print(f"Run evaluation with:")
    print(f"  python evaluate_rag.py --input {OUTPUT_PATH} "
          f"--output output/single_aip/SG-AIP_oracle_eval200.jsonl")


if __name__ == "__main__":
    run_oracle()
