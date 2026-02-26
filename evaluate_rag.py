#!/usr/bin/env python3
"""
Evaluate RAG inference results against gold answers using LLM as a judge.

Supported providers:
- Gemini (Google): models starting with 'gemini-'
- Qwen-VL (Alibaba): models starting with 'qwen'
- InternVL (Hugging Face): models starting with 'internvl' or 'OpenGVLab'

This script:
1. Loads RAG results from JSONL file
2. Uses LLM to judge if the RAG answer is correct compared to the gold answer
3. Computes accuracy metrics (correctness, completeness, relevance)
4. Saves detailed evaluation results

Usage:
    python evaluate_rag.py [OPTIONS]

Options:
    --model MODEL         Model to use (default: gemini-2.5-flash-lite)
                          Gemini: gemini-2.5-flash-lite, gemini-2.5-flash, etc.
                          Qwen: qwen3-vl-plus, qwen3-vl-flash, qwen-vl-max, etc.
    --concurrent N        Max concurrent API calls (default: 5)
    --input PATH          Input results JSONL path
    --output PATH         Output evaluation JSONL path
"""

import argparse
import asyncio
import json
import os
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

warnings.filterwarnings("ignore", message=".*non-text parts.*")

# Provider detection
def get_provider(model: str) -> str:
    """Detect provider based on model name."""
    if model.startswith("qwen"):
        return "qwen"
    elif model.startswith("internvl") or model.startswith("OpenGVLab"):
        return "internvl"
    return "gemini"


JUDGE_PROMPT = """You are a helpful content evaluation assistant. You will receive a question, a short answer, a perfect answer and an interleaved answer. Your task is to evaluate the quality of the interleaved answer with scores.

1. **Understand evidence**:
   - Analyse and comprehend the question and short answer, identifying the key evidence it requires.
   - Analyse and comprehend the perfect answer, accurately identifying the key information they contain.
   - Analyse and comprehend the interleaved answer, identifying the information they contain..
   - In interleaved answer, images are cited using the format `![{{summary}}](image index)`, where summary corresponds to a short summary of the image; Texts are cited using the [text{{quote_id}}] format.


2. **Scoring Criteria**:
   - Evaluate the quality of the interleaved answer based on the following scoring criteria, assigning a specific score for each aspect.
   - 0: The answer completely fails to meet the requirement, or is entirely irrelevant .
   - 1: The answer completely fails to meet the requirement, with significant errors, missing information, or weak justification that severely impact the overall quality.
   - 2: The answer partly meets the requirement but contains noticeable gaps, minor inaccuracies, or readability issues.
   - 3: The answer moderately meets the requirement, but small inconsistencies, lack of clarity, or minor justification issues remain.
   - 4: The answer largely meets the requirement with minor imperfections.
   - 5: The answer perfectly meets the requirement, is flawless, well-structured, and highly relevant.



3. **Scoring Aspects**:
   - The following scoring criteria are independent of each other, when scoring, make sure each item is evaluated independently, objectively, and fairly, one option should not influence the scores of other options.
   - 1. Fluency : Is the interleaved answer grammatically correct, coherent, and easy to read? does it flow naturally?
   - 2. Citation Quality: Is the placement of the citation positioned appropriately? does the citation appear at a key point in the response where it is necessary for supporting the answer, or is its placement illogical or irrelevant?
   - 3. Text-Image Coherence: Through image summary, do the text and image complement each other seamlessly? is each image integrated into the narrative in a way that enhances the overall understanding?
   - 4. Reasoning Logic: Is the interleaved answer follows a logical, well-structured and clear reasoning process, check if the steps taken are in a rational and systematic manner.
   - 5. Factuality: Does the interleaved answer overall reasoning and framework align with the perfect answer? are there any major factual inaccuracies or misleading information?



4. **Response**:
   - should be structured as a JSON object following this fixed format: `'Aspect': score`
   - For example, the response should be:{{"Fluency": score, "Citation Quality": score, "Text-Image Coherence": score, "Reasoning Logic": score, "Factuality": score}}
   - Provide only the integer scores in the specified format. Do not include additional details beyond score.

Question: {question}

Short Answer: {short_answer}

Perfect Answer: {perfect_answer}

Interleaved Answer: {interleaved_answer}
"""


SCORE_KEYS = ["Fluency", "Citation Quality", "Text-Image Coherence", "Reasoning Logic", "Factuality"]


def _parse_scores(result: dict) -> dict:
    """Extract the 5 aspect scores and compute average."""
    scores = {k: result.get(k, 0) for k in SCORE_KEYS}
    scores["average"] = round(sum(scores.values()) / len(SCORE_KEYS), 2)
    return scores


def _empty_scores(error: str = "") -> dict:
    scores = {k: 0 for k in SCORE_KEYS}
    scores["average"] = 0
    if error:
        scores["error"] = error
    return scores


async def judge_answer_gemini(
    question: str,
    short_answer: str,
    perfect_answer: str,
    interleaved_answer: str,
    model: str = "gemini-2.5-flash-lite",
    api_key: str = None,
) -> dict:
    """Use Gemini to evaluate interleaved answer quality."""
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise ImportError("Please install google-genai: pip install google-genai")

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return _empty_scores("No API key found")

    client = genai.Client(api_key=api_key)

    prompt = JUDGE_PROMPT.format(
        question=question,
        short_answer=short_answer,
        perfect_answer=perfect_answer,
        interleaved_answer=interleaved_answer[:3000],
    )

    for attempt in range(3):  # Retry up to 3 times
        try:
            response = client.models.generate_content(
                model=model,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=1024,
                    response_mime_type="application/json",
                ),
            )

            response_text = ""
            try:
                response_text = response.text.strip()
            except Exception:
                if response.candidates and response.candidates[0].content.parts:
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, "text") and part.text:
                            response_text = part.text.strip()
                            break

            if not response_text:
                if attempt < 2:
                    await asyncio.sleep(1)
                    continue
                return {"correct": False, "relevance": "none", "error": "Empty response"}

            # Handle markdown code blocks
            if response_text.startswith("```"):
                lines = response_text.split("\n")
                if lines[-1].strip() == "```":
                    response_text = "\n".join(lines[1:-1])
                else:
                    response_text = "\n".join(lines[1:])

            try:
                result = json.loads(response_text)
                return _parse_scores(result)
            except json.JSONDecodeError:
                if attempt < 2 and len(response_text) < 100:
                    await asyncio.sleep(1)
                    continue
                return _empty_scores("JSON parse error")

        except Exception as e:
            if attempt < 2:
                await asyncio.sleep(1)
                continue
            return _empty_scores(str(e))


async def judge_answer_qwen(
    question: str,
    short_answer: str,
    perfect_answer: str,
    interleaved_answer: str,
    model: str = "qwen3-vl-plus",
    api_key: str = None,
) -> dict:
    """Use Qwen-VL to evaluate interleaved answer quality."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("Please install openai: pip install openai")

    api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        return {"error": "No DASHSCOPE_API_KEY found", "correct": False}

    # Qwen uses OpenAI-compatible API
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )

    prompt = JUDGE_PROMPT.format(
        question=question,
        short_answer=short_answer,
        perfect_answer=perfect_answer,
        interleaved_answer=interleaved_answer[:3000],
    )

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator. Respond only with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=1024,
            )

            response_text = response.choices[0].message.content.strip()

            if not response_text:
                if attempt < 2:
                    await asyncio.sleep(1)
                    continue
                return _empty_scores("Empty response")

            if response_text.startswith("```"):
                lines = response_text.split("\n")
                if lines[-1].strip() == "```":
                    response_text = "\n".join(lines[1:-1])
                else:
                    response_text = "\n".join(lines[1:])

            try:
                result = json.loads(response_text)
                return _parse_scores(result)
            except json.JSONDecodeError:
                if attempt < 2 and len(response_text) < 100:
                    await asyncio.sleep(1)
                    continue
                return _empty_scores("JSON parse error")

        except Exception as e:
            if attempt < 2:
                await asyncio.sleep(1)
                continue
            return _empty_scores(str(e))


async def judge_answer_internvl(
    question: str,
    short_answer: str,
    perfect_answer: str,
    interleaved_answer: str,
    model: str = "OpenGVLab/InternVL3-5-8B",
    api_key: str = None,
) -> dict:
    """Use InternVL via Hugging Face to evaluate interleaved answer quality."""
    try:
        from huggingface_hub import InferenceClient
    except ImportError:
        raise ImportError("Please install huggingface_hub: pip install huggingface_hub")

    api_key = api_key or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not api_key:
        return {"error": "No HF_TOKEN found", "correct": False}

    client = InferenceClient(token=api_key)

    prompt = JUDGE_PROMPT.format(
        question=question,
        short_answer=short_answer,
        perfect_answer=perfect_answer,
        interleaved_answer=interleaved_answer[:3000],
    )

    for attempt in range(3):
        try:
            response = client.chat_completion(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator. Respond only with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1024,
            )

            response_text = response.choices[0].message.content.strip()

            if not response_text:
                if attempt < 2:
                    await asyncio.sleep(1)
                    continue
                return _empty_scores("Empty response")

            if response_text.startswith("```"):
                lines = response_text.split("\n")
                if lines[-1].strip() == "```":
                    response_text = "\n".join(lines[1:-1])
                else:
                    response_text = "\n".join(lines[1:])

            try:
                result = json.loads(response_text)
                return _parse_scores(result)
            except json.JSONDecodeError:
                if attempt < 2 and len(response_text) < 100:
                    await asyncio.sleep(1)
                    continue
                return _empty_scores("JSON parse error")

        except Exception as e:
            if attempt < 2:
                await asyncio.sleep(1)
                continue
            return _empty_scores(str(e))


async def judge_answer(
    question: str,
    short_answer: str,
    perfect_answer: str,
    interleaved_answer: str,
    model: str = "gemini-2.5-flash-lite",
    api_key: str = None,
) -> dict:
    """Route to appropriate provider based on model name."""
    provider = get_provider(model)
    if provider == "qwen":
        return await judge_answer_qwen(question, short_answer, perfect_answer, interleaved_answer, model, api_key)
    elif provider == "internvl":
        return await judge_answer_internvl(question, short_answer, perfect_answer, interleaved_answer, model, api_key)
    else:
        return await judge_answer_gemini(question, short_answer, perfect_answer, interleaved_answer, model, api_key)


async def evaluate_all(
    results: list[dict],
    model: str = "gemini-2.5-flash-lite",
    max_concurrent: int = 5,
) -> list[dict]:
    """Evaluate all RAG results with rate limiting."""
    evaluations = []
    semaphore = asyncio.Semaphore(max_concurrent)

    async def evaluate_one(entry: dict) -> dict:
        async with semaphore:
            # perfect_answer: gold interleaved answer (multimodal reference)
            perfect_answer = entry.get("gold_answer_interleaved", "")
            if isinstance(perfect_answer, dict):
                perfect_answer = json.dumps(perfect_answer)
            scores = await judge_answer(
                question=entry["question"],
                short_answer=entry.get("gold_answer_short", ""),
                perfect_answer=perfect_answer,
                interleaved_answer=entry.get("rag_answer", ""),
                model=model,
            )
            return {
                "q_id": entry.get("q_id"),
                "Fluency":               scores.get("Fluency", 0),
                "Citation Quality":      scores.get("Citation Quality", 0),
                "Text-Image Coherence":  scores.get("Text-Image Coherence", 0),
                "Reasoning Logic":       scores.get("Reasoning Logic", 0),
                "Factuality":            scores.get("Factuality", 0),
                "average":               scores.get("average", 0),
            }

    batch_size = max_concurrent
    with tqdm(total=len(results), desc="Evaluating") as pbar:
        for i in range(0, len(results), batch_size):
            batch = results[i : i + batch_size]
            tasks = [evaluate_one(entry) for entry in batch]
            batch_results = await asyncio.gather(*tasks)
            evaluations.extend(batch_results)
            pbar.update(len(batch))

            if i + batch_size < len(results):
                await asyncio.sleep(2.0)  # Longer delay to avoid rate limits

    return evaluations


def print_metrics(evaluations: list[dict]):
    """Print score metrics."""
    total = len(evaluations)
    if total == 0:
        print("No evaluations to display")
        return

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total samples:  {total}")
    print()
    print("Average Scores (0-5 scale):")
    for key in SCORE_KEYS:
        avg = sum(e.get(key, 0) for e in evaluations) / total
        print(f"  {key:<25} {avg:.2f}")
    avg_overall = sum(e.get("average", 0) for e in evaluations) / total
    print(f"  {'─' * 35}")
    print(f"  {'OVERALL':<25} {avg_overall:.2f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate RAG results against gold answers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash-lite",
        help="Model for judging. Gemini: gemini-2.5-flash-lite, Qwen: qwen3-vl-plus, InternVL: OpenGVLab/InternVL3-5-8B (default: gemini-2.5-flash-lite)",
    )
    parser.add_argument(
        "--concurrent",
        type=int,
        default=5,
        help="Max concurrent API calls (default: 5)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="output/single_aip/SG-AIP_rag_results200.jsonl",
        help="Input RAG results JSONL",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/single_aip/SG-AIP_rag_eval200.jsonl",
        help="Output evaluation JSONL",
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        print("Run rag_query.py first to generate RAG results.")
        return 1

    # Check API key based on provider
    provider = get_provider(args.model)
    if provider == "qwen":
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            print("Error: Set DASHSCOPE_API_KEY environment variable for Qwen models")
            print("Get your API key from: https://dashscope.console.aliyun.com/")
            return 1
    elif provider == "internvl":
        api_key = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if not api_key:
            print("Error: Set HF_TOKEN or HUGGINGFACE_TOKEN environment variable for InternVL models")
            print("Get your token from: https://huggingface.co/settings/tokens")
            return 1
    else:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            print("Error: Set GEMINI_API_KEY or GOOGLE_API_KEY environment variable")
            return 1

    # Load results
    results = []
    with open(input_path) as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
    print(f"Loaded {len(results)} RAG results from {input_path}")

    # Evaluate
    print(f"Judging with model: {args.model} (provider: {provider}), concurrency: {args.concurrent}")
    evaluations = await evaluate_all(
        results, model=args.model, max_concurrent=args.concurrent
    )

    # Save detailed results
    with open(output_path, "w") as f:
        for entry in evaluations:
            f.write(json.dumps(entry) + "\n")
    print(f"Detailed results saved to {output_path}")

    # Print metrics
    print_metrics(evaluations)

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
