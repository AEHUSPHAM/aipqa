"""
QA Validator Tool
Uses LLM to validate alignment between questions, gold answers, and evidence sources.
Also reviews the overall quality of generated QA pairs.
"""

import os
import json
from google import genai
from google.genai import types
from pipline_tools import load_jsonl, save_jsonl
from tqdm import tqdm
import time


def initialize_gemini_client():
    """Initialize Gemini client with API key"""
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set")
    return genai.Client(api_key=api_key)


VALIDATION_PROMPT = """You are a QA validation expert. Your task is to evaluate the quality and alignment of a question-answer pair.

Given:
- Question: The question being asked
- Short Answer: A brief gold answer
- Interleaved Answer: A detailed gold answer with evidence references

Evaluate the following criteria and provide scores from 1-5:

1. **Question Clarity** (1-5): Is the question clear, specific, and answerable?
2. **Answer Correctness** (1-5): Does the short answer correctly and directly answer the question?
3. **Answer Completeness** (1-5): Does the interleaved answer provide sufficient detail and context?
4. **Evidence Alignment** (1-5): Are the evidence references in the interleaved answer relevant to the question?
5. **Consistency** (1-5): Are the short answer and interleaved answer consistent with each other?

Also identify any issues:
- Is the question too vague or ambiguous?
- Does the answer contain factual inconsistencies?
- Are there missing evidence references?
- Is the answer overly verbose or off-topic?

Respond in JSON format:
{
    "scores": {
        "question_clarity": <1-5>,
        "answer_correctness": <1-5>,
        "answer_completeness": <1-5>,
        "evidence_alignment": <1-5>,
        "consistency": <1-5>
    },
    "overall_score": <1-5>,
    "is_valid": <true/false>,
    "issues": ["list of identified issues"],
    "recommendation": "<keep/revise/reject>",
    "reasoning": "<brief explanation of the evaluation>"
}

A QA pair is valid if overall_score >= 3 and there are no critical issues.
Recommendation:
- "keep": overall_score >= 4, no issues
- "revise": overall_score >= 3, minor issues that can be fixed
- "reject": overall_score < 3 or critical issues
"""


def validate_qa_pair(client, question, short_answer, interleaved_answer, model="gemini-flash-lite-latest",
                     temperature=0.3, max_retries=3, timeout=30):
    """
    Validate a single QA pair using LLM.

    Args:
        client: Gemini client
        question: The question text
        short_answer: Short gold answer
        interleaved_answer: Detailed answer with evidence
        model: Model to use
        temperature: Sampling temperature
        max_retries: Max retry attempts
        timeout: Timeout per attempt

    Returns:
        dict: Validation result with scores and recommendations
    """
    # Build the prompt
    user_content = f"""Please evaluate this QA pair:

**Question:**
{question}

**Short Answer:**
{short_answer}

**Interleaved Answer (with evidence):**
{interleaved_answer}
"""

    contents = [VALIDATION_PROMPT, user_content]

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=1024,
                    response_mime_type="application/json"
                )
            )

            result = json.loads(response.text)
            return result

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            else:
                return {
                    "scores": {
                        "question_clarity": 0,
                        "answer_correctness": 0,
                        "answer_completeness": 0,
                        "evidence_alignment": 0,
                        "consistency": 0
                    },
                    "overall_score": 0,
                    "is_valid": False,
                    "issues": [f"Validation failed: {str(e)}"],
                    "recommendation": "reject",
                    "reasoning": "API call failed"
                }


def validate_qa_dataset(input_jsonl, output_jsonl, model="gemini-flash-lite-latest",
                        temperature=0.3, max_retries=3, timeout=30,
                        min_score=3.0, batch_delay=0.5):
    """
    Validate all QA pairs in a dataset and filter based on quality.

    Args:
        input_jsonl: Path to input JSONL file with QA pairs
        output_jsonl: Path to save validated/filtered QA pairs
        model: Model to use for validation
        temperature: Sampling temperature
        max_retries: Max retry attempts per item
        timeout: Timeout per attempt
        min_score: Minimum overall score to keep (default 3.0)
        batch_delay: Delay between API calls to avoid rate limiting

    Returns:
        dict: Summary statistics of validation
    """
    client = initialize_gemini_client()
    data = load_jsonl(input_jsonl)

    validated_items = []
    stats = {
        "total": len(data),
        "valid": 0,
        "invalid": 0,
        "kept": 0,
        "revised_needed": 0,
        "rejected": 0,
        "avg_scores": {
            "question_clarity": 0,
            "answer_correctness": 0,
            "answer_completeness": 0,
            "evidence_alignment": 0,
            "consistency": 0,
            "overall": 0
        }
    }

    print(f"Validating {len(data)} QA pairs...")

    for item in tqdm(data, desc="Validating QA pairs"):
        # Extract relevant fields - handle different data formats
        question = item.get("question", "")

        # Handle different answer field names
        short_answer = item.get("answer_short", item.get("gold_answer_short", ""))
        interleaved = item.get("answer_interleaved", item.get("gold_answer_interleaved", {}))

        # Convert interleaved answer to string if it's a dict
        if isinstance(interleaved, dict):
            interleaved_str = json.dumps(interleaved, indent=2)
        else:
            interleaved_str = str(interleaved)

        # Validate
        validation = validate_qa_pair(
            client, question, short_answer, interleaved_str,
            model=model, temperature=temperature,
            max_retries=max_retries, timeout=timeout
        )

        # Add validation results to item
        item["validation"] = validation

        # Update stats
        if validation.get("is_valid", False):
            stats["valid"] += 1
        else:
            stats["invalid"] += 1

        recommendation = validation.get("recommendation", "reject")
        if recommendation == "keep":
            stats["kept"] += 1
        elif recommendation == "revise":
            stats["revised_needed"] += 1
        else:
            stats["rejected"] += 1

        # Accumulate scores
        scores = validation.get("scores", {})
        for key in stats["avg_scores"]:
            if key == "overall":
                stats["avg_scores"][key] += validation.get("overall_score", 0)
            else:
                stats["avg_scores"][key] += scores.get(key, 0)

        # Keep items above threshold
        if validation.get("overall_score", 0) >= min_score:
            validated_items.append(item)

        time.sleep(batch_delay)

    # Calculate averages
    for key in stats["avg_scores"]:
        stats["avg_scores"][key] /= max(stats["total"], 1)

    # Save validated items
    save_jsonl(validated_items, output_jsonl)

    print(f"\n=== Validation Summary ===")
    print(f"Total QA pairs: {stats['total']}")
    print(f"Valid: {stats['valid']} ({100*stats['valid']/max(stats['total'],1):.1f}%)")
    print(f"Invalid: {stats['invalid']} ({100*stats['invalid']/max(stats['total'],1):.1f}%)")
    print(f"\nRecommendations:")
    print(f"  Keep: {stats['kept']}")
    print(f"  Revise needed: {stats['revised_needed']}")
    print(f"  Reject: {stats['rejected']}")
    print(f"\nAverage Scores:")
    for key, value in stats["avg_scores"].items():
        print(f"  {key}: {value:.2f}")
    print(f"\nSaved {len(validated_items)} validated items to {output_jsonl}")

    return stats


def validate_with_report(input_jsonl, output_jsonl, report_jsonl,
                         model="gemini-flash-lite-latest", min_score=3.0):
    """
    Validate QA pairs and generate a detailed report.

    Args:
        input_jsonl: Input QA pairs
        output_jsonl: Filtered valid QA pairs
        report_jsonl: Full report with all validations
        model: Model to use
        min_score: Minimum score threshold

    Returns:
        dict: Validation statistics
    """
    client = initialize_gemini_client()
    data = load_jsonl(input_jsonl)

    validated_items = []
    all_items = []

    print(f"Validating {len(data)} QA pairs with full report...")

    for item in tqdm(data, desc="Validating"):
        question = item.get("question", "")
        short_answer = item.get("answer_short", item.get("gold_answer_short", ""))
        interleaved = item.get("answer_interleaved", item.get("gold_answer_interleaved", {}))

        if isinstance(interleaved, dict):
            interleaved_str = json.dumps(interleaved, indent=2)
        else:
            interleaved_str = str(interleaved)

        validation = validate_qa_pair(client, question, short_answer, interleaved_str, model=model)

        item_with_validation = item.copy()
        item_with_validation["validation"] = validation
        all_items.append(item_with_validation)

        if validation.get("overall_score", 0) >= min_score:
            validated_items.append(item)

        time.sleep(0.5)

    # Save outputs
    save_jsonl(validated_items, output_jsonl)
    save_jsonl(all_items, report_jsonl)

    # Calculate stats
    valid_count = sum(1 for item in all_items if item["validation"].get("is_valid", False))
    kept_count = len(validated_items)

    print(f"\nValidation complete:")
    print(f"  Total: {len(data)}")
    print(f"  Valid: {valid_count}")
    print(f"  Kept (score >= {min_score}): {kept_count}")
    print(f"  Saved validated items to: {output_jsonl}")
    print(f"  Saved full report to: {report_jsonl}")

    return {
        "total": len(data),
        "valid": valid_count,
        "kept": kept_count
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python tools_qa_validator.py <input_jsonl> <output_jsonl> [min_score] [model]")
        print("  input_jsonl:  Path to input JSONL with QA pairs")
        print("  output_jsonl: Path for filtered valid QA pairs")
        print("  min_score:    Minimum overall score to keep (default: 3.0)")
        print("  model:        Gemini model to use (default: gemini-flash-lite-latest)")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    min_score = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
    model = sys.argv[4] if len(sys.argv) > 4 else "gemini-flash-lite-latest"

    stats = validate_qa_dataset(input_path, output_path, model=model, min_score=min_score)
