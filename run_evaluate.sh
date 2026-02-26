#!/bin/bash
#
# Evaluate RAG results and calculate average scores
#
# Supported models:
#   - Gemini: gemini-2.5-flash-lite, gemini-2.5-flash, gemini-2.0-flash, etc.
#   - Qwen-VL: qwen3-vl-plus, qwen3-vl-flash, qwen-vl-max, etc.
#   - InternVL: OpenGVLab/InternVL3-5-8B, internvl3-8b, etc.
#
# Usage:
#   ./run_evaluate.sh <input_jsonl> [model_name]
#
# Examples:
#   ./run_evaluate.sh output/aipqa/AIPQA_results200.jsonl
#   ./run_evaluate.sh output/aipqa/AIPQA_results200.jsonl gemini-2.5-flash
#   ./run_evaluate.sh output/aipqa/AIPQA_results200.jsonl qwen3-vl-plus
#   ./run_evaluate.sh output/aipqa/AIPQA_results200.jsonl OpenGVLab/InternVL3-5-8B
#

set -e

# Arguments
INPUT="${1:-output/aipqa/AIPQA_results200.jsonl}"
MODEL="${2:-gemini-2.5-flash-lite}"

# Output path based on model name
OUTPUT_DIR="output/eval"
mkdir -p "$OUTPUT_DIR"
OUTPUT="${OUTPUT_DIR}/${MODEL}.jsonl"

# Check API key based on model provider
if [[ "$MODEL" == qwen* ]]; then
    if [ -z "$DASHSCOPE_API_KEY" ]; then
        echo "Error: DASHSCOPE_API_KEY environment variable is not set"
        echo "Get your API key from: https://dashscope.console.aliyun.com/"
        exit 1
    fi
    PROVIDER="Qwen (Alibaba)"
elif [[ "$MODEL" == internvl* ]] || [[ "$MODEL" == OpenGVLab* ]]; then
    if [ -z "$HF_TOKEN" ] && [ -z "$HUGGINGFACE_TOKEN" ]; then
        echo "Error: HF_TOKEN or HUGGINGFACE_TOKEN environment variable is not set"
        echo "Get your token from: https://huggingface.co/settings/tokens"
        exit 1
    fi
    PROVIDER="InternVL (Hugging Face)"
else
    if [ -z "$GEMINI_API_KEY" ]; then
        echo "Error: GEMINI_API_KEY environment variable is not set"
        exit 1
    fi
    PROVIDER="Gemini (Google)"
fi

# Check if input exists
if [ ! -f "$INPUT" ]; then
    echo "Error: Input file not found: $INPUT"
    exit 1
fi

echo "=============================================="
echo "  RAG Evaluation"
echo "=============================================="
echo ""
echo "Settings:"
echo "  Input:    $INPUT"
echo "  Output:   $OUTPUT"
echo "  Model:    $MODEL"
echo "  Provider: $PROVIDER"
echo ""

# Run evaluation with lower concurrency to avoid rate limits
python evaluate_rag.py --input "$INPUT" --output "$OUTPUT" --model "$MODEL" --concurrent 3

# Calculate average scores
echo ""
echo "=============================================="
echo "  FINAL SCORES"
echo "=============================================="
python3 -c "
import json

with open('$OUTPUT') as f:
    data = [json.loads(line) for line in f]

total = len(data)
if total == 0:
    print('No data')
    exit()

avg_correctness = sum(d.get('correctness', 0) for d in data) / total
avg_completeness = sum(d.get('completeness', 0) for d in data) / total
avg_relevance = sum(d.get('relevance', 0) for d in data) / total
avg_overall = sum(d.get('average', 0) for d in data) / total

print(f'')
print(f'Total samples: {total}')
print(f'')
print(f'Average Scores (1-5 scale):')
print(f'  Correctness:  {avg_correctness:.2f}')
print(f'  Completeness: {avg_completeness:.2f}')
print(f'  Relevance:    {avg_relevance:.2f}')
print(f'')
print(f'============================================')
print(f'  OVERALL AVERAGE: {avg_overall:.2f} / 5.0')
print(f'============================================')
"
