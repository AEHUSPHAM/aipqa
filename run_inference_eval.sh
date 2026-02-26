#!/bin/bash
#
# Run RAG inference with qwen3-vl-flash descriptions across 6 inference models,
# then evaluate each result with evaluate_rag.py.
#
# Usage:
#   ./run_inference_eval.sh [--top-k=N] [--skip-inference] [--skip-eval]
#
# Examples:
#   ./run_inference_eval.sh
#   ./run_inference_eval.sh --top-k=15
#   ./run_inference_eval.sh --skip-inference   # evaluate existing results only
#

set -e

# ── defaults ───────────────────────────────────────────────────────────────────
DESCRIPTION_MODEL="qwen3-vl-flash"
TOP_K=10
SKIP_INFERENCE=false
SKIP_EVAL=false
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

for arg in "$@"; do
    case "$arg" in
        --top-k=*)         TOP_K="${arg#*=}" ;;
        --skip-inference)  SKIP_INFERENCE=true ;;
        --skip-eval)       SKIP_EVAL=true ;;
    esac
done

# ── inference models ───────────────────────────────────────────────────────────
INFERENCE_MODELS=(
#    "gemini-2.5-flash-lite"
#    "gemini-flash-latest"
    "internvl3-5-1b"
#    "llava"
#    "qwen3-vl-flash"
#    "qwen3-vl-plus"
)

# ── sanity checks ──────────────────────────────────────────────────────────────
if [ -z "$GEMINI_API_KEY" ]; then
    echo "Error: GEMINI_API_KEY is not set"
    exit 1
fi

if [ -z "$DASHSCOPE_API_KEY" ]; then
    echo "Error: DASHSCOPE_API_KEY is not set (required for qwen models)"
    exit 1
fi


RESULTS_DIR="$BASE_DIR/output/aipqa"
EVAL_DIR="$BASE_DIR/output/eval"
LOG_DIR="$BASE_DIR/output/inference_logs"
mkdir -p "$RESULTS_DIR" "$EVAL_DIR" "$LOG_DIR"

SUMMARY_FILE="$LOG_DIR/summary_${DESCRIPTION_MODEL}_top${TOP_K}.txt"
> "$SUMMARY_FILE"

echo "=============================================="
echo "  RAG Inference + Evaluation"
echo "=============================================="
echo "  description model: $DESCRIPTION_MODEL"
echo "  top_k:             $TOP_K"
echo "  inference models:  ${#INFERENCE_MODELS[@]}"
echo "=============================================="
echo ""

# ── main loop ──────────────────────────────────────────────────────────────────
for INF_MODEL in "${INFERENCE_MODELS[@]}"; do
    echo "----------------------------------------------"
    echo "  Inference model: $INF_MODEL"
    echo "----------------------------------------------"

    # Output paths
    RESULTS_PATH="$RESULTS_DIR/AIPQA_results200_${DESCRIPTION_MODEL}_${INF_MODEL}.jsonl"
    EVAL_PATH="$EVAL_DIR/${DESCRIPTION_MODEL}_${INF_MODEL}.jsonl"
    INF_LOG="$LOG_DIR/inference_${DESCRIPTION_MODEL}_${INF_MODEL}.log"
    EVAL_LOG="$LOG_DIR/eval_${DESCRIPTION_MODEL}_${INF_MODEL}.log"

    # Step 1: inference
    if [ "$SKIP_INFERENCE" = false ]; then
        echo "[1/2] Running inference..."
        python "$BASE_DIR/rag_query.py" \
            --model="$DESCRIPTION_MODEL" \
            --inference-model="$INF_MODEL" \
            --top-k="$TOP_K" \
            --output-path="$RESULTS_PATH" \
            2>&1 | tee "$INF_LOG"
    else
        echo "[1/2] Skipping inference (--skip-inference)"
        if [ ! -f "$RESULTS_PATH" ]; then
            echo "  Warning: $RESULTS_PATH not found, skipping $INF_MODEL"
            continue
        fi
    fi

    # Step 2: evaluate
    if [ "$SKIP_EVAL" = false ]; then
        echo "[2/2] Evaluating answers..."
        python "$BASE_DIR/evaluate_rag.py" \
            --input  "$RESULTS_PATH" \
            --output "$EVAL_PATH" \
            --model  "gemini-2.5-flash-lite" \
            --concurrent 3 \
            2>&1 | tee "$EVAL_LOG"

        # Extract scores and append to summary
        python3 - <<PYEOF >> "$SUMMARY_FILE"
import json
with open("$EVAL_PATH") as f:
    data = [json.loads(l) for l in f if l.strip()]
n = len(data)
if n == 0:
    print("$INF_MODEL  no data")
else:
    fl = sum(d.get("Fluency",               0) for d in data) / n
    cq = sum(d.get("Citation Quality",      0) for d in data) / n
    ti = sum(d.get("Text-Image Coherence",  0) for d in data) / n
    rl = sum(d.get("Reasoning Logic",       0) for d in data) / n
    fa = sum(d.get("Factuality",            0) for d in data) / n
    ov = sum(d.get("average",               0) for d in data) / n
    print(f"{'$INF_MODEL':<30}  Fl={fl:.2f}  CQ={cq:.2f}  TI={ti:.2f}  RL={rl:.2f}  Fa={fa:.2f}  Avg={ov:.2f}")
PYEOF
    else
        echo "[2/2] Skipping evaluation (--skip-eval)"
    fi

    echo ""
done

# ── summary ────────────────────────────────────────────────────────────────────
echo "=============================================="
echo "  SUMMARY  (desc=$DESCRIPTION_MODEL, top_k=$TOP_K)"
echo "=============================================="
echo "  Model                           Fl    CQ    TI    RL    Fa    Avg"
echo "  -----------------------------------------------------------------"
cat "$SUMMARY_FILE"
echo ""
echo "Logs:    $LOG_DIR/"
echo "Results: $RESULTS_DIR/"
echo "Evals:   $EVAL_DIR/"
