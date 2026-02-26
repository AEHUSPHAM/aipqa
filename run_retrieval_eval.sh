#!/bin/bash
#
# Evaluate retrieval recall across all description models.
#
# For each model:
#   1. Run rag_retrieve_only.py  -> retrieves nodes, no LLM inference
#   2. Run calculate_recall.py   -> prints recall metrics
#
# Usage:
#   ./run_retrieval_eval.sh [--base-dir=PATH] [--top-k=N] [--stratified]
#
# Examples:
#   ./run_retrieval_eval.sh
#   ./run_retrieval_eval.sh --base-dir=/data/my_doc
#   ./run_retrieval_eval.sh --top-k=15
#   ./run_retrieval_eval.sh --stratified
#

set -e

# ── defaults ──────────────────────────────────────────────────────────────────
TOP_K=10
STRATIFIED=""
RECALL_ONLY=true
THRESHOLD=""
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"   # default: directory of this script

for arg in "$@"; do
    case "$arg" in
        --base-dir=*)   BASE_DIR="${arg#*=}" ;;
        --top-k=*)      TOP_K="${arg#*=}" ;;
        --stratified)   STRATIFIED="--stratified" ;;
        --recall-only)  RECALL_ONLY=true ;;
        --threshold=*)  THRESHOLD="--threshold=${arg#*=}" ;;
    esac
done

# ── description models to evaluate ────────────────────────────────────────────
MODELS=(
#    "gemini-2.5-flash-lite"
#    "gemini-flash-latest"
#    "internvl3-5-1b"
#    "llava"
    "qwen3-vl-flash"
    "qwen3-vl-plus"
)

# ── sanity checks ─────────────────────────────────────────────────────────────
if [ -z "$GEMINI_API_KEY" ]; then
    echo "Error: GEMINI_API_KEY is not set"
    exit 1
fi

LOG_DIR="output/recall_logs"
mkdir -p "$LOG_DIR" output/aipqa

SUMMARY_FILE="$LOG_DIR/summary_top${TOP_K}.txt"
> "$SUMMARY_FILE"

echo "=============================================="
echo "  Retrieval Recall Evaluation"
echo "=============================================="
echo "  top_k:      $TOP_K"
echo "  stratified: ${STRATIFIED:-no}"
echo "  models:     ${#MODELS[@]}"
echo "=============================================="
echo ""

# ── main loop ─────────────────────────────────────────────────────────────────
for MODEL in "${MODELS[@]}"; do
    echo "----------------------------------------------"
    echo "  Description model: $MODEL"
    echo "----------------------------------------------"

    RESULTS_PATH="output/aipqa/retrieval_only_${MODEL}_top${TOP_K}.jsonl"
    RECALL_LOG="$LOG_DIR/recall_${MODEL}_top${TOP_K}.txt"

    # Step 1: retrieval only (no LLM inference)
    if [ "$RECALL_ONLY" = false ]; then
        echo "[1/2] Retrieving..."
        python rag_retrieve_only.py \
            --model="$MODEL" \
            --top-k="$TOP_K" \
            --output-path="$RESULTS_PATH" \
            ${STRATIFIED}
    else
        echo "[1/2] Skipping retrieval (--recall-only)"
        if [ ! -f "$RESULTS_PATH" ]; then
            echo "  Warning: $RESULTS_PATH not found, skipping model $MODEL"
            continue
        fi
    fi

    # Step 2: recall
    echo "[2/2] Calculating recall..."
    python calculate_recall.py --results "$RESULTS_PATH" ${THRESHOLD} | tee "$RECALL_LOG"

    # Extract overall recall line for summary
    OVERALL=$(grep "^Recall:" "$RECALL_LOG" | head -1 || echo "Recall: N/A")
    printf "%-30s %s\n" "$MODEL" "$OVERALL" >> "$SUMMARY_FILE"

    echo ""
done

# ── summary ───────────────────────────────────────────────────────────────────
echo "=============================================="
echo "  SUMMARY  (top_k=$TOP_K, stratified=${STRATIFIED:-no})"
echo "=============================================="
cat "$SUMMARY_FILE"
echo ""
echo "Full recall logs: $LOG_DIR/"