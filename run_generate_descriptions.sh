#!/bin/bash
#
# Generate descriptions for images and tables in content_list.json
#
# Supported models:
#   - Gemini: gemini-2.0-flash-lite, gemini-2.0-flash, gemini-2.5-flash, etc.
#   - Qwen-VL: qwen3-vl-plus, qwen3-vl-flash, qwen-vl-max, etc.
#   - InternVL: OpenGVLab/InternVL3-5-8B, internvl3-8b, etc.
#
# Usage:
#   ./run_generate_descriptions.sh <model_name>
#
# Examples:
#   ./run_generate_descriptions.sh gemini-2.0-flash-lite
#   ./run_generate_descriptions.sh gemini-2.5-flash
#   ./run_generate_descriptions.sh qwen3-vl-plus
#   ./run_generate_descriptions.sh OpenGVLab/InternVL3-5-8B
#

set -e

# Default values
MODEL="${1:-gemini-2.0-flash-lite}"
CONTENT_LIST="test/SG-AIP/hybrid_auto/SG-AIP_content_list.json"
OUTPUT_DIR="description"
OUTPUT="${OUTPUT_DIR}/SG-AIP_content_list_${MODEL}.json"
IMAGES_DIR="test/SG-AIP/hybrid_auto"
DELAY=0.3

# Create output directory if not exists
mkdir -p "$OUTPUT_DIR"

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
        echo "Please set it with: export GEMINI_API_KEY=your_api_key"
        exit 1
    fi
    PROVIDER="Gemini (Google)"
fi

# Check if content_list exists
if [ ! -f "$CONTENT_LIST" ]; then
    echo "Error: Content list not found: $CONTENT_LIST"
    exit 1
fi

echo "=============================================="
echo "  Generate Descriptions for Images & Tables"
echo "=============================================="
echo ""
echo "Settings:"
echo "  Model:        $MODEL"
echo "  Provider:     $PROVIDER"
echo "  Content list: $CONTENT_LIST"
echo "  Output:       $OUTPUT"
echo "  Images dir:   $IMAGES_DIR"
echo "  API delay:    ${DELAY}s"
echo ""

# Run the script with --force to regenerate ALL descriptions
python tools_generate_descriptions.py "$CONTENT_LIST" \
    --output "$OUTPUT" \
    --images-dir "$IMAGES_DIR" \
    --model "$MODEL" \
    --delay "$DELAY" \
    --force

echo ""
echo "=============================================="
echo "  Done! Next steps:"
echo "=============================================="
echo ""
echo "1. Review the generated descriptions:"
echo "   python3 -c \"import json; d=json.load(open('$OUTPUT')); print([e for e in d if e.get('type')=='table' and e.get('table_caption_generated')][:3])\""
echo ""
echo "2. Replace original content_list:"
echo "   cp $OUTPUT $CONTENT_LIST"
echo ""
echo "3. Rebuild the search index:"
echo "   rm -rf aip_storage/"
echo "   python rag_query.py --top-k=10"
echo ""
