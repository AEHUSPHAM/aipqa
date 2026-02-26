#!/usr/bin/env python3
"""RAG inference on SG-AIP sample set using LlamaIndex + Gemini (multimodal)."""

import base64
import json
import os
from pathlib import Path

from tqdm import tqdm

from llama_index.core import Document, PromptTemplate, Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
import torch
torch.set_num_threads(1)

# ── Provider detection (mirrors tools_generate_descriptions.py) ───────────────

# Map short model names (used in filenames) to full API model IDs
INFERENCE_MODEL_MAP = {
    "internvl3-5-1b": "OpenGVLab/InternVL3_5-1B",
    "llava":          "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
}


def get_provider(model: str) -> str:
    full = INFERENCE_MODEL_MAP.get(model, model)
    if full.startswith("qwen"):
        return "qwen"
    elif full.startswith("internvl") or full.startswith("OpenGVLab"):
        return "internvl"
    elif full.lower().startswith("llava"):
        return "llava"
    return "gemini"


def _full_model_name(model: str) -> str:
    return INFERENCE_MODEL_MAP.get(model, model)


def _load_image_b64(path: str) -> tuple[str, str] | None:
    """Return (base64_string, mime_type) for an image file."""
    if not os.path.exists(path):
        return None
    ext = path.lower().rsplit(".", 1)[-1]
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(ext, "image/jpeg")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8"), mime

# Default paths (can be overridden via command line)
DEFAULT_DATA_PATH = Path(__file__).parent / "test/SG-AIP/hybrid_auto/SG-AIP_content_list.json"
DEFAULT_IMAGES_DIR = Path(__file__).parent / "test/SG-AIP/hybrid_auto"
DEFAULT_STORAGE_DIR = Path(__file__).parent / "aip_storage"
DEFAULT_SAMPLE_PATH = Path(__file__).parent / "output/aipqa/SG-AIP_validated_sample200.jsonl"
DEFAULT_OUTPUT_PATH = Path(__file__).parent / "output/aipqa/AIPQA_results200.jsonl"
DEFAULT_INFERENCE_MODEL = "gemini-2.5-flash-lite"

# Active paths (set by main or defaults)
DATA_PATH = DEFAULT_DATA_PATH
IMAGES_DIR = DEFAULT_IMAGES_DIR
STORAGE_DIR = DEFAULT_STORAGE_DIR
SAMPLE_PATH = DEFAULT_SAMPLE_PATH
OUTPUT_PATH = DEFAULT_OUTPUT_PATH

NOISE_TYPES = {"header", "footer", "page_number"}


def load_documents() -> list[Document]:
    """Load and preprocess the SG-AIP JSON into LlamaIndex Documents."""
    with open(DATA_PATH) as f:
        elements = json.load(f)

    docs = []
    for elem in elements:
        elem_type = elem.get("type", "")
        if elem_type in NOISE_TYPES:
            continue

        # Skip elements marked for skipping (e.g., empty tables)
        if elem.get("skip_indexing"):
            continue

        page_idx = elem.get("page_idx", -1)
        img_path = elem.get("img_path", "")

        if elem_type == "image":
            # Use image caption/description only as searchable text
            caption_parts = elem.get("image_caption", [])
            content = " ".join(caption_parts).strip()
            if not content:
                content = "[image]"
            metadata = {
                "page_idx": page_idx,
                "type": "image",
                "img_description": content,  # Store description in metadata
            }
            if img_path:
                metadata["img_path"] = str(IMAGES_DIR / img_path)
            docs.append(Document(text=content, metadata=metadata))
            continue

        if elem_type == "text":
            content = elem.get("text", "").strip()
        elif elem_type == "table":
            # Index table by caption (description) + body
            caption = elem.get("table_caption", "")
            if isinstance(caption, list):
                caption = " ".join(caption).strip()
            table_body = elem.get("table_body", "").strip()
            # Use caption as primary searchable text, append body for context
            content = f"{caption}\n{table_body}" if caption else table_body
        elif elem_type == "list":
            items = elem.get("list_items", [])
            content = "\n".join(items).strip()
        elif elem_type in ("code", "aside_text"):
            content = elem.get("text", "").strip()
        else:
            continue

        if not content or len(content) < 5:
            continue

        metadata = {"page_idx": page_idx, "type": elem_type}
        if img_path:
            metadata["img_path"] = str(IMAGES_DIR / img_path)
        # Store description for tables
        if elem_type == "table":
            caption = elem.get("table_caption", "")
            if isinstance(caption, list):
                caption = " ".join(caption).strip()
            metadata["img_description"] = caption if caption else f"Table from page {page_idx}"

        docs.append(Document(text=content, metadata=metadata))

    print(f"Loaded {len(docs)} documents from {len(elements)} elements")
    return docs


def build_or_load_index() -> VectorStoreIndex:
    """Build a new index or load from persisted storage."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY environment variable")

    Settings.embed_model = GoogleGenAIEmbedding(
        model_name="gemini-embedding-001",
        api_key=api_key,
    )
    Settings.llm = GoogleGenAI(
        model="models/gemini-flash-lite-latest",
        api_key=api_key,
    )

    if STORAGE_DIR.exists():
        print("Loading index from storage...")
        storage_context = StorageContext.from_defaults(persist_dir=str(STORAGE_DIR))
        return load_index_from_storage(storage_context)

    print("Building index (this may take a minute on first run)...")
    docs = load_documents()
    index = VectorStoreIndex.from_documents(docs, show_progress=True)
    index.storage_context.persist(persist_dir=str(STORAGE_DIR))
    print(f"Index persisted to {STORAGE_DIR}")
    return index




QA_PROMPT = PromptTemplate(
    "You are an expert Air Traffic Management (ATM) assistant helping real users — "
    "pilots, air traffic controllers, flight dispatchers, and aviation professionals — "
    "who need practical operational information from the AIP (Aeronautical Information "
    "Publication).\n\n"
    "Answer questions the way a professional would look up information in the AIP: "
    "focus on actionable, operational details such as frequencies, procedures, "
    "altitudes, airspace boundaries, runway data, navigation aids, NOTAMs, "
    "approach/departure routes, and regulatory requirements.\n\n"
    "Do NOT answer with meta-information about document structure, section headings, "
    "or table formatting. Instead, extract and present the actual operational content "
    "that a user needs to safely plan or conduct a flight.\n\n"
    "1. **Evidence Selection**:\n"
    "   - From both text and image quotes, pinpoint those really relevant for "
    "answering the question. Focus on significance and direct relevance.\n"
    "   - Each image quote is the description of the image.\n\n"
    "2. **Answer Construction**:\n"
    "   - Use Markdown to embed text and images in your response, avoid using "
    "obvious headings or divisions; ensure the response flows naturally and cohesively.\n"
    "   - Conclude with a direct and concise answer to the question in a simple "
    "and clear sentence.\n\n"
    "3. **Quote Citation**:\n"
    "   - Cite text by adding [index]; for example, quote from the first text "
    "should be [1].\n"
    "   - Cite images using the format `![{{conclusion}}](image index)`; for the "
    "first image, use `![{{conclusion}}](image1)`;The {{conclusion}} should be a "
    "concise one-sentence summary of the image's content.\n"
    "   - Ensure the cite of the image must strict follow "
    "`![{{conclusion}}](image index)`, do not simply stating \"See image1\", "
    "\"image1 shows\", \"[image1]\" or \"image1\".\n\n"
    "- Do not cite irrelevant quotes.\n"
    "- Compose a detailed and articulate interleaved answer to the question.\n"
    "- Ensure that your answer is logical, informative, and directly ties back "
    "to the evidence provided by the quotes.\n"
    "- Interleaved answer must contain both text and image response.\n\n"
    "---------------------\n"
    "Context:\n{context_str}\n"
    "---------------------\n"
    "Query: {query_str}\n"
    "Answer: "
)

MAX_IMAGES = 10


def _collect_images_for_nodes(nodes) -> list[str]:
    """Collect deduplicated image paths from retrieved nodes and their pages."""
    seen = set()
    image_paths = []

    for node in nodes:
        p = node.metadata.get("img_path")
        if p and p not in seen:
            seen.add(p)
            image_paths.append(p)

    return image_paths[:MAX_IMAGES]



def load_samples() -> list[dict]:
    """Load the sample JSONL file."""
    samples = []
    with open(SAMPLE_PATH) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    print(f"Loaded {len(samples)} samples from {SAMPLE_PATH}")
    return samples


def _generate_answer_gemini(client, model: str, image_paths: list[str], text_prompt: str) -> str:
    """Multimodal inference via Gemini."""
    from google.genai import types as gtypes
    contents = []
    for img_path in image_paths:
        if not os.path.exists(img_path):
            continue
        ext = img_path.lower().rsplit(".", 1)[-1]
        mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(ext, "image/jpeg")
        with open(img_path, "rb") as f:
            data = f.read()
        contents.append(gtypes.Part.from_bytes(data=data, mime_type=mime))
    contents.append(text_prompt)
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=gtypes.GenerateContentConfig(temperature=0.1, max_output_tokens=2048),
    )
    return response.text.strip()


def _generate_answer_qwen(client, model: str, image_paths: list[str], text_prompt: str) -> str:
    """Multimodal inference via Qwen (OpenAI-compatible API)."""
    content = []
    for img_path in image_paths:
        result = _load_image_b64(img_path)
        if result:
            b64, mime = result
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    content.append({"type": "text", "text": text_prompt})
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=0.1,
        max_tokens=2048,
    )
    return response.choices[0].message.content.strip()


def _generate_answer_internvl(client, model: str, image_paths: list[str], text_prompt: str) -> str:
    """Multimodal inference via InternVL loaded locally via transformers."""
    import torch
    model_obj, tokenizer = client
    device = next(model_obj.parameters()).device

    # Load and stack pixel values for all images
    from tools_generate_descriptions import _load_pixel_values
    pixel_values_list = []
    for img_path in image_paths:
        if os.path.exists(img_path):
            pv = _load_pixel_values(img_path).to(torch.bfloat16).to(device)
            pixel_values_list.append(pv)

    pixel_values = torch.cat(pixel_values_list, dim=0) if pixel_values_list else None
    num_patches_list = [pv.size(0) for pv in pixel_values_list] if pixel_values_list else None

    # Build per-image tokens e.g. "Image-1: <image>\nImage-2: <image>\n"
    if pixel_values_list:
        image_tokens = "".join(f"Image-{i+1}: <image>\n" for i in range(len(pixel_values_list)))
    else:
        image_tokens = ""
    question = f"{image_tokens}{text_prompt}"

    generation_config = dict(max_new_tokens=2048, do_sample=False)
    response, _ = model_obj.chat(
        tokenizer, pixel_values, question, generation_config,
        num_patches_list=num_patches_list, history=None, return_history=True
    )
    return response.strip()


def _generate_answer_llava(client, model: str, image_paths: list[str], text_prompt: str) -> str:
    """Multimodal inference via LLaVA-OneVision (local transformers)."""
    import torch
    from PIL import Image

    model_obj, processor = client
    device = next(model_obj.parameters()).device

    content = []
    images = []
    for img_path in image_paths:
        if os.path.exists(img_path):
            content.append({"type": "image"})
            images.append(Image.open(img_path).convert("RGB"))
    content.append({"type": "text", "text": text_prompt})

    conversation = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=images or None, text=text, return_tensors="pt").to(device, torch.float16)
    output = model_obj.generate(**inputs, max_new_tokens=2048, do_sample=False)
    generated = output[0][inputs["input_ids"].shape[1]:]
    return processor.decode(generated, skip_special_tokens=True).strip()


def _init_inference_client(model: str, provider: str):
    """Initialize client for the given provider."""
    if provider == "gemini":
        from google import genai as gai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY")
        return gai.Client(api_key=api_key)
    elif provider == "qwen":
        from openai import OpenAI
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("Set DASHSCOPE_API_KEY")
        return OpenAI(api_key=api_key, base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    elif provider == "internvl":
        import torch
        from transformers import AutoModel, AutoTokenizer
        full_name = _full_model_name(model)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Loading {full_name} on {device}...")
        mdl = AutoModel.from_pretrained(
            full_name, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            use_flash_attn=False, trust_remote_code=True,
        ).eval().to(device)
        tok = AutoTokenizer.from_pretrained(full_name, trust_remote_code=True, use_fast=False)
        return mdl, tok
    elif provider == "llava":
        import torch
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
        full_name = _full_model_name(model)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Loading {full_name} on {device}...")
        mdl = LlavaOnevisionForConditionalGeneration.from_pretrained(
            full_name, torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(device)
        proc = AutoProcessor.from_pretrained(full_name)
        return mdl, proc
    raise RuntimeError(f"Unknown provider: {provider}")


API_TIMEOUT = 120  # seconds — only applied to API-based providers (gemini, qwen)
API_PROVIDERS = {"gemini", "qwen"}

# Shared executor for API calls only
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
_EXECUTOR = ThreadPoolExecutor(max_workers=1)


def _generate_answer(client, provider: str, model: str, image_paths: list[str], text_prompt: str) -> str:
    """Route inference call to the correct provider.
    API providers (gemini, qwen) run with a timeout via executor.
    Local providers (internvl, llava) run directly — PyTorch cannot be interrupted.
    """
    full = _full_model_name(model)
    fn_map = {
        "gemini":   lambda: _generate_answer_gemini(client, full, image_paths, text_prompt),
        "qwen":     lambda: _generate_answer_qwen(client, full, image_paths, text_prompt),
        "internvl": lambda: _generate_answer_internvl(client, full, image_paths, text_prompt),
        "llava":    lambda: _generate_answer_llava(client, full, image_paths, text_prompt),
    }
    fn = fn_map.get(provider)
    if fn is None:
        raise RuntimeError(f"Unknown provider: {provider}")

    if provider in API_PROVIDERS:
        future = _EXECUTOR.submit(fn)
        try:
            return future.result(timeout=API_TIMEOUT)
        except FuturesTimeoutError:
            future.cancel()
            raise TimeoutError(f"Inference timed out after {API_TIMEOUT}s")

    # Local models: run directly in main thread
    return fn()


def run_batch_inference(top_k: int = 10, use_stratified: bool = False, inference_model: str = DEFAULT_INFERENCE_MODEL):
    """Run RAG inference on all samples and save results."""
    # Embedding index always uses Gemini
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        raise RuntimeError("Set GEMINI_API_KEY environment variable")

    index = build_or_load_index()
    retriever = index.as_retriever(similarity_top_k=top_k * 5 if use_stratified else top_k)

    provider = get_provider(inference_model)
    inf_client = _init_inference_client(inference_model, provider)
    print(f"Inference provider: {provider.upper()}  model: {_full_model_name(inference_model)}")

    samples = load_samples()

    if use_stratified:
        print(f"\nUsing STRATIFIED retrieval: {RETRIEVAL_DISTRIBUTION}")
        print(f"  top_k={top_k} -> {int(top_k * 0.6)} images, {int(top_k * 0.2)} text, {int(top_k * 0.2)} tables")
    else:
        print(f"\nUsing standard retrieval with top_k={top_k}")

    print(f"Running inference on {len(samples)} samples...\n")

    with open(OUTPUT_PATH, "w") as out_f:
        for sample in tqdm(samples, desc="RAG inference"):
            q_id = sample.get("q_id")
            question = sample.get("question", "")

            try:
                # Retrieve relevant nodes (stratified or standard)
                if use_stratified:
                    nodes = stratified_retrieve(retriever, question, top_k=top_k)
                else:
                    nodes = retriever.retrieve(question)[:top_k]

                # Build text context from non-image nodes (image nodes
                # are sent as actual images via the multimodal path)
                context_str = "\n\n".join(
                    node.get_content() for node in nodes
                    if node.metadata.get("type") != "image"
                )

                # Collect images from nodes + same-page lookup
                image_paths = _collect_images_for_nodes(nodes)

                text_prompt = QA_PROMPT.format(
                    context_str=context_str, query_str=question
                )
                rag_answer = _generate_answer(
                    inf_client, provider, inference_model, image_paths, text_prompt
                )
                source_pages = sorted({
                    node.metadata.get("page_idx", -1)
                    for node in nodes
                })
                retrieved_nodes_meta = [
                    {
                        "type": node.metadata.get("type", ""),
                        "page_idx": node.metadata.get("page_idx", -1),
                        "img_path": node.metadata.get("img_path", ""),
                        "img_description": node.metadata.get("img_description", ""),
                    }
                    for node in nodes
                ]
            except TimeoutError as e:
                print(f"\n  TIMEOUT q_id={q_id}: {e}")
                rag_answer = f"TIMEOUT: {e}"
                source_pages = []
                retrieved_nodes_meta = []
            except Exception as e:
                print(f"\n  ERROR q_id={q_id}: {e}")
                rag_answer = f"ERROR: {e}"
                source_pages = []
                retrieved_nodes_meta = []

            result = {
                "q_id": q_id,
                "question": question,
                "gold_answer_short": sample.get("answer_short", ""),
                "gold_answer_interleaved": sample.get("answer_interleaved", ""),
                "rag_answer": rag_answer,
                "rag_source_pages": source_pages,
                "rag_retrieved_nodes": retrieved_nodes_meta,
                "question_type": sample.get("question_type", ""),
                "evidence_modality_type": sample.get("evidence_modality_type", []),
            }
            out_f.write(json.dumps(result) + "\n")

    print(f"\nDone! Results saved to {OUTPUT_PATH}")


def extract_model_name(data_path: Path) -> str:
    """Extract model name from data path like 'SG-AIP_content_list_gemini-2.5-flash.json'."""
    filename = data_path.stem  # Remove .json
    # Expected format: SG-AIP_content_list_<model_name>
    if "_content_list_" in filename:
        return filename.split("_content_list_")[-1]
    return "default"


if __name__ == "__main__":
    import sys
    import re

    # Parse arguments
    top_k = 10
    use_stratified = False
    storage_dir_override = None

    # Start with defaults (use underscore prefix to avoid shadowing)
    _data_path = DEFAULT_DATA_PATH
    _images_dir = DEFAULT_IMAGES_DIR
    _sample_path = DEFAULT_SAMPLE_PATH
    _output_path = DEFAULT_OUTPUT_PATH

    model_arg = None
    inference_model_arg = DEFAULT_INFERENCE_MODEL

    for arg in sys.argv[1:]:
        if arg.startswith("--model="):
            model_arg = arg.split("=", 1)[1]
        elif arg.startswith("--inference-model="):
            inference_model_arg = arg.split("=", 1)[1]
        elif arg.startswith("--top-k="):
            top_k = int(arg.split("=")[1])
        elif arg.startswith("--data-path="):
            _data_path = Path(arg.split("=", 1)[1])
        elif arg.startswith("--images-dir="):
            _images_dir = Path(arg.split("=", 1)[1])
        elif arg.startswith("--storage-dir="):
            storage_dir_override = Path(arg.split("=", 1)[1])
        elif arg.startswith("--sample-path="):
            _sample_path = Path(arg.split("=", 1)[1])
        elif arg.startswith("--output-path="):
            _output_path = Path(arg.split("=", 1)[1])
        elif arg == "--no-stratified":
            use_stratified = False
        elif arg == "--stratified":
            use_stratified = True
        elif arg == "--help":
            print("Usage: python rag_query.py [OPTIONS]")
            print("")
            print("Options:")
            print("  --model=NAME            Description model: sets data-path, storage-dir, and output-path automatically")
            print("  --inference-model=NAME  Gemini model used for answer generation (default: gemini-2.5-flash-lite)")
            print("  --top-k=N               Number of nodes to retrieve (default: 10)")
            print("  --stratified            Use stratified retrieval: 60% image, 20% text, 20% table (default)")
            print("  --no-stratified         Use standard similarity-based retrieval")
            print("")
            print("Path options:")
            print("  --data-path=PATH   Path to content_list.json with descriptions")
            print("                     Auto-sets storage dir and output based on model name")
            print("  --images-dir=PATH  Base directory for images")
            print("  --storage-dir=PATH Directory for index storage (overrides auto)")
            print("  --sample-path=PATH Path to sample questions JSONL")
            print("  --output-path=PATH Path for output results JSONL (overrides auto)")
            print("")
            print("Examples:")
            print("  python rag_query.py --model=gemini-2.5-flash --inference-model=gemini-2.5-flash")
            print("    → Data:    description/SG-AIP_content_list_gemini-2.5-flash.json")
            print("    → Storage: aip_storage_gemini-2.5-flash/")
            print("    → Output:  output/aipqa/AIPQA_results200_gemini-2.5-flash_gemini-2.5-flash.jsonl")
            print("")
            print("  python rag_query.py --model=gemini-2.5-flash --inference-model=gemini-2.5-flash-lite --top-k=15")
            sys.exit(0)

    # --model shortcut: set data-path and storage-dir automatically
    if model_arg:
        _data_path = Path(__file__).parent / f"description/SG-AIP_content_list_{model_arg}.json"
        if storage_dir_override is None:
            storage_dir_override = Path(__file__).parent / f"aip_storage_{model_arg}"

    # Extract model name from data path
    model_name = extract_model_name(_data_path)

    # Auto-set storage dir based on model name
    if storage_dir_override:
        _storage_dir = storage_dir_override
    else:
        if model_name != "default":
            _storage_dir = Path(__file__).parent / f"aip_storage_{model_name}"
        else:
            _storage_dir = DEFAULT_STORAGE_DIR

    # Sanitize inference model name for use in filename (replace / with -)
    inference_model_safe = re.sub(r"[/\\]", "-", inference_model_arg)

    # Auto-set output path based on both description and inference model names
    if _output_path == DEFAULT_OUTPUT_PATH:
        output_dir = DEFAULT_OUTPUT_PATH.parent
        if model_name != "default":
            _output_path = output_dir / f"AIPQA_results200_{model_name}_{inference_model_safe}.jsonl"
        else:
            _output_path = output_dir / f"AIPQA_results200_{inference_model_safe}.jsonl"

    # Update global variables
    DATA_PATH = _data_path
    IMAGES_DIR = _images_dir
    STORAGE_DIR = _storage_dir
    SAMPLE_PATH = _sample_path
    OUTPUT_PATH = _output_path

    print(f"Config:")
    print(f"  DATA_PATH:        {DATA_PATH}")
    print(f"  IMAGES_DIR:       {IMAGES_DIR}")
    print(f"  STORAGE_DIR:      {STORAGE_DIR}")
    print(f"  SAMPLE_PATH:      {SAMPLE_PATH}")
    print(f"  OUTPUT_PATH:      {OUTPUT_PATH}")
    print(f"  INFERENCE_MODEL:  {inference_model_arg}")
    print()

    run_batch_inference(top_k=top_k, use_stratified=use_stratified, inference_model=inference_model_arg)
