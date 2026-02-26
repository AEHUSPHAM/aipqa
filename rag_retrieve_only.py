#!/usr/bin/env python3
"""Retrieval-only RAG: fetch relevant nodes for each question, skip the LLM call.

Saves per-node metadata and text content so retrieval quality can be evaluated
with calculate_recall.py without spending LLM tokens.
"""

import json
import os
import re
from pathlib import Path

from tqdm import tqdm

from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage, Document
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI

DEFAULT_DATA_PATH = Path(__file__).parent / "test/SG-AIP/hybrid_auto/SG-AIP_content_list.json"
DEFAULT_IMAGES_DIR = Path(__file__).parent / "test/SG-AIP/hybrid_auto"
DEFAULT_STORAGE_DIR = Path(__file__).parent / "aip_storage"
DEFAULT_SAMPLE_PATH = Path(__file__).parent / "output/aipqa/SG-AIP_validated_sample200.jsonl"
DEFAULT_OUTPUT_PATH = Path(__file__).parent / "output/aipqa/retrieval_only.jsonl"

# Active paths (set by main or defaults)
DATA_PATH = DEFAULT_DATA_PATH
IMAGES_DIR = DEFAULT_IMAGES_DIR
STORAGE_DIR = DEFAULT_STORAGE_DIR
SAMPLE_PATH = DEFAULT_SAMPLE_PATH
OUTPUT_PATH = DEFAULT_OUTPUT_PATH

NOISE_TYPES = {"header", "footer", "page_number"}

# Stratified retrieval distribution (must sum to 1.0)
RETRIEVAL_DISTRIBUTION = {
    "image": 0.6,   # 60% images
    "text": 0.2,    # 20% text
    "table": 0.2,   # 20% tables
}


def build_or_load_index() -> VectorStoreIndex:
    """Load the persisted index (or build from scratch)."""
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


def load_documents() -> list[Document]:
    """Load and preprocess the content list JSON into LlamaIndex Documents."""
    with open(DATA_PATH) as f:
        elements = json.load(f)

    docs = []
    for elem in elements:
        elem_type = elem.get("type", "")
        if elem_type in NOISE_TYPES:
            continue
        if elem.get("skip_indexing"):
            continue

        page_idx = elem.get("page_idx", -1)
        img_path = elem.get("img_path", "")

        if elem_type == "image":
            caption_parts = elem.get("image_caption", [])
            content = " ".join(caption_parts).strip() or "[image]"
            metadata = {"page_idx": page_idx, "type": "image"}
            if img_path:
                metadata["img_path"] = str(IMAGES_DIR / img_path)
            docs.append(Document(text=content, metadata=metadata))
            continue

        if elem_type == "text":
            content = elem.get("text", "").strip()
        elif elem_type == "table":
            caption = elem.get("table_caption", "")
            if isinstance(caption, list):
                caption = " ".join(caption).strip()
            content = f"{caption}\n{elem.get('table_body', '').strip()}" if caption else elem.get("table_body", "").strip()
        elif elem_type == "list":
            content = "\n".join(elem.get("list_items", [])).strip()
        elif elem_type in ("code", "aside_text"):
            content = elem.get("text", "").strip()
        else:
            continue

        if not content or len(content) < 5:
            continue

        metadata = {"page_idx": page_idx, "type": elem_type}
        if img_path:
            metadata["img_path"] = str(IMAGES_DIR / img_path)

        docs.append(Document(text=content, metadata=metadata))

    print(f"Loaded {len(docs)} documents")
    return docs


def stratified_retrieve(retriever, question: str, top_k: int = 10) -> list:
    """Retrieve nodes with stratified sampling by content type."""
    targets = {}
    remaining = top_k
    for category, proportion in sorted(RETRIEVAL_DISTRIBUTION.items(), key=lambda x: x[1]):
        count = int(top_k * proportion)
        targets[category] = count
        remaining -= count
    if remaining > 0:
        largest_category = max(RETRIEVAL_DISTRIBUTION, key=RETRIEVAL_DISTRIBUTION.get)
        targets[largest_category] += remaining

    all_nodes = retriever.retrieve(question)

    grouped = {"image": [], "text": [], "table": []}
    for node in all_nodes:
        node_type = node.metadata.get("type", "text")
        if node_type == "image":
            grouped["image"].append(node)
        elif node_type == "table":
            grouped["table"].append(node)
        else:
            grouped["text"].append(node)

    result = []
    for category, target_count in targets.items():
        result.extend(grouped.get(category, [])[:target_count])

    if len(result) < top_k:
        selected_set = set(id(n) for n in result)
        result.extend(n for n in all_nodes if id(n) not in selected_set)

    result.sort(key=lambda n: n.score if hasattr(n, "score") and n.score else 0, reverse=True)
    return result[:top_k]


def collect_images_for_nodes(nodes) -> list[str]:
    """Collect deduplicated image paths from retrieved image nodes."""
    seen = set()
    image_paths = []
    for node in nodes:
        p = node.metadata.get("img_path")
        if p and p not in seen:
            seen.add(p)
            image_paths.append(p)
    return image_paths


def load_samples() -> list[dict]:
    samples = []
    with open(SAMPLE_PATH) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    print(f"Loaded {len(samples)} samples from {SAMPLE_PATH}")
    return samples


def run_retrieval(top_k: int = 10, use_stratified: bool = False):
    """Retrieve nodes for every sample question — no LLM call."""
    index = build_or_load_index()
    retriever = index.as_retriever(similarity_top_k=top_k * 5 if use_stratified else top_k)
    samples = load_samples()

    if use_stratified:
        print(f"\nUsing STRATIFIED retrieval: {RETRIEVAL_DISTRIBUTION}")
        print(f"  top_k={top_k} -> {int(top_k * 0.6)} images, {int(top_k * 0.2)} text, {int(top_k * 0.2)} tables")
    else:
        print(f"\nUsing standard retrieval with top_k={top_k}")

    print(f"Retrieving for {len(samples)} questions...\n")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as out_f:
        for sample in tqdm(samples, desc="Retrieval"):
            q_id = sample.get("q_id")
            question = sample.get("question", "")

            try:
                if use_stratified:
                    nodes = stratified_retrieve(retriever, question, top_k=top_k)
                else:
                    nodes = retriever.retrieve(question)[:top_k]

                source_pages = sorted({node.metadata.get("page_idx", -1) for node in nodes})
                retrieved_nodes_meta = [
                    {
                        "type": node.metadata.get("type", ""),
                        "page_idx": node.metadata.get("page_idx", -1),
                        "img_path": node.metadata.get("img_path", ""),
                        "img_description": node.metadata.get("img_description", ""),
                        "score": node.score,
                        "text": node.get_content()[:500],
                    }
                    for node in nodes
                ]
                image_paths = collect_images_for_nodes(nodes)

            except Exception as e:
                print(f"\n  ERROR q_id={q_id}: {e}")
                source_pages = []
                retrieved_nodes_meta = []
                image_paths = []

            out_f.write(json.dumps({
                "q_id": q_id,
                "question": question,
                "rag_source_pages": source_pages,
                "rag_retrieved_nodes": retrieved_nodes_meta,
                "rag_image_paths": image_paths,
                "question_type": sample.get("question_type", ""),
                "evidence_modality_type": sample.get("evidence_modality_type", []),
            }) + "\n")

    print(f"\nDone! Retrieval results saved to {OUTPUT_PATH}")


def extract_model_name(data_path: Path) -> str:
    filename = data_path.stem
    if "_content_list_" in filename:
        return filename.split("_content_list_")[-1]
    return "default"


if __name__ == "__main__":
    import sys

    top_k = 10
    use_stratified = False
    storage_dir_override = None
    model_arg = None

    _data_path = DEFAULT_DATA_PATH
    _images_dir = DEFAULT_IMAGES_DIR
    _sample_path = DEFAULT_SAMPLE_PATH
    _output_path = DEFAULT_OUTPUT_PATH

    for arg in sys.argv[1:]:
        if arg.startswith("--model="):
            model_arg = arg.split("=", 1)[1]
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
        elif arg == "--stratified":
            use_stratified = True
        elif arg == "--no-stratified":
            use_stratified = False
        elif arg == "--help":
            print("Usage: python rag_retrieve_only.py [OPTIONS]")
            print("")
            print("Options:")
            print("  --model=NAME        Description model: auto-sets data-path and storage-dir")
            print("  --top-k=N           Number of nodes to retrieve (default: 10)")
            print("  --stratified        Use stratified retrieval: 60% image, 20% text, 20% table")
            print("  --no-stratified     Use standard similarity-based retrieval (default)")
            print("")
            print("Path options:")
            print("  --data-path=PATH    Path to content_list.json with descriptions")
            print("  --images-dir=PATH   Base directory for images")
            print("  --storage-dir=PATH  Directory for index storage (overrides auto)")
            print("  --sample-path=PATH  Path to sample questions JSONL")
            print("  --output-path=PATH  Path for output results JSONL")
            sys.exit(0)

    if model_arg:
        _data_path = Path(__file__).parent / f"description/SG-AIP_content_list_{model_arg}.json"
        if storage_dir_override is None:
            storage_dir_override = Path(__file__).parent / f"aip_storage_{model_arg}"

    model_name = extract_model_name(_data_path)

    if storage_dir_override:
        _storage_dir = storage_dir_override
    else:
        _storage_dir = Path(__file__).parent / f"aip_storage_{model_name}" if model_name != "default" else DEFAULT_STORAGE_DIR

    if _output_path == DEFAULT_OUTPUT_PATH and model_name != "default":
        _output_path = DEFAULT_OUTPUT_PATH.parent / f"retrieval_only_{model_name}_top{top_k}.jsonl"

    DATA_PATH = _data_path
    IMAGES_DIR = _images_dir
    STORAGE_DIR = _storage_dir
    SAMPLE_PATH = _sample_path
    OUTPUT_PATH = _output_path

    print(f"Config:")
    print(f"  DATA_PATH:   {DATA_PATH}")
    print(f"  IMAGES_DIR:  {IMAGES_DIR}")
    print(f"  STORAGE_DIR: {STORAGE_DIR}")
    print(f"  SAMPLE_PATH: {SAMPLE_PATH}")
    print(f"  OUTPUT_PATH: {OUTPUT_PATH}")
    print()

    run_retrieval(top_k=top_k, use_stratified=use_stratified)