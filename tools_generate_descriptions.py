#!/usr/bin/env python3
"""
Generate descriptions for images and tables using vision LLMs.

Supported providers:
- Gemini (Google): models starting with 'gemini-'
- Qwen-VL (Alibaba): models starting with 'qwen'
- InternVL (Hugging Face): models starting with 'internvl' or 'OpenGVLab'
- LLaVA-OneVision (Hugging Face): models starting with 'llava-hf/' (loaded locally)

This script:
1. Loads content_list.json
2. For each image/table with img_path, sends the image to vision LLM
3. Generates a semantic description
4. Updates the content_list with descriptions
5. Saves the updated content_list

Usage:
    python tools_generate_descriptions.py <content_list_path> [--output <output_path>] [--model <model>]

Examples:
    python tools_generate_descriptions.py content_list.json --model gemini-2.0-flash-lite
    python tools_generate_descriptions.py content_list.json --model qwen3-vl-plus
    python tools_generate_descriptions.py content_list.json --model OpenGVLab/InternVL3-5-8B
    python tools_generate_descriptions.py content_list.json --model llava-hf/llava-onevision-qwen2-0.5b-ov-hf --load-model
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm


# Provider detection
def get_provider(model: str) -> str:
    """Detect provider based on model name."""
    if model.startswith("qwen"):
        return "qwen"
    elif model.startswith("internvl") or model.startswith("OpenGVLab"):
        return "internvl"
    elif model.startswith("llava-hf/") or model.lower().startswith("llava"):
        return "llava"
    return "gemini"


def get_image_dimensions(data: bytes) -> tuple[int, int]:
    """Extract image dimensions from binary data."""
    width, height = 0, 0

    # Try PIL first
    try:
        from PIL import Image
        import io
        img = Image.open(io.BytesIO(data))
        return img.size
    except ImportError:
        pass
    except Exception:
        pass

    # Fallback: parse common image headers
    try:
        # PNG
        if data[:8] == b'\x89PNG\r\n\x1a\n':
            width = int.from_bytes(data[16:20], 'big')
            height = int.from_bytes(data[20:24], 'big')
        # JPEG
        elif data[:2] == b'\xff\xd8':
            i = 2
            while i < len(data) - 8:
                if data[i] != 0xff:
                    break
                marker = data[i + 1]
                if marker in (0xc0, 0xc1, 0xc2):  # SOF markers
                    height = int.from_bytes(data[i + 5:i + 7], 'big')
                    width = int.from_bytes(data[i + 7:i + 9], 'big')
                    break
                length = int.from_bytes(data[i + 2:i + 4], 'big')
                i += 2 + length
        # GIF
        elif data[:6] in (b'GIF87a', b'GIF89a'):
            width = int.from_bytes(data[6:8], 'little')
            height = int.from_bytes(data[8:10], 'little')
    except Exception:
        pass

    return width, height


def load_image(img_path: str, min_size: int = 0) -> tuple[bytes, str, tuple[int, int]] | None:
    """Load image as bytes with mime type and dimensions.

    Args:
        img_path: Path to image file
        min_size: Minimum width and height required (0 = no limit)

    Returns:
        Tuple of (image_bytes, mime_type, (width, height)) or None if invalid
    """
    if not os.path.exists(img_path):
        return None

    with open(img_path, "rb") as f:
        data = f.read()

    ext = img_path.lower().split(".")[-1]
    mime_type = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "webp": "image/webp",
    }.get(ext, "image/jpeg")

    # Get image dimensions
    width, height = get_image_dimensions(data)

    # Check minimum size requirement
    if min_size > 0 and (width < min_size or height < min_size):
        return None

    return data, mime_type, (width, height)


IMAGE_PROMPT = """Describe this image in 1-2 sentences. Focus on:
- What type of content it shows (diagram, chart, map, photo, etc.)
- The main subject or topic
- Key information visible

Be specific and factual. This description will be used for search indexing.

Example good descriptions:
- "MSA chart showing minimum safe altitudes within 25NM of TEKONG DVOR, with sectors at 1700ft, 2000ft, and 3100ft"
- "Passenger flow diagram for Singapore Changi Airport showing arrival process from aircraft to ground transport"
- "Table listing AIP amendment dates from 2024-2026 with publication and effective dates"
"""

TABLE_PROMPT = """Describe this table in 1-2 sentences. Focus on:
- What data the table contains
- The column headers or structure
- The topic or purpose of the table

Be specific and factual. This description will be used for search indexing.

Example good descriptions:
- "Table showing duty-free liquor allowances for Options A through E, with columns for Spirits, Wine, and Beer quantities"
- "Frequency assignment table for Singapore ATC services including Approach, Tower, and Ground frequencies"
- "Runway characteristics table showing dimensions, surface type, and lighting for RWY 02L/20R"
"""

TABLE_TEXT_PROMPT = """Based on this HTML table content, write a 1-2 sentence description of what the table contains.
Focus on the topic, column headers, and type of data shown.

Table HTML:
{table_body}

Description:"""


# =============================================================================
# Gemini Provider
# =============================================================================

def initialize_gemini_client():
    """Initialize Gemini client."""
    from google import genai
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY environment variable")
    return genai.Client(api_key=api_key)


def generate_description_gemini(
    client,
    img_path: str,
    element_type: str,
    model: str = "gemini-2.0-flash-lite",
    max_retries: int = 3,
) -> str | None:
    """Generate description for an image or table using Gemini vision."""
    from google.genai import types

    img_data = load_image(img_path)
    if img_data is None:
        return None

    image_bytes, mime_type, (width, height) = img_data
    prompt = TABLE_PROMPT if element_type == "table" else IMAGE_PROMPT

    contents = [
        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        prompt,
    ]

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=256,
                ),
            )
            return response.text.strip()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            else:
                print(f"  Error generating description: {e}")
                return None


def generate_description_from_text_gemini(
    client,
    table_body: str,
    model: str = "gemini-2.0-flash-lite",
    max_retries: int = 3,
) -> str | None:
    """Generate description for a table using its HTML body text (Gemini)."""
    from google.genai import types

    if not table_body or len(table_body.strip()) < 10:
        return None

    prompt = TABLE_TEXT_PROMPT.format(table_body=table_body[:2000])  # Truncate long tables

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=256,
                ),
            )
            return response.text.strip()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            else:
                print(f"  Error generating text description: {e}")
                return None


# =============================================================================
# Qwen-VL Provider
# =============================================================================

def initialize_qwen_client():
    """Initialize Qwen client using OpenAI SDK."""
    from openai import OpenAI
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY environment variable")
    return OpenAI(
        api_key=api_key,
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )


def generate_description_qwen(
    client,
    img_path: str,
    element_type: str,
    model: str = "qwen3-vl-plus",
    max_retries: int = 3,
) -> str | None:
    """Generate description for an image or table using Qwen-VL vision."""

    # Qwen-VL requires minimum 10x10 pixel images
    img_data = load_image(img_path, min_size=10)
    if img_data is None:
        print(f"  Skipping small/invalid image: {img_path}")
        return None

    image_bytes, mime_type, (width, height) = img_data
    prompt = TABLE_PROMPT if element_type == "table" else IMAGE_PROMPT

    # Encode image as base64 data URL
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    image_url = f"data:{mime_type};base64,{base64_image}"

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                temperature=0.3,
                max_tokens=256,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            else:
                print(f"  Error generating description: {e}")
                return None


def generate_description_from_text_qwen(
    client,
    table_body: str,
    model: str = "qwen3-vl-plus",
    max_retries: int = 3,
) -> str | None:
    """Generate description for a table using its HTML body text (Qwen)."""

    if not table_body or len(table_body.strip()) < 10:
        return None

    prompt = TABLE_TEXT_PROMPT.format(table_body=table_body[:2000])  # Truncate long tables

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=256,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            else:
                print(f"  Error generating text description: {e}")
                return None


# =============================================================================
# InternVL Provider (Hugging Face)
# =============================================================================

def initialize_internvl_client():
    """Initialize InternVL client using Hugging Face InferenceClient."""
    from huggingface_hub import InferenceClient
    api_key = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not api_key:
        raise RuntimeError("Set HF_TOKEN or HUGGINGFACE_TOKEN environment variable")
    return InferenceClient(token=api_key)


def generate_description_internvl(
    client,
    img_path: str,
    element_type: str,
    model: str = "OpenGVLab/InternVL3-5-8B",
    max_retries: int = 3,
) -> str | None:
    """Generate description for an image or table using InternVL via Hugging Face."""

    # InternVL also has minimum size requirements
    img_data = load_image(img_path, min_size=10)
    if img_data is None:
        print(f"  Skipping small/invalid image: {img_path}")
        return None

    image_bytes, mime_type, (width, height) = img_data
    prompt = TABLE_PROMPT if element_type == "table" else IMAGE_PROMPT

    # Encode image as base64
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    image_url = f"data:{mime_type};base64,{base64_image}"

    for attempt in range(max_retries):
        try:
            response = client.chat_completion(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                max_tokens=256,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            else:
                print(f"  Error generating description: {e}")
                return None


def generate_description_from_text_internvl(
    client,
    table_body: str,
    model: str = "OpenGVLab/InternVL3-5-8B",
    max_retries: int = 3,
) -> str | None:
    """Generate description for a table using its HTML body text (InternVL)."""

    if not table_body or len(table_body.strip()) < 10:
        return None

    prompt = TABLE_TEXT_PROMPT.format(table_body=table_body[:2000])  # Truncate long tables

    for attempt in range(max_retries):
        try:
            response = client.chat_completion(
                model=model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=256,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            else:
                print(f"  Error generating text description: {e}")
                return None


# =============================================================================
# InternVL Local (transformers, no server/token needed)
# =============================================================================

def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1) for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def _load_pixel_values(image_file, input_size=448, max_num=12):
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from torchvision.transforms.functional import InterpolationMode

    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    transform = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD),
    ])
    image = Image.open(image_file).convert("RGB")
    tiles = _dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = torch.stack([transform(t) for t in tiles])
    return pixel_values


def _get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def initialize_internvl_local(model_name: str):
    """Load InternVL model + tokenizer locally via transformers (no token needed for public models)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = _get_device()
    print(f"Loading {model_name} on {device} ...")
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
        trust_remote_code=True,
    ).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
    print("Model loaded.")
    return model, tokenizer


def generate_description_internvl_local(
    client,
    img_path: str,
    element_type: str,
    model: str,
    max_retries: int = 3,
) -> str | None:
    import torch
    model_obj, tokenizer = client

    if not os.path.exists(img_path):
        return None

    device = next(model_obj.parameters()).device
    prompt = TABLE_PROMPT if element_type == "table" else IMAGE_PROMPT
    question = f"<image>\n{prompt}"
    generation_config = dict(max_new_tokens=256, do_sample=False)

    for attempt in range(max_retries):
        try:
            pixel_values = _load_pixel_values(img_path).to(torch.bfloat16).to(device)
            response, _ = model_obj.chat(tokenizer, pixel_values, question, generation_config, return_history=True)
            return response.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            print(f"  Error generating description: {e}")
            return None


def generate_description_from_text_internvl_local(
    client,
    table_body: str,
    model: str,
    max_retries: int = 3,
) -> str | None:
    model_obj, tokenizer = client

    if not table_body or len(table_body.strip()) < 10:
        return None

    prompt = TABLE_TEXT_PROMPT.format(table_body=table_body[:2000])
    generation_config = dict(max_new_tokens=256, do_sample=False)

    for attempt in range(max_retries):
        try:
            response, _ = model_obj.chat(tokenizer, None, prompt, generation_config, return_history=True)
            return response.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            print(f"  Error generating text description: {e}")
            return None


# =============================================================================
# LLaVA-OneVision Local (transformers, loaded locally)
# =============================================================================

def initialize_llava_local(model_name: str):
    """Load LLaVA-OneVision model + processor locally via transformers."""
    import torch
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    device = _get_device()
    print(f"Loading {model_name} on {device} ...")
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(device)
    processor = AutoProcessor.from_pretrained(model_name)
    print("Model loaded.")
    return model, processor


def generate_description_llava_local(
    client,
    img_path: str,
    element_type: str,
    model: str,
    max_retries: int = 3,
) -> str | None:
    """Generate description for an image or table using LLaVA-OneVision locally."""
    import torch
    from PIL import Image

    model_obj, processor = client

    if not os.path.exists(img_path):
        return None

    device = next(model_obj.parameters()).device
    prompt = TABLE_PROMPT if element_type == "table" else IMAGE_PROMPT

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

    for attempt in range(max_retries):
        try:
            raw_image = Image.open(img_path).convert("RGB")
            inputs = processor(
                images=raw_image,
                text=text_prompt,
                return_tensors="pt",
            ).to(device, torch.float16)

            output = model_obj.generate(**inputs, max_new_tokens=256, do_sample=False)
            # Decode only the newly generated tokens
            generated = output[0][inputs["input_ids"].shape[1]:]
            return processor.decode(generated, skip_special_tokens=True).strip()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            print(f"  Error generating description: {e}")
            return None


def generate_description_from_text_llava_local(
    client,
    table_body: str,
    model: str,
    max_retries: int = 3,
) -> str | None:
    """Generate description for a table using its HTML body text (LLaVA-OneVision)."""
    import torch

    model_obj, processor = client

    if not table_body or len(table_body.strip()) < 10:
        return None

    device = next(model_obj.parameters()).device
    prompt = TABLE_TEXT_PROMPT.format(table_body=table_body[:2000])

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

    for attempt in range(max_retries):
        try:
            inputs = processor(
                text=text_prompt,
                return_tensors="pt",
            ).to(device)

            output = model_obj.generate(**inputs, max_new_tokens=256, do_sample=False)
            generated = output[0][inputs["input_ids"].shape[1]:]
            return processor.decode(generated, skip_special_tokens=True).strip()

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            print(f"  Error generating text description: {e}")
            return None


# =============================================================================
# Unified Interface
# =============================================================================

def initialize_client(model: str, load_model: bool = False):
    """Initialize client based on model provider."""
    provider = get_provider(model)
    if provider == "qwen":
        return initialize_qwen_client(), "qwen"
    elif provider == "internvl":
        if load_model:
            return initialize_internvl_local(model), "internvl_local"
        return initialize_internvl_client(), "internvl"
    elif provider == "llava":
        return initialize_llava_local(model), "llava_local"
    else:
        return initialize_gemini_client(), "gemini"


def generate_description(
    client,
    provider: str,
    img_path: str,
    element_type: str,
    model: str,
    max_retries: int = 3,
) -> str | None:
    """Generate description using appropriate provider."""
    if provider == "qwen":
        return generate_description_qwen(client, img_path, element_type, model, max_retries)
    elif provider == "internvl_local":
        return generate_description_internvl_local(client, img_path, element_type, model, max_retries)
    elif provider == "internvl":
        return generate_description_internvl(client, img_path, element_type, model, max_retries)
    elif provider == "llava_local":
        return generate_description_llava_local(client, img_path, element_type, model, max_retries)
    else:
        return generate_description_gemini(client, img_path, element_type, model, max_retries)


def generate_description_from_text(
    client,
    provider: str,
    table_body: str,
    model: str,
    max_retries: int = 3,
) -> str | None:
    """Generate description from text using appropriate provider."""
    if provider == "qwen":
        return generate_description_from_text_qwen(client, table_body, model, max_retries)
    elif provider == "internvl_local":
        return generate_description_from_text_internvl_local(client, table_body, model, max_retries)
    elif provider == "internvl":
        return generate_description_from_text_internvl(client, table_body, model, max_retries)
    elif provider == "llava_local":
        return generate_description_from_text_llava_local(client, table_body, model, max_retries)
    else:
        return generate_description_from_text_gemini(client, table_body, model, max_retries)


# =============================================================================
# Main Processing
# =============================================================================

def process_content_list(
    input_path: str,
    output_path: str,
    images_dir: str,
    model: str = "gemini-2.0-flash-lite",
    batch_delay: float = 0.3,
    force_regenerate: bool = False,
    load_model: bool = False,
):
    """Process content_list and generate descriptions."""

    # Load content list
    with open(input_path) as f:
        data = json.load(f)

    print(f"Loaded {len(data)} elements from {input_path}")

    # Count items needing descriptions
    images_need_desc = []
    tables_with_img = []
    tables_text_only = []

    for i, elem in enumerate(data):
        elem_type = elem.get("type", "")
        img_path = elem.get("img_path", "")

        if elem_type == "image":
            if img_path:
                caption = elem.get("image_caption", [])
                caption_text = " ".join(caption).strip() if caption else ""
                if force_regenerate or not caption_text or caption_text == "[image]":
                    images_need_desc.append(i)

        elif elem_type == "table":
            caption = elem.get("table_caption", [])
            caption_text = " ".join(caption).strip() if isinstance(caption, list) else str(caption).strip()

            if force_regenerate or not caption_text or caption_text == "[empty table placeholder]":
                if img_path:
                    # Has image - use vision
                    tables_with_img.append(i)
                else:
                    # No image - use table_body text
                    table_body = elem.get("table_body", "").strip()
                    if table_body:
                        tables_text_only.append(i)
                    else:
                        # Mark as empty/skip
                        elem["table_caption"] = ["[empty table placeholder]"]
                        elem["skip_indexing"] = True

    total_to_process = len(images_need_desc) + len(tables_with_img) + len(tables_text_only)
    provider = get_provider(model)

    print(f"\nProvider: {provider.upper()}")
    print(f"Model: {model}")
    print(f"\nItems to process:")
    print(f"  Images (vision):           {len(images_need_desc)}")
    print(f"  Tables with image (vision): {len(tables_with_img)}")
    print(f"  Tables text-only:          {len(tables_text_only)}")
    print(f"  Total: {total_to_process}")

    if total_to_process == 0:
        print("\nNo items need descriptions. Use --force to regenerate all.")
        # Still save to apply skip_indexing flags
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return

    # Initialize client
    client, provider = initialize_client(model, load_model=load_model)

    # Track statistics
    skipped_small_images = 0
    fallback_to_text = 0

    # Process images
    if images_need_desc:
        print(f"\nGenerating descriptions for {len(images_need_desc)} images...")
        for idx in tqdm(images_need_desc, desc="Images"):
            elem = data[idx]
            img_path = os.path.join(images_dir, elem["img_path"])

            description = generate_description(client, provider, img_path, "image", model)
            if description:
                elem["image_caption"] = [description]
                elem["image_caption_generated"] = True
            else:
                skipped_small_images += 1
                elem["image_caption"] = ["[small image - skipped]"]
                elem["skip_indexing"] = True

            time.sleep(batch_delay)

    # Process tables with images
    if tables_with_img:
        print(f"\nGenerating descriptions for {len(tables_with_img)} tables (vision)...")
        for idx in tqdm(tables_with_img, desc="Tables (vision)"):
            elem = data[idx]
            img_path = os.path.join(images_dir, elem["img_path"])

            description = generate_description(client, provider, img_path, "table", model)
            if description:
                elem["table_caption"] = [description]
                elem["table_caption_generated"] = True
            else:
                # Vision failed (small image), try text fallback
                table_body = elem.get("table_body", "").strip()
                if table_body:
                    description = generate_description_from_text(client, provider, table_body, model)
                    if description:
                        elem["table_caption"] = [description]
                        elem["table_caption_generated"] = True
                        fallback_to_text += 1
                    else:
                        elem["table_caption"] = ["[small image, no text - skipped]"]
                        elem["skip_indexing"] = True
                        skipped_small_images += 1
                else:
                    elem["table_caption"] = ["[small image, no text - skipped]"]
                    elem["skip_indexing"] = True
                    skipped_small_images += 1

            time.sleep(batch_delay)

    # Process tables without images (text-only)
    if tables_text_only:
        print(f"\nGenerating descriptions for {len(tables_text_only)} tables (from text)...")
        for idx in tqdm(tables_text_only, desc="Tables (text)"):
            elem = data[idx]
            table_body = elem.get("table_body", "")

            description = generate_description_from_text(client, provider, table_body, model)
            if description:
                elem["table_caption"] = [description]
                elem["table_caption_generated"] = True
                # Remove skip_indexing if it was set
                if "skip_indexing" in elem:
                    del elem["skip_indexing"]
            else:
                # Mark as empty/skip if we couldn't generate
                elem["table_caption"] = ["[empty table placeholder]"]
                elem["skip_indexing"] = True

            time.sleep(batch_delay)

    # Save updated content list
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\nSaved updated content list to {output_path}")

    # Summary
    generated_images = sum(1 for i in images_need_desc if data[i].get("image_caption_generated"))
    generated_tables_img = sum(1 for i in tables_with_img if data[i].get("table_caption_generated"))
    generated_tables_txt = sum(1 for i in tables_text_only if data[i].get("table_caption_generated"))
    skipped = sum(1 for elem in data if elem.get("skip_indexing"))

    print(f"\nSummary:")
    print(f"  Images with descriptions:         {generated_images}/{len(images_need_desc)}")
    print(f"  Tables (vision) with descriptions: {generated_tables_img}/{len(tables_with_img)}")
    print(f"  Tables (text) with descriptions:   {generated_tables_txt}/{len(tables_text_only)}")
    if fallback_to_text > 0:
        print(f"  Tables fallback to text:           {fallback_to_text}")
    if skipped_small_images > 0:
        print(f"  Skipped (small images):            {skipped_small_images}")
    print(f"  Total skipped (for indexing):      {skipped}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate descriptions for images and tables using vision LLMs (Gemini or Qwen-VL)"
    )
    parser.add_argument(
        "content_list",
        type=str,
        help="Path to content_list.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (default: overwrite input)",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Base directory for images (default: parent of content_list)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.0-flash-lite",
        help="Model to use. Gemini: gemini-2.0-flash-lite, Qwen: qwen3-vl-plus, InternVL: OpenGVLab/InternVL3-5-8B, LLaVA: llava-hf/llava-onevision-qwen2-0.5b-ov-hf (default: gemini-2.0-flash-lite)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.3,
        help="Delay between API calls in seconds (default: 0.3)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regenerate all descriptions",
    )
    parser.add_argument(
        "--load-model",
        action="store_true",
        help="Load InternVL or LLaVA model locally via transformers (no token needed, no server needed). Required for LLaVA models.",
    )

    args = parser.parse_args()

    input_path = Path(args.content_list)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        sys.exit(1)

    output_path = args.output or str(input_path)
    images_dir = args.images_dir or str(input_path.parent)

    process_content_list(
        input_path=str(input_path),
        output_path=output_path,
        images_dir=images_dir,
        model=args.model,
        batch_delay=args.delay,
        force_regenerate=args.force,
        load_model=args.load_model,
    )


if __name__ == "__main__":
    main()
