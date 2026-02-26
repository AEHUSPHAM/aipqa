#!/usr/bin/env python3
"""
Process SG-AIP images using Gemini Vision to generate descriptions and extract entities.

This script:
1. Loads images from the SG-AIP chunked JSON
2. Uses Gemini vision model to describe each image
3. Extracts aviation-specific entities (waypoints, frequencies, coordinates, etc.)
4. Saves results to a JSON file for later integration with HyperGraphRAG indexing

Usage:
    python process_sg_aip_images.py [OPTIONS]

Options:
    -n, --num-images N    Process only first N images (default: all)
    --start N             Start from image index N (default: 0)
    --model MODEL         Gemini model to use (default: gemini-2.5-flash-lite)
    --concurrent N        Max concurrent API calls (default: 5)
    --no-caption-only     Only process images without captions
    --resume              Resume from existing output file
"""

import argparse
import asyncio
import base64
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

from tqdm import tqdm

# Suppress warnings from Gemini thinking models
warnings.filterwarnings("ignore", message=".*non-text parts.*")


# Vision prompt for aviation image analysis
AVIATION_IMAGE_PROMPT = """Analyze this aviation/aeronautical image.

Provide a brief summary and extract the MAIN entities only (not every detail).

Respond in JSON format:
{
  "description": "Brief 1-2 sentence description of what this chart/diagram shows and its purpose",
  "chart_type": "SID|STAR|Approach|Aerodrome|Enroute|Area|Airspace|Obstacle|Other",
  "entities": ["WAYPOINT_NAME", "NAVAID_NAME", "AIRPORT_CODE", "RUNWAY_ID", "AIRSPACE_NAME"],
  "key_info": ["Important frequencies", "Key altitudes", "Critical notes"]
}

Focus on:
- Main waypoints and navigation aids (names only)
- Airport/runway identifiers
- The PURPOSE of the chart
- Any critical operational information

Do NOT list every coordinate, heading, or minor detail.
"""


async def describe_image_with_gemini(
    image_path: str,
    caption: str = "",
    model: str = "gemini-2.5-flash-lite",
    api_key: str = None,
) -> dict:
    """
    Use Gemini vision to describe an image and extract entities.

    Args:
        image_path: Path to the image file
        caption: Optional caption from the source document
        model: Gemini model to use (must support vision)
        api_key: Google API key (or set GEMINI_API_KEY env var)

    Returns:
        Dictionary with description, entities, and metadata
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise ImportError("Please install google-genai: pip install google-genai")

    # Get API key from parameter or environment
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return {"error": "No API key found", "success": False}

    client = genai.Client(api_key=api_key)

    # Read the image
    if not os.path.exists(image_path):
        return {"error": f"Image not found: {image_path}", "success": False}

    with open(image_path, "rb") as f:
        image_data = f.read()

    # Determine mime type
    if image_path.lower().endswith(".png"):
        mime_type = "image/png"
    elif image_path.lower().endswith((".jpg", ".jpeg")):
        mime_type = "image/jpeg"
    else:
        mime_type = "image/jpeg"  # Default

    # Build the prompt
    prompt = AVIATION_IMAGE_PROMPT
    if caption:
        prompt = f"Image caption from document: {caption}\n\n{prompt}"

    # Create image part
    image_part = types.Part.from_bytes(data=image_data, mime_type=mime_type)

    try:
        # Simple contents format per latest docs
        response = client.models.generate_content(
            model=model,
            contents=[image_part, prompt],
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=1024,
            ),
        )

        # Extract text from response
        response_text = ""
        try:
            response_text = response.text.strip()
        except Exception:
            # Fallback: extract text parts manually
            if response.candidates and response.candidates[0].content.parts:
                for part in response.candidates[0].content.parts:
                    if hasattr(part, 'text') and part.text:
                        response_text = part.text.strip()
                        break

        if not response_text:
            return {
                "success": False,
                "error": "Empty response from model",
                "description": "",
                "chart_type": "unknown",
                "entities": [],
                "key_info": []
            }

        # Handle markdown code blocks
        if response_text.startswith("```"):
            lines = response_text.split("\n")
            # Remove first and last lines (```json and ```)
            if lines[-1].strip() == "```":
                response_text = "\n".join(lines[1:-1])
            else:
                response_text = "\n".join(lines[1:])

        try:
            result = json.loads(response_text)
            result["success"] = True
            return result
        except json.JSONDecodeError:
            # Return raw text if JSON parsing fails
            return {
                "success": True,
                "description": response_text,
                "chart_type": "unknown",
                "entities": [],
                "key_info": [],
                "parse_error": "Response was not valid JSON"
            }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "description": "",
            "chart_type": "unknown",
            "entities": [],
            "key_info": []
        }


def find_all_images(data: dict) -> list[dict]:
    """
    Recursively find all image items in the SG-AIP JSON structure.

    Returns list of dicts with image info and section context.
    """
    images = []

    def traverse(obj, section_path=""):
        if isinstance(obj, dict):
            # Check if this is a section node
            current_path = section_path
            if "title" in obj and "content" in obj:
                # This is a section node
                pass

            # Check content array for images
            if "content" in obj and isinstance(obj["content"], list):
                for item in obj["content"]:
                    if isinstance(item, dict) and item.get("type") == "image":
                        images.append({
                            "img_path": item.get("img_path", ""),
                            "caption": " ".join(item.get("image_caption", [])).strip(),
                            "footnote": " ".join(item.get("image_footnote", [])).strip(),
                            "page_idx": item.get("page_idx"),
                            "bbox": item.get("bbox"),
                            "section_path": section_path,
                        })

            # Recurse into subsections
            if "subsections" in obj:
                for sub_id, sub_data in obj["subsections"].items():
                    new_path = f"{section_path}/{sub_id}" if section_path else sub_id
                    traverse(sub_data, new_path)

            # Recurse into other dict values
            for key, value in obj.items():
                if key not in ("content", "subsections"):
                    traverse(value, section_path)

        elif isinstance(obj, list):
            for item in obj:
                traverse(item, section_path)

    # Start traversal from root (GEN, ENR, AD)
    for part_id, part_data in data.items():
        traverse(part_data, part_id)

    return images


async def process_images(
    images: list[dict],
    base_path: Path,
    model: str = "gemini-2.5-flash-lite",
    max_concurrent: int = 5,
    delay_between_batches: float = 1.0,
) -> list[dict]:
    """
    Process all images with rate limiting.

    Args:
        images: List of image info dicts
        base_path: Base path for resolving image paths
        model: Gemini model to use
        max_concurrent: Maximum concurrent API calls
        delay_between_batches: Delay between batches to avoid rate limits

    Returns:
        List of processed image results
    """
    results = []
    semaphore = asyncio.Semaphore(max_concurrent)

    async def process_one(img_info: dict) -> dict:
        async with semaphore:
            img_path = base_path / img_info["img_path"]
            caption = img_info.get("caption", "")

            result = await describe_image_with_gemini(
                str(img_path),
                caption=caption,
                model=model,
            )

            # Add original metadata
            result["img_path"] = img_info["img_path"]
            result["page_idx"] = img_info.get("page_idx")
            result["section_path"] = img_info.get("section_path", "")
            result["original_caption"] = caption

            return result

    # Process in batches to respect rate limits
    batch_size = max_concurrent

    with tqdm(total=len(images), desc="Processing images") as pbar:
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]

            tasks = [process_one(img) for img in batch]
            batch_results = await asyncio.gather(*tasks)
            results.extend(batch_results)

            pbar.update(len(batch))

            # Delay between batches
            if i + batch_size < len(images):
                await asyncio.sleep(delay_between_batches)

    return results


def generate_text_content(image_result: dict) -> str:
    """
    Generate searchable text content from image analysis result.

    This text can be added to the section content for indexing.
    """
    parts = []

    # Add chart type
    chart_type = image_result.get("chart_type", "")
    if chart_type and chart_type.lower() not in ("unknown", "other"):
        parts.append(f"[{chart_type} Chart]")

    # Add original caption
    if image_result.get("original_caption"):
        parts.append(image_result["original_caption"])

    # Add description
    if image_result.get("description"):
        parts.append(image_result["description"])

    # Add entities (now a simple list of names)
    entities = image_result.get("entities", [])
    if entities:
        # Handle both old format (list of dicts) and new format (list of strings)
        entity_names = []
        for ent in entities:
            if isinstance(ent, str):
                entity_names.append(ent)
            elif isinstance(ent, dict):
                entity_names.append(ent.get("name", ""))
        entity_names = [e for e in entity_names if e]
        if entity_names:
            parts.append("Entities: " + ", ".join(entity_names))

    # Add key info
    key_info = image_result.get("key_info", [])
    if key_info:
        parts.append("Key info: " + "; ".join(key_info))

    return "\n".join(parts)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Process SG-AIP images using Gemini Vision",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-n", "--num-images",
        type=int,
        default=None,
        help="Process only first N images (default: all)"
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start from image index N (default: 0)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash-lite",
        help="Gemini model to use (default: gemini-2.5-flash-lite)"
    )
    parser.add_argument(
        "--concurrent",
        type=int,
        default=5,
        help="Max concurrent API calls (default: 5)"
    )
    parser.add_argument(
        "--no-caption-only",
        action="store_true",
        help="Only process images without captions"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file (skip already processed images)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: SG-AIP/hybrid_auto/SG-AIP_image_descriptions.json)"
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    # Paths
    sg_aip_path = Path("SG-AIP/hybrid_auto")
    input_json = sg_aip_path / "SG-AIP_chunked_by_section.json"
    output_json = Path(args.output) if args.output else sg_aip_path / "SG-AIP_image_descriptions.json"

    # Check input exists
    if not input_json.exists():
        print(f"Error: Input file not found: {input_json}")
        return 1

    # Check API key
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: API key not found")
        print("Please set with: export GEMINI_API_KEY=your_api_key")
        print("            or: export GOOGLE_API_KEY=your_api_key")
        return 1

    # Load SG-AIP data
    print(f"Loading SG-AIP data from {input_json}...")
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Find all images
    print("Finding all images...")
    images = find_all_images(data)
    print(f"Found {len(images)} total images")

    # Separate by caption status
    with_caption = [img for img in images if img.get("caption")]
    without_caption = [img for img in images if not img.get("caption")]
    print(f"  - With caption: {len(with_caption)}")
    print(f"  - Without caption: {len(without_caption)}")

    # Filter to no-caption only if requested
    if args.no_caption_only:
        images = without_caption
        print(f"\nFiltering to images without captions: {len(images)}")

    # Load existing results if resuming
    existing_results = []
    processed_paths = set()
    if args.resume and output_json.exists():
        print(f"\nResuming from existing file: {output_json}")
        with open(output_json, "r", encoding="utf-8") as f:
            existing_results = json.load(f)
        processed_paths = {r.get("img_path") for r in existing_results if r.get("success")}
        print(f"  Found {len(processed_paths)} already processed images")

        # Filter out already processed
        images = [img for img in images if img.get("img_path") not in processed_paths]
        print(f"  Remaining to process: {len(images)}")

    # Apply start index
    if args.start > 0:
        images = images[args.start:]
        print(f"\nStarting from index {args.start}: {len(images)} images remaining")

    # Apply limit
    if args.num_images is not None:
        images = images[:args.num_images]
        print(f"\nLimiting to {args.num_images} images")

    if not images:
        print("\nNo images to process!")
        return 0

    # Process images
    print(f"\nProcessing {len(images)} images with Gemini vision...")
    print(f"  Model: {args.model}")
    print(f"  Max concurrent: {args.concurrent}")

    results = await process_images(
        images,
        base_path=sg_aip_path,
        model=args.model,
        max_concurrent=args.concurrent,
        delay_between_batches=1.0,
    )

    # Statistics
    successful = [r for r in results if r.get("success")]
    failed = [r for r in results if not r.get("success")]
    print(f"\nProcessing complete:")
    print(f"  - Successful: {len(successful)}")
    print(f"  - Failed: {len(failed)}")

    if failed:
        print("\nFailed images:")
        for r in failed[:5]:
            print(f"  - {r.get('img_path')}: {r.get('error', 'unknown error')}")
        if len(failed) > 5:
            print(f"  ... and {len(failed) - 5} more")

    # Generate text content for each result
    for result in results:
        result["text_content"] = generate_text_content(result)

    # Merge with existing results if resuming
    if args.resume and existing_results:
        # Update existing results with new ones
        existing_by_path = {r.get("img_path"): r for r in existing_results}
        for result in results:
            existing_by_path[result.get("img_path")] = result
        results = list(existing_by_path.values())
        print(f"\nMerged with existing: {len(results)} total results")

    # Save results
    print(f"\nSaving results to {output_json}...")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Results saved to {output_json}")

    # Print sample result
    if successful:
        print("\n" + "=" * 60)
        print("Sample result:")
        print("=" * 60)
        sample = successful[0]
        print(f"Image: {sample.get('img_path')}")
        print(f"Chart type: {sample.get('chart_type')}")
        print(f"Description: {sample.get('description', '')[:200]}...")
        print(f"Entities: {len(sample.get('entities', []))} found")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
