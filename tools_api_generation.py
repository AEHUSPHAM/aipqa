

import os
import time
import json
import base64
import re
from google import genai
from google.genai import types
from pipline_tools import get_doc_info
from tqdm import tqdm


def initialize_gemini_client():
    """Initialize Gemini client with API key"""
    # Set your Gemini API key here or use environment variable
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set")
    return genai.Client(api_key=api_key)


def load_images_as_bytes(image_paths):
    """
    Load images from local paths and return as bytes with mime types.
    :param image_paths: List of image file paths.
    :return: List of tuples (image_bytes, mime_type).
    """
    images_data = []
    for image_path in image_paths:
        if os.path.exists(image_path):
            with open(image_path, "rb") as image_file:
                image_bytes = image_file.read()
                # Determine mime type based on extension
                ext = os.path.splitext(image_path)[1].lower()
                mime_type = {
                    '.png': 'image/png',
                    '.jpg': 'image/jpeg',
                    '.jpeg': 'image/jpeg',
                    '.gif': 'image/gif',
                    '.webp': 'image/webp'
                }.get(ext, 'image/jpeg')
                images_data.append((image_bytes, mime_type))
        else:
            print(f"Warning: Image file not found at: {image_path}")
    return images_data


def call_gemini_for_question_generation(client, system_prompt, screenshots, figures, figure_descriptions,
                                        model, temperature=0.7):
    """
    Generate a question and answers using Gemini API.

    :param client: Initialized Gemini client.
    :param system_prompt: System-level prompt.
    :param screenshots: List of tuples (image_bytes, mime_type) for screenshots.
    :param figures: List of tuples (image_bytes, mime_type) for figures.
    :param figure_descriptions: List of textual descriptions for figures.
    :param model: Model name to use.
    :param temperature: Sampling temperature for the model.
    :return: JSON response from Gemini API.
    """
    # Constructing content for Gemini
    contents = []

    # Add system prompt as first text
    contents.append(system_prompt)

    # Add introduction text
    contents.append("Below is the supporting evidence, including (1) screenshot pages, (2) cropped figure/table with description\n\n")
    contents.append("(1) **Screenshot pages** are:")

    # Adding screenshot images
    for i, (img_bytes, mime_type) in enumerate(screenshots):
        contents.append(f"\n - this is screenshot page {i + 1}: ")
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))

    # Adding cropped figures with descriptions
    contents.append("\n\n(2) **Cropped figures/tables** are:")
    for i, ((img_bytes, mime_type), description) in enumerate(zip(figures, figure_descriptions)):
        contents.append(f"\n - this is figure {i + 1}: ")
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
        contents.append(f"\n   figure {i + 1} description: {description}")

    # Sending request to Gemini
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=4096,  # Increased for multiple questions per call
                response_mime_type="application/json"
            )
        )

        # Parse and return JSON response
        response_text = response.text
        return json.loads(response_text)

    except Exception as e:
        print(f"Error in API call: {e}")
        raise


def process_question_generation_and_retry(question_id, pages, file_path, prompt_path, model, temperature,
                                          max_retries, timeout, doc_name=None):
    """
    Process page group and call API to generate Q&A (with retry mechanism)
    """
    if doc_name is None:
        doc_name = os.path.basename(file_path)
    retries = 0
    success = False
    while retries < max_retries and not success:
        try:
            print(f"Processing document {doc_name}, pages {pages} (Attempt {retries + 1})")
            start_time = time.time()

            # Get screenshots and image info
            screenshot_list, image_list, image_des_list = get_doc_info(doc_name, pages, file_path)
            if not screenshot_list:
                raise Exception(f"No screenshots found for document {doc_name}, pages {pages}")

            # Initialize Gemini client and load system prompt
            client = initialize_gemini_client()
            with open(prompt_path, 'r', encoding='utf-8') as prompt_file:
                system_prompt = prompt_file.read().strip()

            # Load images as bytes
            screenshots = load_images_as_bytes(screenshot_list)
            figures = load_images_as_bytes(image_list)

            # Call API to generate Q&A
            result = call_gemini_for_question_generation(
                client, system_prompt, screenshots, figures, image_des_list,
                model, temperature
            )

            # Build figure info for all questions
            figure_info = {}
            for idx, (figure_path, description) in enumerate(zip(image_list, image_des_list), start=1):
                figure_key = f"figure{idx}"
                figure_info[figure_key] = {
                    "img_path": "/".join(figure_path.split("/")[-3:]),
                    "img_caption": "",
                    "img_description": description
                }

            # Handle new multi-question format or legacy single-question format
            questions_list = result.get("questions", [result])  # Fallback to single question

            output_entries = []
            for q_idx, q_result in enumerate(questions_list):
                # Construct output entry for each question
                output_entry = {
                    "question_id": question_id + q_idx,
                    "model": model,
                    "doc_name": doc_name + ".pdf",
                    "evidence_type": q_result.get("type", ""),
                    "question": q_result.get("question", ""),
                    "short_answer": q_result.get("short answer", ""),
                    "answerable": q_result.get("answerable", True),
                    "unanswerable_reason": q_result.get("unanswerable_reason", ""),
                    "page_idx": pages,
                    "interleaved_answer": {
                        "text": q_result.get("long answer", ""),
                        "figure": figure_info
                    },
                    "evidence_list": q_result.get("evidence list", [])
                }
                output_entries.append(output_entry)

            elapsed_time = time.time() - start_time
            if elapsed_time > timeout:
                raise TimeoutError(f"Processing timed out after {elapsed_time} seconds")

            print(f"Successfully processed pages {pages} for document {doc_name}: {len(output_entries)} questions generated")
            success = True
            return output_entries

        except TimeoutError as te:
            print(f"Timeout error: {te}. Retrying...")
            retries += 1
        except Exception as e:
            print(f"Error during processing: {e}. Retrying...")
            retries += 1

    if not success:
        print(f"Failed to process document {doc_name}, pages {pages} after {max_retries} attempts")
        return False


def whole_process(file_path, page_list, prompt_path, output_jsonlpath,
                  model, temperature, max_retries, timeout, doc_name=None):
    """
    Process all documents and their page groups.
    """
    # Ensure output directory exists (if path has a directory component)
    output_dir = os.path.dirname(output_jsonlpath)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    stats = {'total': 0, 'successful': 0, 'failed': 0}
    question_id = 0

    # Open output file in append mode
    with open(output_jsonlpath, "a", encoding="utf-8") as outfile:
        for page in tqdm(page_list, desc="Processing page groups"):
            stats['total'] += 1

            output_entries = process_question_generation_and_retry(
                question_id=question_id,
                pages=page,
                file_path=file_path,
                prompt_path=prompt_path,
                model=model,
                temperature=temperature,
                max_retries=max_retries,
                timeout=timeout,
                doc_name=doc_name
            )

            if output_entries:
                stats['successful'] += 1
                # Handle both list (new format) and single entry (legacy)
                if isinstance(output_entries, list):
                    for entry in output_entries:
                        outfile.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    question_id += len(output_entries)
                else:
                    outfile.write(json.dumps(output_entries, ensure_ascii=False) + "\n")
                    question_id += 1
            else:
                stats['failed'] += 1

    # Print processing statistics
    print("\nProcessing Summary:")
    print(f"Total page groups: {stats['total']}")
    print(f"Successfully processed: {stats['successful']}")
    print(f"Failed to process: {stats['failed']}")
    print(f"Total questions generated: {question_id}")
    success_rate = (stats['successful'] / stats['total'] * 100) if stats['total'] > 0 else 0
    print(f"Success rate: {success_rate:.2f}%")
    return stats


if __name__ == "__main__":
    page_list = [0, 3, 4, 5]
    file_path = 'testdata/2020.acl-main.45'
    PROMPT_PATH = "prompt_bank/promptnew_multi_with_class.txt"
    OUTPUT_JSONl_PATH = "testoutcome/output.jsonl"
    model = "gemini-3-flash-preview"
    TEMPERATURE = 0.7
    maxretries = 5
    timeout = 35

    whole_process(
        file_path=file_path,
        page_list=page_list,
        prompt_path=PROMPT_PATH,
        output_jsonlpath=OUTPUT_JSONl_PATH,
        model=model,
        temperature=TEMPERATURE,
        max_retries=maxretries,
        timeout=timeout
    )
