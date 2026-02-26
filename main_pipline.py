import os
import sys
from pipline_tools import load_jsonl, load_json_file, save_jsonl, filter_page, generate_screenshots, get_doc_info, convert_v2_json_to_flat
from tools_api_generation import whole_process
from tools_api_evidence import whole_process_evidence
from tools_select_method import select_change_format, clean_select_evidence
from tools_quotes import rename_image_positive, addquotes_rename
from tools_qa_validator import validate_qa_dataset
import re


def generation_data(pdf_path, initial_jsonl, start_page=None, end_page=None, validate_qa=True, min_qa_score=3.0):
    """
    Generate data from a PDF file.

    Args:
        pdf_path: Path to the PDF file (can be original or _origin.pdf)
        initial_jsonl: Output path for the initial jsonl file
        start_page: Starting page index (inclusive), None means from beginning
        end_page: Ending page index (inclusive), None means until end
        validate_qa: Whether to run LLM-based QA validation (default: True)
        min_qa_score: Minimum quality score to keep QA pairs (default: 3.0)
    """

    # Validate PDF file exists
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if not pdf_path.lower().endswith('.pdf'):
        raise ValueError(f"Input file must be a PDF: {pdf_path}")

    # Derive working directory and document name from PDF path
    file_path = os.path.dirname(os.path.abspath(pdf_path))  # Parent directory of PDF
    pdf_filename = os.path.basename(pdf_path)  # e.g., "SG-AIP_origin.pdf"

    # Handle both "SG-AIP.pdf" and "SG-AIP_origin.pdf" formats
    if pdf_filename.endswith('_origin.pdf'):
        doc_basename = pdf_filename.replace('_origin.pdf', '')  # e.g., "SG-AIP"
    else:
        doc_basename = os.path.splitext(pdf_filename)[0]  # e.g., "SG-AIP"

    print(f'Processing document: {doc_basename}')

    # Check if _origin.pdf exists, if not copy the input PDF
    origin_pdf_path = os.path.join(file_path, f'{doc_basename}_origin.pdf')
    if not os.path.exists(origin_pdf_path):
        import shutil
        shutil.copy(pdf_path, origin_pdf_path)
        print(f'Copied PDF to {origin_pdf_path}')

    # Find content_list file (.json or .jsonl) and images folder
    content_list_path = None
    images_path = None

    for filename in os.listdir(file_path):
        # Support both .jsonl and .json formats
        if 'content_list' in filename and (filename.endswith('.jsonl') or filename.endswith('.json')):
            # Prefer _content_list_v2.json if exists, otherwise use any content_list file
            candidate = os.path.join(file_path, filename)
            if content_list_path is None or 'v2' in filename:
                content_list_path = candidate
        elif filename == 'images' or filename.endswith('images'):
            candidate_path = os.path.join(file_path, filename)
            if os.path.isdir(candidate_path):
                images_path = candidate_path

    if content_list_path is None or not os.path.exists(content_list_path):
        raise FileNotFoundError(
            f'content_list file not found in {file_path}\n'
            f'Please run MinerU on the PDF first to generate the required files.'
        )

    if images_path is None or not os.path.exists(images_path):
        print(f'Warning: images folder not found in {file_path}')

    # Load content list (support both .json and .jsonl formats)
    print(f'Loading content list from: {content_list_path}')
    if content_list_path.endswith('.jsonl'):
        content_list_data = load_jsonl(content_list_path)
    else:
        # Load JSON and convert v2 format to flat format
        json_data = load_json_file(content_list_path)
        if json_data and isinstance(json_data, list) and len(json_data) > 0:
            # Check if it's v2 format (list of pages, each page is a list)
            if isinstance(json_data[0], list):
                print('Detected v2 JSON format, converting to flat format...')
                content_list_data = convert_v2_json_to_flat(json_data)
            else:
                content_list_data = json_data
        else:
            content_list_data = json_data if json_data else []

    # Extract suitable pages from content_list
    single_pages, multi_pages = filter_page(doc_basename, content_list_data, start_page=start_page, end_page=end_page)
    # Extraction method can be defined in filter_page in pipline_tools

    # Prepare related data based on filtered pages
    generate_screenshots(doc_basename, file_path, single_pages)

    # Make API calls for single page to generate results
    page_list = single_pages
    PROMPT_PATH = "prompt_bank/promptnew_single_with_class.txt"  # Single page prompt with classification

    model = "gemini-flash-lite-latest"  # Gemini model
    TEMPERATURE = 0.7  # Change generation temperature here
    maxretries = 5  # Maximum retry attempts per API call
    timeout = 35  # Maximum wait time per unsuccessful call before next attempt
    print('Starting API calls for single pages (using multi-page prompt)')

    whole_process(
        file_path=file_path,
        page_list=page_list,
        prompt_path=PROMPT_PATH,
        output_jsonlpath=initial_jsonl,
        model=model,
        temperature=TEMPERATURE,
        max_retries=maxretries,
        timeout=timeout,
        doc_name=doc_basename
    )  # See tools_api_generation.py for function details. API key changes should be defined in that file

    # Make API calls for multi-page questions to generate answers
    # page_list = multi_pages
    # PROMPT_PATH = "prompt_bank/promptnew_multi.txt"  # Prompt path for multi-page
    # print('Starting API calls for multi-page questions')
    # whole_process(
    #     file_path=file_path,
    #     page_list=page_list,
    #     prompt_path=PROMPT_PATH,
    #     output_jsonlpath=initial_jsonl,
    #     model=model,
    #     temperature=TEMPERATURE,
    #     max_retries=maxretries,
    #     timeout=timeout,
    #     doc_name=doc_basename
    # )

    # Aggregate, filter, and transform results format
    select_jsonl = re.sub(r'_initial\.jsonl$', '_select.jsonl', initial_jsonl)  # Define filtered output file path
    select_change_format(content_list_data, initial_jsonl, select_jsonl)

    # ============================================================
    # Step 5: LLM-based QA Validation
    # ============================================================
    if validate_qa:
        print('\nStarting LLM-based QA validation...')
        validated_jsonl = re.sub(r'_select\.jsonl$', '_validated.jsonl', select_jsonl)
        validation_stats = validate_qa_dataset(
            input_jsonl=select_jsonl,
            output_jsonl=validated_jsonl,
            model="gemini-flash-lite-latest",
            min_score=min_qa_score,
            batch_delay=0.5
        )
        print(f'Validation complete. Validated output saved to: {validated_jsonl}')
    else:
        print('Skipping QA validation (validate_qa=False)')

    # ============================================================
    # COMMENTED OUT: Evidence/quote processing steps (using retrieval instead)
    # ============================================================
    # # Prepare materials for API quotes selection
    # print('Starting API evidence selection calls')
    #
    # evidence_jsonl = re.sub(r'_initial\.jsonl$', '_evidence.jsonl', initial_jsonl)  # Define output result jsonl path
    # prompt_template_path = "prompt_bank/prompt_evidence_text_citing.txt"  # Prompt path for evidence selection
    # temperture = 0.7  # Evidence selection parameter setting
    # timeout = 40  # Maximum wait time per evidence selection call
    # max_retries = 3  # Maximum retry attempts per evidence item
    # maxlimit = 8  # Maximum text list items to select per page when generating evidence quotes
    #
    # # See tools_api_evidence.py for function details
    # # API key changes should be defined in that file
    # whole_process_evidence(select_jsonl, prompt_template_path, content_list_data, evidence_jsonl, temperture, timeout,
    #                        max_retries, maxlimit)
    #
    # # Filter generated jsonl based on: whether all inserted, whether not inserted, text similarity ratio
    # quotes_initial = re.sub(r'_initial.jsonl', '_initial_quotes.jsonl', initial_jsonl)  # Define initial quotes output path
    # ratio = 0.9  # Similarity threshold: similarity between interleaved_answer after evidence insertion and original. Items below this ratio will be filtered out
    # clean_select_evidence(select_jsonl, file_path, evidence_jsonl, quotes_initial, ratio)
    #
    # # Build quotes
    # quotes_positive = re.sub(r'_initial_quotes.jsonl', '_positive_quotes.jsonl', quotes_initial)  # Define positive_quotes output path
    # rename_image_positive(file_path, content_list_data, quotes_initial, quotes_positive)
    #
    # # Build negative samples
    # image_number = 5  # Total number of image samples
    # text_number = 10  # Total number of text samples
    # number = image_number + text_number
    # quotes_number = re.sub(r'_initial_quotes.jsonl', f'_quotes{number}.jsonl', quotes_initial)  # Define final quotes output path
    # addquotes_rename(quotes_positive, file_path, quotes_number, image_number, text_number)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python main_pipline.py <pdf_path> [output_jsonl] [start_page] [end_page] [--no-validate] [--min-score=N]")
        print("  pdf_path:      Path to the PDF file (required)")
        print("  output_jsonl:  Output jsonl file path (default: <pdf_name>_initial.jsonl)")
        print("  start_page:    Starting page index, inclusive (default: None)")
        print("  end_page:      Ending page index, inclusive (default: None)")
        print("  --no-validate: Skip LLM-based QA validation")
        print("  --min-score=N: Minimum QA quality score (default: 3.0)")
        sys.exit(1)

    # Parse arguments
    args = sys.argv[1:]
    validate_qa = True
    min_qa_score = 3.0
    positional_args = []

    for arg in args:
        if arg == '--no-validate':
            validate_qa = False
        elif arg.startswith('--min-score='):
            min_qa_score = float(arg.split('=')[1])
        else:
            positional_args.append(arg)

    pdf_path = positional_args[0]

    # Default output path based on PDF name
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    initial_jsonl = positional_args[1] if len(positional_args) > 1 else f"{pdf_name}_initial.jsonl"

    # Optional page range
    start_page = int(positional_args[2]) if len(positional_args) > 2 else None
    end_page = int(positional_args[3]) if len(positional_args) > 3 else None

    generation_data(pdf_path, initial_jsonl, start_page=start_page, end_page=end_page,
                    validate_qa=validate_qa, min_qa_score=min_qa_score)
