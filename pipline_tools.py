import json
from collections import Counter
import random
import shutil
import fitz
import os
from typing import List, Tuple, Union
import base64


def load_images_as_base64(image_paths):
    """
    Load images from local paths and encode them as Base64 strings.
    :param image_paths: List of image file paths.
    :return: List of Base64-encoded strings.
    """
    base64_images = []
    for image_path in image_paths:
        if os.path.exists(image_path):
            with open(image_path, "rb") as image_file:
                encoded_image = base64.b64encode(image_file.read()).decode("utf-8")
                base64_images.append(encoded_image)
        else:
            print(f"Warning: Image file not found at: {image_path}")
    return base64_images


def save_jsonl(data_list, filename):
    with open(filename, 'w', encoding="utf-8") as file:
        for data in data_list:
            json.dump(data, file, ensure_ascii=False)
            file.write('\n')

def load_jsonl(filename, debug_mode=False):
    data_list = []
    with open(filename, 'r', encoding="utf-8") as file:
        for line in file:
            if not debug_mode:
                data_list.append(json.loads(line.strip()))
            else:
                try:
                    data_list.append(json.loads(line.strip()))
                except:
                    print(line.strip())
    return data_list


def load_json_file(filepath):
    try:
        with open(filepath, 'r', encoding="utf-8") as file:
            data = json.load(file)
        return data
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' does not exist.")
    except json.JSONDecodeError:
        print(f"Error: The file '{filepath}' is not a valid JSON file.")
    except Exception as e:
        print(f"An error occurred: {e}")


def convert_v2_json_to_flat(json_data):
    """
    Convert v2 JSON format (nested pages) to flat format expected by pipeline.

    Args:
        json_data: List of pages, where each page is a list of elements

    Returns:
        List of flat items with page_idx, type, text, img_path, img_description
    """
    flat_list = []

    for page_idx, page_elements in enumerate(json_data):
        for element in page_elements:
            elem_type = element.get('type', '')
            item = {
                'page_idx': page_idx,
                'type': elem_type,
                'bbox': element.get('bbox', [])
            }

            # Handle text content - set type='text' for compatibility with pipeline
            if elem_type == 'title':
                title_content = element.get('content', {}).get('title_content', [])
                text = ' '.join([t.get('content', '') for t in title_content if t.get('type') == 'text'])
                item['text'] = text
                item['type'] = 'text'  # Override to 'text' for pipeline compatibility
                item['text_level'] = element.get('content', {}).get('level', 1)

            elif elem_type == 'paragraph':
                para_content = element.get('content', {}).get('paragraph_content', [])
                text = ' '.join([t.get('content', '') for t in para_content if t.get('type') == 'text'])
                item['text'] = text
                item['type'] = 'text'  # Override to 'text' for pipeline compatibility

            elif elem_type == 'list':
                list_items = element.get('content', {}).get('list_items', [])
                texts = []
                for li in list_items:
                    item_content = li.get('item_content', [])
                    texts.append(' '.join([t.get('content', '') for t in item_content if t.get('type') == 'text']))
                item['text'] = '\n'.join(texts)
                item['type'] = 'text'  # Override to 'text' for pipeline compatibility

            elif elem_type == 'image':
                content = element.get('content', {})
                img_source = content.get('image_source', {})
                img_path = img_source.get('path', '')
                if img_path and img_path != 'images/':
                    item['img_path'] = img_path
                    # Get caption as description
                    captions = content.get('image_caption', [])
                    caption_text = ' '.join([c.get('content', '') for c in captions if isinstance(c, dict)])
                    item['img_description'] = caption_text if caption_text else f"Image from page {page_idx}"

            elif elem_type == 'table':
                content = element.get('content', {})
                img_source = content.get('image_source', {})
                img_path = img_source.get('path', '')
                if img_path and img_path != 'images/':
                    item['img_path'] = img_path
                    item['type'] = 'table'
                    # Get caption as description
                    captions = content.get('table_caption', [])
                    caption_text = ' '.join([c.get('content', '') for c in captions if isinstance(c, dict)])
                    item['img_description'] = caption_text if caption_text else f"Table from page {page_idx}"

            flat_list.append(item)

    return flat_list

def find_consecutive_sequences(numbers, k=2):
    results = []

    for i in range(len(numbers) - 1):
        # We initialize a temporary list with the current number if the next number is consecutive
        if numbers[i + 1] == numbers[i] + 1:
            # Start a temporary sequence
            temp = [numbers[i]]
            # Count the length of consecutive numbers
            count = 1  # We already have one element in temp

            while i + 1 < len(numbers) and numbers[i + 1] == numbers[i] + 1:
                temp.append(numbers[i + 1])
                count += 1
                i += 1
                # If we reach the required length, save the sequence
                if count == k:
                    results.append(temp[-k:])  # append only the last k elements

    return results

def filter_page(doc_name, content_list_data, start_page=None, end_page=None,
                image_samples=300, table_samples=100, text_samples=100):
    """
    Filter and sample pages from content_list_data by content type.

    Args:
        doc_name: Document name
        content_list_data: Content list data from jsonl
        start_page: Starting page index (inclusive), None means from beginning
        end_page: Ending page index (inclusive), None means until end
        image_samples: Number of pages with images to sample (default: 300)
        table_samples: Number of pages with tables to sample (default: 100)
        text_samples: Number of text-only pages to sample (default: 100)

    Returns:
        single_pages: List of single page indices (deduplicated)
        multi_pages: List of multi-page sequences
    """
    # Find all pages and detect blank pages
    all_page_indices = set()
    blank_pages = set()

    for item in content_list_data:
        page_idx = item.get('page_idx', 0)
        all_page_indices.add(page_idx)

        # Check for "Intentionally Left Blank" pages
        text = item.get('text', '')
        if text and 'intentionally' in text.lower() and 'blank' in text.lower():
            blank_pages.add(page_idx)

    # Filter by page range and blank pages
    valid_pages = []
    skipped_blank = []

    for page_idx in all_page_indices:
        # Filter by page range if specified
        if start_page is not None and page_idx < start_page:
            continue
        if end_page is not None and page_idx > end_page:
            continue

        # Filter out "Intentionally Left Blank" pages
        if page_idx in blank_pages:
            skipped_blank.append(page_idx)
            continue

        valid_pages.append(page_idx)

    valid_pages = sorted(set(valid_pages))

    if skipped_blank:
        print(f'{doc_name} skipped {len(skipped_blank)} "Intentionally Left Blank" pages')

    # Categorize pages by content type
    pages_with_images = set()
    pages_with_tables = set()

    for item in content_list_data:
        page_idx = item.get('page_idx', 0)
        if page_idx not in valid_pages:
            continue

        item_type = item.get('type', '')

        # Pages with images (type='image' or has img_path but not table)
        if item_type == 'image' or ('img_path' in item and item_type != 'table'):
            pages_with_images.add(page_idx)

        # Pages with tables
        if item_type == 'table':
            pages_with_tables.add(page_idx)

    # Text-only pages (no images, no tables)
    text_only_pages = set(valid_pages) - pages_with_images - pages_with_tables

    print(f'{doc_name} found {len(pages_with_images)} pages with images')
    print(f'{doc_name} found {len(pages_with_tables)} pages with tables')
    print(f'{doc_name} found {len(text_only_pages)} text-only pages')

    # Sample from each category
    sampled_image_pages = list(pages_with_images)
    if len(sampled_image_pages) > image_samples:
        sampled_image_pages = random.sample(sampled_image_pages, image_samples)

    sampled_table_pages = list(pages_with_tables)
    if len(sampled_table_pages) > table_samples:
        sampled_table_pages = random.sample(sampled_table_pages, table_samples)

    sampled_text_pages = list(text_only_pages)
    if len(sampled_text_pages) > text_samples:
        sampled_text_pages = random.sample(sampled_text_pages, text_samples)

    print(f'{doc_name} sampled {len(sampled_image_pages)} image pages (target: {image_samples})')
    print(f'{doc_name} sampled {len(sampled_table_pages)} table pages (target: {table_samples})')
    print(f'{doc_name} sampled {len(sampled_text_pages)} text-only pages (target: {text_samples})')

    # Deduplicate and combine all sampled pages
    single_pages = sorted(set(sampled_image_pages) | set(sampled_table_pages) | set(sampled_text_pages))

    print(f'{doc_name} total after dedup: {len(single_pages)} pages')

    # Generate multi-page sequences (for future use)
    multi_pages = []
    for k in range(2, 4):
        result = find_consecutive_sequences(single_pages, k)
        if len(result) < 5:
            multi_pages.extend(result)
        else:
            multi_pages.extend(random.sample(result, 5))

    print(f'{doc_name} filtered {len(single_pages)} single pages')
    print(f'{doc_name} filtered {len(multi_pages)} multi-pages: {multi_pages}')
    return single_pages, multi_pages






def generate_screenshots(doc_name, file_path, single_pages):
    # Get document name (without .pdf suffix)
    docname = doc_name
    base_dir = file_path
    # Construct full path to PDF file
    pdfpath = os.path.join(base_dir, f'{docname}_origin.pdf')

    # Construct screenshot folder path and ensure it exists
    screenshot_dir = os.path.join(base_dir, 'screenshots')
    if os.path.exists(screenshot_dir):
        shutil.rmtree(screenshot_dir)
    if not os.path.exists(screenshot_dir):
        os.makedirs(screenshot_dir)
    try:
        doc = fitz.open(pdfpath)
    except Exception as e:
        print(f"Unable to open PDF file {pdfpath}: {e}")
    n = 0
    # Save screenshot for each page in the list
    for page in single_pages:
        # PyMuPDF page numbers start from 0
        page_index = page
        try:
            page_obj = doc.load_page(page_index)
            pix = page_obj.get_pixmap()
            # Construct full path to save screenshot
            pagepath = os.path.join(screenshot_dir, f'page_{page}.png')
            pix.save(pagepath)
            n += 1
        except Exception as e:
            print(f"Error processing page {page}: {e}")
    if n == len(single_pages):
        print(f'Screenshots saved successfully. Document {doc_name} saved {n} screenshots')
    else:
        print('Screenshots saved incompletely')
    doc.close()

def get_doc_info(doc_name: str, multipage: Union[int, List[int]], file_path: str) -> Tuple[List[str], List[str], List[str]]:
    # If multipage is int, convert to list
    if isinstance(multipage, int):
        multipage = [multipage]
    screenshot_list = []
    image_list = []
    image_des_list = []

    try:
        for page in multipage:
            screenshot_path = os.path.join(file_path, 'screenshots', f'page_{page}.png')
            if not os.path.exists(screenshot_path):
                print(f"Warning: No screenshot found for page {page} in document {doc_name}")
            else:
                screenshot_list.append(screenshot_path)

        # Find content_list file (support both .jsonl and .json formats)
        content_list_path = None
        for filename in os.listdir(file_path):
            if 'content_list' in filename and (filename.endswith('.jsonl') or filename.endswith('.json')):
                candidate = os.path.join(file_path, filename)
                if content_list_path is None or 'v2' in filename:
                    content_list_path = candidate

        if content_list_path is None:
            raise FileNotFoundError(f"No content_list file found in {file_path}")

        # Load content based on file type
        if content_list_path.endswith('.jsonl'):
            content_data_list = load_jsonl(content_list_path)
        else:
            json_data = load_json_file(content_list_path)
            if json_data and isinstance(json_data, list) and len(json_data) > 0 and isinstance(json_data[0], list):
                content_data_list = convert_v2_json_to_flat(json_data)
            else:
                content_data_list = json_data if json_data else []

        # Process content data to find images
        for content_data in content_data_list:
            if content_data.get('page_idx') in multipage and 'img_path' in content_data:
                image_path = os.path.join(file_path, content_data['img_path'])
                if not os.path.exists(image_path):
                    print(f"Warning: Image not found at {image_path}")
                    continue

                # Get image description
                image_description = content_data.get('img_description', '')
                if not image_description:
                    print(f"Warning: No image description found for {image_path}")
                    image_description = f"Image from page {content_data.get('page_idx')}"

                # Append to result lists
                image_list.append(image_path)
                image_des_list.append(image_description)

        # Validate results (warnings disabled - many pages don't have images)
        # if not screenshot_list:
        #     print(f"Warning: No screenshots found for document {doc_name}")
        # if not image_list:
        #     print(f"Warning: No images found for document {doc_name}")

        # Ensure lists are aligned
        if len(image_list) != len(image_des_list):
            print(f"Warning: Mismatch between number of images ({len(image_list)}) "
                  f"and descriptions ({len(image_des_list)})")

    except Exception as e:
        print(f"Error processing document {doc_name}: {e}")
        # Return whatever we managed to collect before the error
        return screenshot_list, image_list, image_des_list

    return screenshot_list, image_list, image_des_list

def select_change_format(content_list_data,initial_jsonl,select_jsonl):

    data = load_jsonl(initial_jsonl)
    output_list = []
    # After filtering, perform conversion filtering here:
    # 1. Detect items without inserted images
    # 2. Detect items where inserted images cannot be found

    data = data
    # Iterate through data and process each question
    number = 0
    for item in data:
        doc_name = item['doc_name'].replace('.pdf', '')
        item['doc_name']=doc_name
        page_list = item['page_idx']
        if type(page_list) is int:
            page_list=[page_list]
        for content_data in content_list_data:
            if content_data['page_idx'] in page_list and 'img_path' in content_data:
                matched = False  # Flag indicating whether path matches
                for figure_key, figure in item.get('interleaved_answer', {}).get('figure', {}).items():
                    # Compare if path endings match
                    figure_path = os.path.basename(figure.get('img_path', ''))
                    content_path = os.path.basename(content_data['img_path'])

                    if figure_path == content_path:
                        figure['img_page_idx'] = content_data['page_idx']  # Update to single page number
                        matched = True  # Mark as match successful

                # If no match found, print debug info
                if not matched:
                    print(
                        f"No matching figure found for imgpath: {content_data['img_path']} in document: {doc_name}")

            # Update domain field
        interleaved_answer = item['interleaved_answer']
        page=item['page_idx']
        if type(page) is int:
            page=[page]

        item_new = {"q_id": number, "doc_name": item['doc_name'], "q_type": item['evidence_type'],
                    "question": item['question'], "page_idx":page, "answer_short": item['short_answer'],"answer_interleaved":interleaved_answer,
                    "evidence": item['evidence_list'],}
        output_list.append(item_new)
        number+=1
    save_jsonl(output_list, select_jsonl)
    print(f'Successfully saved filtered jsonl file at {select_jsonl}')





def get_text_evidence(qid,select_jsonl,content_list_data,max_limit):
    data = load_jsonl(select_jsonl)
    result_list = []
    for item in data:
        q_id = item["q_id"]
        page_idx = item["page_idx"]
        contentlist = content_list_data
        index = []
        # Process each page: collect up to max_limit records per page
        for page in page_idx:
            count = 0
            for content in contentlist:
                # PDF page numbers in content are stored starting from 0
                if content.get("page_idx") == page and content.get('type') == 'text':
                    if count < max_limit:
                        index.append(contentlist.index(content))
                        count += 1
        result_list.append({"id": q_id, "o": index })

    textlist = []
    for item in result_list:
        if item['id'] == qid:
            que=item['o']
    num=0
    for quenumber in que:
        for item in content_list_data:
            if content_list_data.index(item) == quenumber and item['type']=='text':
                textlist.append({"id": num, "page_id": item['page_idx'], "text": item['text']})
                num += 1


    return textlist



def convert_list_to_string(text_data):
    """
    Convert a list of dictionaries with text to a formatted string.
    Each item in the list will be represented as '[id] text_content\n'.

    :param text_data: List of dictionaries containing 'id' and 'text' keys
    :return: A single formatted string
    """
    result = []
    for item in text_data:
        text_id = item.get('id', 'Unknown')  # Get id, default to 'Unknown'
        text_content = item.get('text', '')  # Get text content, default to empty string
        if text_content.strip():  # Only process non-empty text
            result.append(f"[{text_id}] {text_content}")
    return '\n'.join(result)