import json
import os
import shutil
from nturl2path import pathname2url
import re
import random
from pipline_tools import load_jsonl,save_jsonl

def extract_figure_numbers(answer_interleaved):
    """
    Extract figure numbers from answer_interleaved using regex.

    :param answer_interleaved: Text containing figure references
    :return: List of extracted figure numbers
    """
    pattern = r"!\[.*?\]\((figure\d+)\)"  # Match patterns like ![title](figure1)
    figures = re.findall(pattern, answer_interleaved)
    return figures

def replace_figure_with_image(text):
    """
    Replace ![xxx](figureX) format with ![xxx](imageX) in text

    :param text: Input text
    :return: Text with replacements made
    """
    # Use regex to replace figureX with imageX
    modified_text = re.sub(r'(\!\[.*?\]\()figure(\d+)(\))', r'\1image\2\3', text)

    return modified_text

def save_jsonl(data_list, filename):
    with open(filename, 'w', encoding="utf-8") as file:
        for data in data_list:
            json.dump(data, file, ensure_ascii=False)
            file.write('\n')



def rename_image_positive(file_path,content_list_data,quotes_initial,quotes_positive):

    pathrecord=[]
    doc_name=os.path.basename(file_path)
    num=0
    numlayout=0
    for item in content_list_data:
        if item['type'] !='text' and 'img_path' in item:
            img_path=f'{file_path}/{item["img_path"]}'
            images_path = os.path.join(file_path, 'new_images')
            os.makedirs(images_path, exist_ok=True)
            path2 = f'{images_path}/{doc_name}_image{num}.jpg'
            if not os.path.exists(img_path):
                print(f"Source file does not exist: {img_path}")
            else:
                shutil.copy2(img_path, path2)
                pathrecord.append({'img_path':img_path,'path2':path2,'layout':numlayout})
                num=num+1
        numlayout=numlayout+1
    json_file = f"{file_path}/pathrecord.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(pathrecord, f, ensure_ascii=False, indent=4)  # indent=4 for formatted JSON
    print(f"New image files generated, corresponding image list saved to {json_file}")

    list2 = []
    imglist=pathrecord
    list3=load_jsonl(quotes_initial)
    for question in list3:
        text_quotes = []
        img_quotes = []
        gold_quotes = []
        contentdata=content_list_data

        # text quotes
        text = question['text']
        for item in text:
            for content in content_list_data:
                if 'text' in content and item['text'] == content['text']:
                    type = content['type']
                    layout = contentdata.index(content)

            text_quotes.append({
                'quote_id': f"text{item['id']}",
                'type': type,
                'text': item['text'],
                'page_id': item['page_id'],
                'layout_id': layout

            })

        # img quotes
        figure = question['figure']['figure']
        for key, value in figure.items():
            if key.startswith('figure'):
                number = int(key.replace("figure", ""))
                path = os.path.basename(value['img_path'])
                for content in contentdata:
                    if 'img_path' in content and os.path.basename(content['img_path']) == path:
                        type = content['type']
                        layout = contentdata.index(content)

                for img in imglist:
                    if os.path.basename(img['img_path']) == path:
                        imagepath = img['path2']
                        layout2 = img['layout']
                if layout2 != layout:
                    print(f'not layout for {path}')

                img_quotes.append({
                    'quote_id': f'image{number}',
                    'type': type,
                    'img_path': imagepath,
                    'img_description': value['img_description'],
                    'page_id': value['img_page_idx'],
                    'layout': layout,
                })
        # gold quotes
        if question['need_text'] == True:
            for indices in question['evidence_indices']:
                gold_quotes.append(f'text{indices}')
        figures = extract_figure_numbers(question['answer_interleaved'])
        for figure in figures:
            number = int(figure.replace("figure", ""))
            gold_quotes.append(f'image{number}')

        # interleaved
        interleaved = replace_figure_with_image(question['answer_interleaved'])

        list2.append({'q_id': question['q_id'],
                      'doc_name': question['doc_name'],
                      'question': question['question'],
                      'evidence_modality_type': question['evidence_modality_type'],
                      'question_type': question['question_type'],
                      'text_quotes': text_quotes,
                      'img_quotes': img_quotes,
                      'gold_quotes': gold_quotes,
                      'answer_short': question['answer_short'],
                      'answer_interleaved': interleaved,

                      })
        # Keep only true quotes
        for question in list2:
            type=[]
            text_quotes = question['text_quotes']
            img_quotes = question['img_quotes']
            gold_quotes = question['gold_quotes']

            # Only keep text_quotes that are in gold_quotes
            question['text_quotes'] = [quote for quote in text_quotes if quote['quote_id'] in gold_quotes]
            question['img_quotes'] =[quote for quote in img_quotes if quote['quote_id'] in gold_quotes]
            for item in img_quotes:
                if 'layout' in item:
                    item['layout_id'] = item.pop('layout')
            for item in gold_quotes:
                if item.startswith('text'):
                    type.append('text')
                if item.startswith('image'):
                    for quote in question['img_quotes']:
                        if quote['quote_id'] == item:
                            layout=quote['layout_id']
                    type.append(content_list_data[layout]['type'])
            type=list(set(type))
            question['evidence_modality_type'] = type



        # Save processed data
    save_jsonl(list2, quotes_positive)
    print(f'positive_quotes generated at {quotes_positive}')


def rename_quotes(data):
    # 1. Create mapping from layout_id to old ID
    layout_to_old = {}
    for quote in data['text_quotes'] + data['img_quotes']:
        layout_to_old[quote['layout_id']] = quote['quote_id']

    # 2. Create new random ID sequences
    text_nums = list(range(1, len(data['text_quotes']) + 1))
    image_nums = list(range(1, len(data['img_quotes']) + 1))
    random.shuffle(text_nums)
    random.shuffle(image_nums)

    # 3. Create mapping from layout_id to new ID
    layout_to_new = {}
    text_counter = 0
    image_counter = 0

    # Map text_quotes
    for quote in data['text_quotes']:
        layout_id = quote['layout_id']
        new_id = f'text{text_nums[text_counter]}'
        layout_to_new[layout_id] = new_id
        text_counter += 1

    # Map img_quotes
    for quote in data['img_quotes']:
        layout_id = quote['layout_id']
        new_id = f'image{image_nums[image_counter]}'
        layout_to_new[layout_id] = new_id
        image_counter += 1

    # 4. Update quote_id
    for quote in data['text_quotes']:
        quote['quote_id'] = layout_to_new[quote['layout_id']]

    for quote in data['img_quotes']:
        quote['quote_id'] = layout_to_new[quote['layout_id']]

    # 5. Update gold_quotes
    new_gold_quotes = []
    for gold_id in data['gold_quotes']:
        # Find corresponding layout_id
        for quote in data['text_quotes'] + data['img_quotes']:
            if layout_to_old[quote['layout_id']] == gold_id:
                new_gold_quotes.append(layout_to_new[quote['layout_id']])
                break
    data['gold_quotes'] = new_gold_quotes

    # 6. Update references in answer
    answer = data['answer_interleaved']

    # Update text references [X]
    for layout_id, old_id in layout_to_old.items():
        if old_id.startswith('text'):
            old_num = old_id.replace('text', '')
            new_id = layout_to_new[layout_id]
            new_num = new_id.replace('text', '')
            answer = re.sub(r'\[' + re.escape(str(old_num)) + r'\]',
                            f'[{new_num}]', answer)

    # Update image references ![xxx](imageX)
    # First find all image references
    img_refs = re.findall(r'!\[([^\]]*)\]\(([^)]+)\)', answer)
    for desc, old_id in img_refs:
        # Find corresponding layout_id
        for quote in data['img_quotes']:
            if layout_to_old[quote['layout_id']] == old_id:
                new_id = layout_to_new[quote['layout_id']]
                answer = answer.replace(f'![{desc}]({old_id})',
                                        f'![{desc}]({new_id})')
                break

    data['answer_interleaved'] = answer
    return data

def addquotes_rename(positive_quotes,file_path,quotes_number,imagenumber, textnumber):

    # Initialize file paths and data
    image_record = os.path.join(file_path,'pathrecord.json')
    list1=load_jsonl(positive_quotes)
    with open(image_record, 'r', encoding='utf-8') as f3:
        pathdata = json.load(f3)

    total_processed = 0
    total_records = len(list1)
    # Process each record
    for question in list1:
        try:
            q_id = question['q_id']
            doc_name = question['doc_name']
            text_quotes = question['text_quotes']
            img_quotes = question['img_quotes']

            # Read content_list (support both .jsonl and .json formats)
            contentlist = []
            content_list_path = None
            for fname in os.listdir(file_path):
                if 'content_list' in fname and (fname.endswith('.jsonl') or fname.endswith('.json')):
                    candidate = os.path.join(file_path, fname)
                    if content_list_path is None or 'v2' in fname:
                        content_list_path = candidate

            if content_list_path is None:
                print(f"Warning: No content_list file found for doc {doc_name}")
                total_processed += 1
                continue

            try:
                if content_list_path.endswith('.jsonl'):
                    with open(content_list_path, 'r', encoding='utf-8') as f3:
                        for line in f3:
                            data3 = json.loads(line)
                            contentlist.append(data3)
                else:
                    with open(content_list_path, 'r', encoding='utf-8') as f3:
                        json_data = json.load(f3)
                        # Check if v2 format (list of pages)
                        if json_data and isinstance(json_data, list) and len(json_data) > 0 and isinstance(json_data[0], list):
                            from pipline_tools import convert_v2_json_to_flat
                            contentlist = convert_v2_json_to_flat(json_data)
                        else:
                            contentlist = json_data if json_data else []
            except Exception as e:
                print(f"Warning: Could not load content list for doc {doc_name}: {str(e)}")
                total_processed += 1
                continue

            true_text_number = len(text_quotes)
            true_img_number = len(img_quotes)

            if not contentlist:
                print(f"Warning: Empty content list for doc {doc_name}")
                total_processed += 1
                continue

            # Get existing layout_ids
            used_text_layouts = {quote['layout_id'] for quote in text_quotes}
            used_img_layouts = {quote['layout_id'] for quote in img_quotes}
            used_img_paths = {quote['img_path'] for quote in img_quotes}

            # Find base page
            base_page = (text_quotes[0]['page_id'] if text_quotes else
                         img_quotes[0]['page_id'] if img_quotes else
                         min(c['page_idx'] for c in contentlist))

            checked_pages = set()
            step = 0
            max_page = max(c['page_idx'] for c in contentlist)
            min_page = min(c['page_idx'] for c in contentlist)
            max_steps = max_page - min_page + 1

            # Add text and image quotes from contentlist
            while ((true_text_number < textnumber or true_img_number < imagenumber)
                   and step < max_steps):
                candidate_pages = [base_page + step, base_page - step] if step > 0 else [base_page]
                new_found = False

                for page in candidate_pages:
                    if page in checked_pages or page < min_page or page > max_page:
                        continue
                    checked_pages.add(page)

                    for content_idx, content in enumerate(contentlist):
                        if content['page_idx'] != page:
                            continue

                        # Process text quotes
                        if (true_text_number < textnumber and
                                'text' in content and
                                content_idx not in used_text_layouts and
                                content.get('type') == 'text'):
                            text_quotes.append({
                                'quote_id': f'text{content_idx}',
                                'type': 'text',
                                'text': content['text'],
                                'page_id': content['page_idx'],
                                'layout_id': content_idx
                            })
                            used_text_layouts.add(content_idx)
                            true_text_number += 1
                            new_found = True

                        # Process image quotes
                        if (true_img_number < imagenumber and
                                'img_path' in content and
                                content_idx not in used_img_layouts):

                            path = os.path.basename(content['img_path'])
                            path3 = next((item['path2'] for item in pathdata
                                          if os.path.basename(item['img_path']) == path), None)

                            if path3 and path3 not in used_img_paths:
                                img_quotes.append({
                                    'quote_id': f'image{content_idx}',
                                    'type': content.get('type', 'image'),
                                    'img_path': path3,
                                    'img_description': content.get('img_description', ''),
                                    'page_id': content['page_idx'],
                                    'layout_id': content_idx
                                })
                                used_img_layouts.add(content_idx)
                                used_img_paths.add(path3)
                                true_img_number += 1
                                new_found = True

                        if true_text_number >= textnumber and true_img_number >= imagenumber:
                            break

                    if true_text_number >= textnumber and true_img_number >= imagenumber:
                        break

                if (not new_found and
                        max(candidate_pages) >= max_page and
                        min(candidate_pages) <= min_page):
                    break

                step += 1

            # Check if quota requirements are met
            if true_text_number < textnumber:
                print(f'Unsatisfied: Could not find enough text quotes for question {q_id}')
            if true_img_number < imagenumber:
                print(f'Unsatisfied: Could not find enough image quotes for question {q_id}')

            question['text_quotes'] = text_quotes
            question['img_quotes'] = img_quotes

            # Update processing progress
            total_processed += 1
            if total_processed % 100 == 0:
                print(
                    f"Processed {total_processed}/{total_records} records ({(total_processed / total_records) * 100:.2f}%)")

        except Exception as e:
            print(f"Error processing question {q_id}: {str(e)}")
            total_processed += 1
            continue


    list2=[]
    for data1 in list1:
        data=rename_quotes(data1)

        data["text_quotes"] = sorted(
            data["text_quotes"],
            key=lambda x: int(re.search(r'\d+', x['quote_id']).group()) if re.search(r'\d+', x['quote_id']) else 0
        )

        data["img_quotes"] = sorted(
            data["img_quotes"],
            key=lambda x: int(re.search(r'\d+', x['quote_id']).group()) if re.search(r'\d+', x['quote_id']) else 0
        )

        # Process evidence_modality_type
        if "evidence_modality_type" in data:
            # Remove 'text' if it exists
            if "text" in data["evidence_modality_type"]:
                data["evidence_modality_type"].remove("text")

            # Check if gold_quotes contains textX (text1, text2, ...)
            contains_text = any(quote.startswith("text") for quote in data["gold_quotes"])

            # If gold_quotes has textX, re-add 'text'
            if contains_text:
                data["evidence_modality_type"].append("text")

        # Modify img_path to keep only last two directory levels
        for img in data.get("img_quotes", []):
            if "img_path" in img:
                # Keep only last two levels of path
                path = os.path.basename(img["img_path"])
                img["img_path"] = f'images/{path}'

        # Store processed data
        list2.append(data)

    save_jsonl(list2, quotes_number)
    print(f"Quotes generation complete. Total records processed: {total_processed}")
    print(f'Final quotes output path: {quotes_number}')




if __name__ == '__main__':
    file_path = 'testdata/mi_phone'
    doc_name = os.path.basename(file_path)
    for filename in os.listdir(file_path):
        if filename.endswith('content_list.jsonl'):
            content_list_path = os.path.join(file_path, filename)
            if not os.path.exists(content_list_path):
                print(f'content_list_file {content_list_path} do not exist')
        elif filename.endswith('images'):
            images_path = os.path.join(file_path, filename)
            if not os.path.exists(images_path):
                print(f'images_path_file {images_path} do not exist')
    content_list_data = load_jsonl(content_list_path)
    quotes_initial= "testoutcome/mi_phone_initial_quotes.jsonl"
    quotes_positive = re.sub(r'_initial_quotes.jsonl', '_positive_quotes.jsonl', quotes_initial)
    rename_image_positive(file_path, content_list_data, quotes_initial,quotes_positive)
    image_number=5
    text_number=10
    number=image_number+text_number
    quotes_number=re.sub(r'_initial_quotes.jsonl', f'_quotes{number}.jsonl', quotes_initial)
    addquotes_rename(quotes_positive, file_path, quotes_number, image_number, text_number)
    data=load_jsonl(quotes_number)
    for item in data:
        print(len(item['text_quotes']), len(item['img_quotes']))
