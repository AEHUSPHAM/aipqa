import json
import re
import random
import os
from pipline_tools import load_jsonl, save_jsonl
from collections import Counter
def extract_figure_numbers(answer_interleaved):
    """
    Extract figure numbers from answer_interleaved using regex.

    :param answer_interleaved: Text containing figure references
    :return: List of extracted figure numbers
    """
    pattern = r"!\[.*?\]\((figure\d+)\)"  # Match patterns like ![title](figure1)
    figures = re.findall(pattern, answer_interleaved)
    return figures

def select_change_format(content_list_data,initial_jsonl,select_jsonl):

    data=load_jsonl(initial_jsonl)
    number1=len(data)

    output_list=[]
    # After filtering, perform conversion filtering here:
    # 1. Detect items without inserted images
    # 2. Detect items where inserted images cannot be found
    data1=[]

    for item in data:
        figure_list = []
        for key,value in item['interleaved_answer'].items():
            if key.startswith('text'):
                text=value
            if key.startswith('figure'):
                figures=value
        figures_citing=extract_figure_numbers(text)
        for key,value in figures.items():
            if key.startswith('figure'):
                figure_list.append(key)
        missing_figs = [fig for fig in figures_citing if fig not in figure_list]
        if len(figures_citing) > 0 and not missing_figs:
            data1.append(item)

    data=data1
    number2=len(data)
    # Iterate through data and process each question
    number=0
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
    print(f'Removed {number1-number2} items, {number2} items remain after filtering, saved to {select_jsonl}')


def compare_answers(interleaved_answers, input_long_answer):
    """
    Compare similarity between interleaved_answers and input_long_answer.
    1. Remove annotations (like [5] or [n]) from interleaved_answers.
    2. Calculate word difference between the two texts.

    :param interleaved_answers: Answer string with annotations.
    :param input_long_answer: Standard answer string.
    :return: Dictionary containing similarity statistics.
    """
    # Remove annotations (like [5] or [n])
    cleaned_interleaved = re.sub(r'\[\d+\]', '', interleaved_answers).strip()

    # Split text by words
    interleaved_words = cleaned_interleaved.split()
    long_answer_words = input_long_answer.split()

    # Calculate total word count
    total_words = len(set(long_answer_words + interleaved_words))

    # Calculate word difference
    interleaved_counter = Counter(interleaved_words)
    long_answer_counter = Counter(long_answer_words)

    # Calculate difference statistics
    diff_words = set(interleaved_counter.keys()).symmetric_difference(set(long_answer_counter.keys()))
    diff_count = sum(abs(interleaved_counter[word] - long_answer_counter[word]) for word in diff_words)

    # Calculate match ratio
    matched_words = total_words - len(diff_words)
    similarity_ratio = matched_words / total_words

    # Output result
    result = {
        "cleaned_interleaved": cleaned_interleaved,
        "total_words": total_words,
        "different_word_count": len(diff_words),
        "similarity_ratio": similarity_ratio,
        "differing_words": list(diff_words)
    }

    return result




def check_evidence_in_interleaved(data):
    """
    Check if all evidence_indices annotations are fully inserted in interleaved_answers.

    :param interleaved_answers: Answer string with annotations containing "evidence[n]".
    :param evidence_indices: List of evidence annotation indices.
    :return: Dictionary indicating whether each evidence annotation appears in interleaved_answers.
    """

    interleaved_answers=data['interleaved_answers']
    evidence_indices=data['evidence_indices']
    evidence_check = []
    q_id=data['question_id']
    for index in evidence_indices:

        pattern = rf'\[({index})\]'  # \[ and \] match square brackets

        matches = re.findall(pattern, interleaved_answers)
        if len(matches) > 0:
            continue

        else:
            evidence_check.append({'q_id':q_id,'indices':index})

    return evidence_check


def clean_select_evidence(select_jsonl,file_path,evidence_jsonl,quotes_initial,ratio):
    evidence_data=load_jsonl(evidence_jsonl)
    quotes=[]
    select_data=load_jsonl(select_jsonl)
    totalnum =len(select_data)
    unsimilar_num=0
    unciting_num=0
    num=0
    for question, data in zip(select_data, evidence_data):
        result = compare_answers(data['interleaved_answers'], data['input_long_answer'])
        if result['similarity_ratio'] < ratio:
            unsimilar_num += 1
            continue
        uncited_list = check_evidence_in_interleaved(data)
        if uncited_list:
            unciting_num += 1
            continue
        figure = {}
        screenshots = []
        doc_name = question['doc_name']

        for key, value in question['answer_interleaved'].items():
            if key.startswith('figure'):
                figure[key] = value

        for page in question['page_idx']:
            pagepath = f'{file_path}/screenshots/page_{page}.png'
            if not os.path.exists(pagepath):
                print(f'{pagepath} does not exist')
            else:
                screenshots.append(pagepath)

        # Add text/image evidence type field
        if data.get('need_text') is True:
            data['evidence_modality_type'] = ['text', 'figure']
        else:
            data['evidence_modality_type'] = ['figure']

        quotes.append({
            'q_id': num,
            'doc_name': doc_name,
            'evidence_modality_type': data['evidence_modality_type'],
            'question_type': question['q_type'],
            'page_idx': question['page_idx'],
            'question': question['question'],
            'answer_short': question['answer_short'],
            'need_text': data['need_text'],
            'evidence_indices': data['evidence_indices'],
            'answer_interleaved': data['interleaved_answers'],
            'screenshots_path': screenshots,
            'figure': figure,
            'text': data['input_text'],
        })
        num += 1

    final_num = num
    delete_num = totalnum - final_num
    save_jsonl(quotes, quotes_initial)

    print(f'After filtering: {unsimilar_num} items with low similarity, {unciting_num} items with incomplete citations, '
          f'{delete_num} items removed, {final_num} items saved. initial_quotes generated at {quotes_initial}')



if __name__ == '__main__':
    file_path='testdata/mi_phone'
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
    initial_jsonl = 'testoutcome/mi_phone_initial.jsonl'
    select_jsonl = re.sub(r'_initial\.jsonl$', '_select.jsonl', initial_jsonl)
    select_change_format(content_list_data, initial_jsonl, select_jsonl)
    evidence_jsonl = re.sub(r'_initial\.jsonl$', '_evidence.jsonl', initial_jsonl)
    quotes_initial = re.sub(r'_initial.jsonl', '_initial_quotes.jsonl', initial_jsonl)
    clean_select_evidence(select_jsonl, file_path, evidence_jsonl, quotes_initial,0.9)
