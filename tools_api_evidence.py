
import os
import json
import time
import signal
from functools import wraps
from contextlib import contextmanager
from google import genai
from google.genai import types
from string import Template
from datetime import datetime
from pipline_tools import load_jsonl, get_text_evidence, convert_list_to_string
from tqdm import tqdm
from collections import Counter


def initialize_gemini_client():
    """Initialize Gemini client with API key"""
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set")
    return genai.Client(api_key=api_key)


class TimeoutException(Exception):
    pass


class ErrorLogger:
    def __init__(self, output_folder):
        """Initialize error logger with output folder path"""
        self.log_file = os.path.join(output_folder, f"error_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        self.ensure_log_file()

    def ensure_log_file(self):
        """Ensure the log file directory exists"""
        log_dir = os.path.dirname(self.log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        # Create file and write header if it doesn't exist
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w', encoding='utf-8') as f:
                f.write(f"Error Log Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 80 + "\n\n")

    def log_error(self, doc_name: str, question_id: str, error_type: str, message: str, attempt: int = None):
        """Log an error with timestamp and details"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        attempt_info = f" (Attempt {attempt})" if attempt is not None else ""

        error_message = (
            f"Time: {timestamp}\n"
            f"Document: {doc_name}\n"
            f"Question ID: {question_id}\n"
            f"Error Type: {error_type}\n"
            f"Message: {message}{attempt_info}\n"
            f"{'-' * 80}\n\n"
        )

        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(error_message)

    def log_warning(self, doc_name: str, question_id: str, message: str):
        """Log a warning with timestamp and details"""
        self.log_error(doc_name, question_id, "WARNING", message)


@contextmanager
def timeout_handler(seconds):
    """Context manager for handling timeouts using signal"""

    def _handle_timeout(signum, frame):
        raise TimeoutException("Processing timed out")

    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.alarm(seconds)

    try:
        yield
    finally:
        signal.alarm(0)


def with_timeout(timeout_seconds):
    """Decorator to add timeout functionality to any function"""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                with timeout_handler(timeout_seconds):
                    result = func(*args, **kwargs)
                if time.time() - start_time > timeout_seconds:
                    raise TimeoutException("Function execution exceeded timeout")
                return result
            except TimeoutException:
                raise

        return wrapper

    return decorator


def call_gemini_api(client, system_prompt, question, short_answer, long_answer, text_passages, temperature, model="gemini-flash-lite-latest"):
    """
    Call Gemini API for text evidence selection.

    :param client: Gemini client
    :param system_prompt: Template for system prompt
    :param question: Input question
    :param short_answer: Short answer
    :param long_answer: Long answer
    :param text_passages: Text passages in string format
    :param temperature: Model temperature
    :param model: Model name
    :return: API response
    """

    try:
        # Create prompt using template
        prompt = system_prompt.substitute(
            query=question,
            short_answer=short_answer,
            long_answer=long_answer,
            text_passages=text_passages
        )

        response = client.models.generate_content(
            model=model,
            contents=[prompt],
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=1500,
                response_mime_type="application/json"
            )
        )

        return json.loads(response.text)

    except Exception as e:
        print(f"Error in API call: {e}")
        raise


def process_evidence_retry(doc_data, prompt_template_path, select_jsonl,
                           content_list_data, temperature,
                           timeout, max_retries, max_limit, error_logger):
    """Process with retry mechanism and strict timeout control."""
    retries = 0
    success = False

    @with_timeout(timeout)
    def process_with_timeout():
        # Get text evidence
        text_list = get_text_evidence(
            qid=doc_data['q_id'],
            select_jsonl=select_jsonl,
            content_list_data=content_list_data,
            max_limit=max_limit
        )
        if not text_list:
            enhanced_response = {
                "question_id": doc_data['q_id'],
                "need_text": False,
                "evidence_indices": [],
                "interleaved_answers": doc_data['answer_interleaved']['text'],
                "page_id": doc_data['page_idx'],
                "input_question": doc_data['question'],
                "input_short_answer": doc_data['answer_short'],
                "input_long_answer": doc_data['answer_interleaved']['text'],
                "input_text": text_list
            }
            return enhanced_response

        # Initialize Gemini client and load system prompt template
        client = initialize_gemini_client()
        text_passages = convert_list_to_string(text_list)
        with open(prompt_template_path, "r", encoding="utf-8") as f:
            sys_template = Template(f.read())

        # Call API and get result
        result = call_gemini_api(
            client=client,
            system_prompt=sys_template,
            question=doc_data['question'],
            short_answer=doc_data['answer_short'],
            long_answer=doc_data['answer_interleaved']['text'],
            text_passages=text_passages,
            temperature=temperature
        )
        enhanced_response = {
            "question_id": doc_data['q_id'],
            "need_text": result.get("need_text", False),
            "evidence_indices": result.get("evidence_indices", []),
            "interleaved_answers": result.get("long_answer"),
            "page_id": doc_data['page_idx'],
            "input_question": doc_data['question'],
            "input_short_answer": doc_data['answer_short'],
            "input_long_answer": doc_data['answer_interleaved']['text'],
            "input_text": text_list
        }

        return enhanced_response

    while retries < max_retries and not success:
        try:
            print(f"\n>>> Processing document {doc_data['doc_name']}, question {doc_data['q_id']} "
                  f"(Attempt {retries + 1}/{max_retries})")
            start_time = time.time()
            enhanced_answer = process_with_timeout()
            elapsed_time = time.time() - start_time
            if elapsed_time > timeout:
                raise TimeoutError(f"Processing timed out after {elapsed_time} seconds")
            print(f"Successfully processed question {doc_data['q_id']} for document {doc_data['doc_name']} in {elapsed_time:.2f} seconds")
            success = True
            return enhanced_answer

        except TimeoutError as te:
            retries += 1
            error_logger.log_error(
                doc_data['doc_name'],
                doc_data['q_id'],
                "TIMEOUT",
                f"Processing timed out after {timeout} seconds",
                retries
            )
            print(f"Timeout occurred after {timeout} seconds. Attempt {retries}/{max_retries}")
            time.sleep(1)
        except Exception as e:
            retries += 1
            error_logger.log_error(
                doc_data['doc_name'],
                doc_data['q_id'],
                "ERROR",
                str(e),
                retries
            )
            print(f"Error during processing: {e}. Attempt {retries}/{max_retries}")
            time.sleep(1)

    if not success:
        error_logger.log_error(
            doc_data['doc_name'],
            doc_data['q_id'],
            "FAILED",
            f"Failed to process after {max_retries} attempts",
            max_retries
        )
        print(f"Failed to process document {doc_data['doc_name']}, question {doc_data['q_id']} after {max_retries} attempts")
        return False


def whole_process_evidence(select_jsonl, prompt_template_path, content_list_data, evidence_jsonl, temperature, timeout, max_retries, maxlimit):

    evidence_dir = os.path.dirname(evidence_jsonl)
    if evidence_dir:
        os.makedirs(evidence_dir, exist_ok=True)
    error_logger = ErrorLogger('error_logger')

    stats = {'total': 0, 'successful': 0, 'failed': 0}

    print("\n=== Starting evidence selection ===")
    start_total_time = time.time()

    # Count total lines for progress bar
    with open(select_jsonl, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for line in f)

    # Open output file in append mode
    with open(select_jsonl, 'r', encoding='utf-8') as f, open(evidence_jsonl, 'a', encoding='utf-8') as outfile:
        for line in tqdm(f, desc="Processing documents", total=total_lines):
            doc_data = json.loads(line.strip())
            stats['total'] += 1

            output = process_evidence_retry(
                doc_data,
                prompt_template_path,
                select_jsonl,
                content_list_data,
                temperature,
                timeout,
                max_retries,
                maxlimit,
                error_logger
            )
            if output:
                stats['successful'] += 1
                outfile.write(json.dumps(output, ensure_ascii=False) + "\n")
            else:
                stats['failed'] += 1

    total_time = time.time() - start_total_time

    # Print processing statistics
    print("\n=== Evidence Selection Summary ===")
    print(f"Total documents processed: {stats['total']}")
    print(f"Successfully processed: {stats['successful']}")
    print(f"Failed to process: {stats['failed']}")
    success_rate = (stats['successful'] / stats['total'] * 100) if stats['total'] > 0 else 0
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Total processing time: {total_time:.2f} seconds")
    print(f"Error log saved to: {error_logger.log_file}")
    print("===========================\n")

    return stats


if __name__ == "__main__":
    file_path = 'testdata/2020.acl-main.45'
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
    select_jsonl = "testoutcome/2020.acl-main.45_select.jsonl"
    evidence_jsonl = "testoutcome/2020.acl-main.45_evidence.jsonl"
    doc_data = load_jsonl(select_jsonl)[0]
    prompt_template_path = "prompt_bank/prompt_evidence_text_citing.txt"
    temperature = 0.7
    timeout = 40
    max_retries = 3
    maxlimit = 8

    whole_process_evidence(select_jsonl, prompt_template_path, content_list_data, evidence_jsonl, temperature, timeout, max_retries, maxlimit)
