"""
Classify AIP sections by functionality using Gemini API.

This script extracts section titles from SG-AIP_content_list.json and
uses Gemini to classify them into unified functionality classes.
"""

import os
import json
import re
from collections import defaultdict
from google import genai
from google.genai import types


def initialize_gemini_client():
    """Initialize Gemini client with API key"""
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set")
    return genai.Client(api_key=api_key)


def extract_section_titles(content_list_path):
    """
    Extract unique section titles from the AIP content list.
    Focus on AIP section identifiers (e.g., GEN 1.1, ENR 2.3, AD 2.1)
    """
    with open(content_list_path, 'r', encoding='utf-8') as f:
        content_list = json.load(f)

    section_titles = set()
    # Pattern to match AIP section identifiers like "GEN 1.1", "ENR 2.3", "AD 2.1"
    section_pattern = re.compile(r'^(GEN|ENR|AD)\s+\d+(\.\d+)*\s+.+', re.IGNORECASE)

    for item in content_list:
        # Check text field
        if item.get('type') == 'text' and item.get('text_level') == 1:
            text = item.get('text', '').strip()
            if section_pattern.match(text):
                # Clean up the text
                clean_text = re.sub(r'\s+', ' ', text).strip()
                section_titles.add(clean_text)

        # Also check list items
        if item.get('type') == 'list':
            for list_item in item.get('list_items', []):
                if section_pattern.match(list_item.strip()):
                    clean_text = re.sub(r'\s+', ' ', list_item).strip()
                    section_titles.add(clean_text)

    return sorted(section_titles)


def classify_sections_with_gemini(client, section_titles, model="gemini-2.0-flash"):
    """
    Use Gemini to classify section titles into functionality classes.
    """
    # Define the classification prompt
    classification_prompt = """You are an aviation expert. Classify each AIP (Aeronautical Information Publication) section title into exactly ONE of these 6 functionality classes:

1. **Navigation** - Position, routes, distances, waypoints, navaids, charts, airspace structure
2. **Communication** - Frequencies, radio procedures, callsigns, communication services
3. **Aerodrome** - Airport facilities, runways, taxiways, layouts, aerodrome data
4. **Procedures** - Operations, flows, instructions, approach/departure procedures, ATC procedures
5. **Regulatory** - Rules, fees, airspace restrictions, requirements, prohibitions
6. **Administrative** - Amendments, contacts, metadata, publishing info, general information, services

For each section title, respond with a JSON object containing the classification.

Section titles to classify:
"""

    # Add section titles to prompt
    for i, title in enumerate(section_titles, 1):
        classification_prompt += f"\n{i}. {title}"

    classification_prompt += """

Respond with a JSON array where each element has:
- "section": the original section title
- "class": one of ["Navigation", "Communication", "Aerodrome", "Procedures", "Regulatory", "Administrative"]
- "reason": brief explanation for the classification (1 sentence)

Example format:
[
  {"section": "GEN 1.1 DESIGNATED AUTHORITIES", "class": "Administrative", "reason": "Lists government authorities responsible for aviation."},
  {"section": "ENR 1.6 ATC PROCEDURES", "class": "Procedures", "reason": "Describes air traffic control operational procedures."}
]
"""

    try:
        response = client.models.generate_content(
            model=model,
            contents=[classification_prompt],
            config=types.GenerateContentConfig(
                temperature=0.1,  # Low temperature for consistent classification
                max_output_tokens=8192,
                response_mime_type="application/json"
            )
        )

        return json.loads(response.text)

    except Exception as e:
        print(f"Error in Gemini API call: {e}")
        raise


def analyze_classification_results(classifications):
    """
    Analyze and summarize the classification results.
    """
    class_distribution = defaultdict(list)

    for item in classifications:
        class_name = item.get('class', 'Unknown')
        section = item.get('section', '')
        class_distribution[class_name].append(section)

    return dict(class_distribution)


def main():
    # Paths
    content_list_path = "test/SG-AIP/hybrid_auto/SG-AIP_content_list.json"
    output_path = "test/SG-AIP/hybrid_auto/section_classifications.json"

    print("=" * 60)
    print("AIP Section Classification by Functionality")
    print("=" * 60)

    # Step 1: Extract section titles
    print("\n[Step 1] Extracting section titles...")
    section_titles = extract_section_titles(content_list_path)
    print(f"Found {len(section_titles)} unique section titles")

    # Show sample titles
    print("\nSample section titles:")
    for title in section_titles[:10]:
        print(f"  - {title}")
    if len(section_titles) > 10:
        print(f"  ... and {len(section_titles) - 10} more")

    # Step 2: Classify using Gemini
    print("\n[Step 2] Classifying sections with Gemini API...")
    client = initialize_gemini_client()

    # Process in batches if there are many sections
    batch_size = 50
    all_classifications = []

    for i in range(0, len(section_titles), batch_size):
        batch = section_titles[i:i+batch_size]
        print(f"  Processing batch {i//batch_size + 1} ({len(batch)} sections)...")
        classifications = classify_sections_with_gemini(client, batch)
        all_classifications.extend(classifications)

    print(f"Classified {len(all_classifications)} sections")

    # Step 3: Analyze results
    print("\n[Step 3] Analyzing classification results...")
    class_distribution = analyze_classification_results(all_classifications)

    # Print distribution
    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULTS")
    print("=" * 60)

    print("\n--- Distribution Summary ---")
    total = sum(len(sections) for sections in class_distribution.values())
    for class_name in ["Navigation", "Communication", "Aerodrome", "Procedures", "Regulatory", "Administrative"]:
        sections = class_distribution.get(class_name, [])
        percentage = (len(sections) / total * 100) if total > 0 else 0
        print(f"{class_name:15} : {len(sections):3} sections ({percentage:5.1f}%)")

    # Print detailed results
    print("\n--- Detailed Classification ---")
    for class_name in ["Navigation", "Communication", "Aerodrome", "Procedures", "Regulatory", "Administrative"]:
        sections = class_distribution.get(class_name, [])
        if sections:
            print(f"\n[{class_name}] ({len(sections)} sections)")
            for section in sorted(sections):
                print(f"  - {section}")

    # Step 4: Save results
    print(f"\n[Step 4] Saving results to {output_path}...")
    output_data = {
        "total_sections": len(all_classifications),
        "distribution": {k: len(v) for k, v in class_distribution.items()},
        "classifications": all_classifications,
        "sections_by_class": class_distribution
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
