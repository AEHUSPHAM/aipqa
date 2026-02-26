#!/usr/bin/env python3
"""
Chunk SG-AIP content hierarchically by sections (GEN, ENR, AD).

This script parses the SG-AIP content list and organizes it into a nested
JSON structure based on section hierarchy:
- Level 0 (Parts): GEN, ENR, AD
- Level 1 (Sections): GEN 0, GEN 1, ENR 0-6, AD 0-3
- Level 2+ (Subsections): GEN 1.1, GEN 1.2, ENR 1.1, etc.
"""

import json
import re
from pathlib import Path
from typing import Any


# Regex pattern to match section headers like "GEN", "GEN 0", "GEN 0.1", "ENR 1.8.2", etc.
# Must start at beginning of text (after stripping)
SECTION_PATTERN = re.compile(r'^(GEN|ENR|AD)(?:\s+(\d+(?:\.\d+)*))?(?:\s|$)')


def parse_section_id(text: str) -> tuple[str | None, str | None, list[int]]:
    """
    Parse a section identifier from text.

    Returns:
        (part, section_id, depth_numbers) or (None, None, []) if not a section header

    Examples:
        "GEN PART 1 – GENERAL" -> ("GEN", "GEN", [])
        "GEN 0 TABLE OF CONTENTS" -> ("GEN", "GEN 0", [0])
        "GEN 0.1 PREFACE" -> ("GEN", "GEN 0.1", [0, 1])
        "ENR 1.8.2 MACH NUMBER" -> ("ENR", "ENR 1.8.2", [1, 8, 2])
    """
    text = text.strip()
    match = SECTION_PATTERN.match(text)
    if not match:
        return None, None, []

    part = match.group(1)  # GEN, ENR, or AD
    numbers_str = match.group(2)  # e.g., "1.8.2" or None

    if numbers_str:
        numbers = [int(n) for n in numbers_str.split('.')]
        section_id = f"{part} {numbers_str}"
    else:
        numbers = []
        section_id = part

    return part, section_id, numbers


def get_section_depth(numbers: list[int]) -> int:
    """
    Get the depth level of a section based on its numbers.

    Examples:
        [] -> 0 (part level: GEN, ENR, AD)
        [0] -> 1 (section level: GEN 0, ENR 1)
        [0, 1] -> 2 (subsection level: GEN 0.1, ENR 1.1)
        [1, 8, 2] -> 3 (sub-subsection: ENR 1.8.2)
    """
    return len(numbers)


def create_section_node(section_id: str, title: str) -> dict[str, Any]:
    """Create a new section node with empty content and subsections."""
    return {
        "title": title,
        "content": [],
        "subsections": {}
    }


def get_parent_section_id(part: str, numbers: list[int]) -> str | None:
    """
    Get the parent section ID for a given section.

    Examples:
        ("GEN", [0]) -> "GEN"
        ("GEN", [0, 1]) -> "GEN 0"
        ("ENR", [1, 8, 2]) -> "ENR 1.8"
    """
    if not numbers:
        return None  # Part level has no parent
    if len(numbers) == 1:
        return part  # Section's parent is the part

    parent_numbers = numbers[:-1]
    return f"{part} {'.'.join(str(n) for n in parent_numbers)}"


def find_or_create_section(tree: dict, part: str, numbers: list[int], title: str) -> dict:
    """
    Find or create a section in the tree, creating parent sections as needed.

    Returns the section node.
    """
    section_id = part if not numbers else f"{part} {'.'.join(str(n) for n in numbers)}"

    # Part level
    if not numbers:
        if part not in tree:
            tree[part] = create_section_node(part, title)
        elif not tree[part]["title"] or tree[part]["title"] == part:
            tree[part]["title"] = title
        return tree[part]

    # Ensure part exists
    if part not in tree:
        tree[part] = create_section_node(part, f"PART - {part}")

    # Navigate/create the path to the section
    current = tree[part]
    for i in range(len(numbers)):
        partial_numbers = numbers[:i+1]
        partial_id = f"{part} {'.'.join(str(n) for n in partial_numbers)}"

        if partial_id not in current["subsections"]:
            # Create placeholder - title will be updated when we encounter the actual header
            current["subsections"][partial_id] = create_section_node(partial_id, partial_id)

        if i == len(numbers) - 1:
            # This is our target section - update title
            if title and (not current["subsections"][partial_id]["title"] or
                         current["subsections"][partial_id]["title"] == partial_id):
                current["subsections"][partial_id]["title"] = title
            return current["subsections"][partial_id]

        current = current["subsections"][partial_id]

    return current


def extract_title(text: str, section_id: str) -> str:
    """Extract the title portion after the section ID."""
    text = text.strip()
    # Remove the section ID prefix to get the title
    match = SECTION_PATTERN.match(text)
    if match:
        remainder = text[match.end():].strip()
        if remainder:
            # Clean up common patterns
            remainder = re.sub(r'^[-–—]\s*', '', remainder)  # Remove leading dashes
            return remainder
        return section_id
    return text


def is_page_reference(text: str) -> bool:
    """
    Check if text is just a page reference like "GEN 0.1-1" or "ENR 1.8-10".
    These are page numbers, not section headers.
    """
    return bool(re.match(r'^(GEN|ENR|AD)\s+\d+(\.\d+)*-\d+\s*$', text.strip()))


def chunk_by_section(input_path: Path, output_path: Path) -> dict[str, Any]:
    """
    Parse the input JSON and create hierarchical chunked output.

    Args:
        input_path: Path to SG-AIP_content_list.json
        output_path: Path for output JSON file

    Returns:
        The hierarchical tree structure
    """
    # Load input data
    with open(input_path, 'r', encoding='utf-8') as f:
        content_list = json.load(f)

    print(f"Loaded {len(content_list)} content items")

    # Build the hierarchical tree
    tree: dict[str, Any] = {}

    # Track current section for adding content
    current_part: str | None = None
    current_section: dict | None = None
    current_section_id: str | None = None

    # Statistics
    stats = {
        "total_items": len(content_list),
        "section_headers_found": 0,
        "items_assigned": 0,
        "items_before_first_section": 0
    }

    for item in content_list:
        # Get text from the item
        text = item.get("text", "")
        if not text and item.get("type") == "list":
            # For list items, we'll add them to current section
            pass

        # Check if this is a section header
        part, section_id, numbers = parse_section_id(text) if text else (None, None, [])

        # Skip page references (like "GEN 0.1-1")
        if text and is_page_reference(text):
            part, section_id, numbers = None, None, []

        if section_id:
            # This is a section header
            stats["section_headers_found"] += 1
            title = extract_title(text, section_id)

            # Find or create the section in the tree
            current_section = find_or_create_section(tree, part, numbers, title)
            current_part = part
            current_section_id = section_id

            # Add the header item itself to the section's content
            current_section["content"].append(item)
            stats["items_assigned"] += 1
        else:
            # This is content - add to current section
            if current_section is not None:
                current_section["content"].append(item)
                stats["items_assigned"] += 1
            else:
                # Content before any section header
                stats["items_before_first_section"] += 1

    # Print statistics
    print(f"\nStatistics:")
    print(f"  Total items: {stats['total_items']}")
    print(f"  Section headers found: {stats['section_headers_found']}")
    print(f"  Items assigned to sections: {stats['items_assigned']}")
    print(f"  Items before first section: {stats['items_before_first_section']}")

    # Print tree summary
    print(f"\nTree structure:")
    for part_name, part_data in tree.items():
        content_count = len(part_data["content"])
        subsection_count = len(part_data["subsections"])
        print(f"  {part_name}: {content_count} content items, {subsection_count} subsections")

        # Count total items in this part recursively
        def count_items(node):
            total = len(node["content"])
            for sub in node["subsections"].values():
                total += count_items(sub)
            return total

        total = count_items(part_data)
        print(f"    (total including nested: {total} items)")

    # Write output
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(tree, f, indent=2, ensure_ascii=False)

    print(f"\nOutput written to: {output_path}")

    return tree


def print_tree_structure(tree: dict, max_depth: int = 3) -> None:
    """Print a visual representation of the tree structure."""
    def print_node(node: dict, section_id: str, indent: int = 0):
        if indent > max_depth:
            return
        prefix = "  " * indent
        content_count = len(node["content"])
        subsection_count = len(node["subsections"])
        title_preview = node["title"][:50] + "..." if len(node["title"]) > 50 else node["title"]
        print(f"{prefix}{section_id}: \"{title_preview}\" ({content_count} items)")

        for sub_id, sub_node in sorted(node["subsections"].items()):
            print_node(sub_node, sub_id, indent + 1)

    print("\nDetailed tree structure (max depth {}):\n".format(max_depth))
    for part_id, part_node in sorted(tree.items()):
        print_node(part_node, part_id)


def main():
    # Define paths
    script_dir = Path(__file__).parent
    input_path = script_dir / "SG-AIP_content_list.json"
    output_path = script_dir / "SG-AIP_chunked_by_section.json"

    # Check input exists
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return 1

    # Process
    tree = chunk_by_section(input_path, output_path)

    # Print detailed structure
    print_tree_structure(tree, max_depth=2)

    # Verify all three main parts exist
    expected_parts = ["GEN", "ENR", "AD"]
    missing_parts = [p for p in expected_parts if p not in tree]
    if missing_parts:
        print(f"\nWarning: Missing expected parts: {missing_parts}")
        return 1
    else:
        print(f"\nVerification: All {len(expected_parts)} main parts present (GEN, ENR, AD)")

    return 0


if __name__ == "__main__":
    exit(main())
