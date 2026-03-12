"""
mergetxt_abyss.py
-----------------
Merges all *_report.txt files from the outputs_abyss/ folder
into a single merged_report_abyss.txt in the current directory.

Usage:
    python mergetxt_abyss.py

    # Custom input/output:
    python mergetxt_abyss.py --input-dir my_reports/ --output merged_report_abyss.txt
"""

import os
import sys
from pathlib import Path

INPUT_DIR   = "outputs_abyss"
OUTPUT_FILE = "merged_report_abyss.txt"


def parse_args(raw_args):
    input_dir   = INPUT_DIR
    output_file = OUTPUT_FILE

    i = 0
    while i < len(raw_args):
        if raw_args[i] == "--input-dir":
            input_dir = raw_args[i + 1]; i += 2
        elif raw_args[i] == "--output":
            output_file = raw_args[i + 1]; i += 2
        else:
            i += 1

    return input_dir, output_file


def main():
    input_dir, output_file = parse_args(sys.argv[1:])

    txt_files = sorted(Path(input_dir).glob("*_report.txt"))

    if not txt_files:
        print(f"No *_report.txt files found in '{input_dir}/'")
        return

    print(f"Merging {len(txt_files)} file(s) into '{output_file}' ...")

    with open(output_file, "w", encoding="utf-8") as out:
        for i, path in enumerate(txt_files):
            out.write(f"\n{'#' * 70}\n")
            out.write(f"# FILE {i+1}/{len(txt_files)}: {path.name}\n")
            out.write(f"{'#' * 70}\n\n")
            out.write(path.read_text(encoding="utf-8"))
            out.write("\n")

    total_size = Path(output_file).stat().st_size
    print(f"[OK] {output_file}  ({len(txt_files)} reports merged, {total_size:,} bytes)")


if __name__ == "__main__":
    main()