"""
mergetxt.py
-----------
Merges all *_report.txt files from the outputs/ folder
into a single merged_report.txt in the current directory.

Usage:
    python mergetxt.py
"""

import os
from pathlib import Path

INPUT_DIR  = "outputs"
OUTPUT_FILE = "merged_report.txt"

def main():
    txt_files = sorted(Path(INPUT_DIR).glob("*_report.txt"))

    if not txt_files:
        print(f"No *_report.txt files found in {INPUT_DIR}/")
        return

    print(f"Merging {len(txt_files)} file(s) into {OUTPUT_FILE} ...")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for i, path in enumerate(txt_files):
            out.write(f"\n{'#' * 62}\n")
            out.write(f"# FILE {i+1}/{len(txt_files)}: {path.name}\n")
            out.write(f"{'#' * 62}\n\n")
            out.write(path.read_text(encoding="utf-8"))
            out.write("\n")

    print(f"[OK] {OUTPUT_FILE}  ({len(txt_files)} reports merged)")

if __name__ == "__main__":
    main()