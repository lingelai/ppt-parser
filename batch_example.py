"""Folder batch processing:  python batch_example.py /path/to/folder"""
import sys

from config import Config
from parser import PPTParser

result = PPTParser(Config(output_dir="processed")).parse_folder(sys.argv[1] if len(sys.argv) > 1 else "input_pptx")
for rec in result["records"]:
    print(rec["source_file"], rec["slide_number"], rec["content_type"], len(rec["content"]))
