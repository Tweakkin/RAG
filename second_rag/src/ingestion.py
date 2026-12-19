import os
from typing import Dict

from tqdm import tqdm

# Walk through folders, reads files (.py, .md, .txt)
# And returns their paths and original content
# Skip unreadable files


def ingest_path(path: str) -> Dict[str, str] | None:
    """Walk through Folders, read files, returns their paths
       and their original content.
        {
            "data/raw/example.py": "def hello():\n    print('hello')",
            "data/raw/guide.md": "How to configure the server...",
        }
    """
    try:
        if not os.path.isdir(path):
            return None
        files_saved: Dict[str, str] = {}
        for curr_folder, sub_folders, filenames in tqdm(
            os.walk(path), desc="Reading corpus", unit="folder"
        ):
            for filename in filenames:
                try:
                    if filename.endswith((".txt", ".py", ".md")):
                        file_path = os.path.join(curr_folder, filename)
                        file_path = file_path.replace("\\", "/")
                        with open(
                            file_path, "r", encoding="utf-8", newline=""
                        ) as f:
                            content = f.read()
                        files_saved[file_path] = content
                except (OSError, UnicodeDecodeError):
                    continue
    except Exception:
        return None

    return files_saved
