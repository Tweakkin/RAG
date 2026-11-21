from src.ingestion import ingest_path
from src.chunking import convert_py_to_chunks, convert_to_chunks
from src.retrieval import retrieve
from src.tf_idf import prepare_chunks
import hashlib
import json
from pathlib import Path


def load_index(
    cache_path: Path,
) -> tuple[list[dict[str, str | int]], list[dict[str, int]], dict[str, float]]:
    """Load the saved chunks and their retrieval statistics."""
    with cache_path.open("r", encoding="utf-8") as file:
        index = json.load(file)
    all_chunks = index["chunks"]
    chunks_tf = index["chunks_tf"]
    idf = index["idf"]
    return all_chunks, chunks_tf, idf


def main() -> int:
    """Load or build the index and retrieve matches for a question."""
    # Stop here if ingestion fails; later steps need valid file contents.
    try:
        files = ingest_path("data/raw/vllm-0.10.1")
    except Exception:
        return 1

    if files is None:
        return 1

    if not files:
        return 0

    # Store one current content hash under each file's path.
    file_hashes: dict[str, str] = {}
    for file_path, text in files.items():
        # Convert the file's text into the bytes SHA-256 expects.
        contents_bytes = text.encode("utf-8")

        # Calculate a hash object from those bytes.
        hash_object = hashlib.sha256(contents_bytes)

        # Get a hash string that can be saved in JSON and compared later.
        file_hashes[file_path] = hash_object.hexdigest()

    # Load the saved index if it already exists.
    cache_path = Path("data/processed/index.json")
    if cache_path.exists():
        try:
            all_chunks, chunks_tf, idf = load_index(cache_path)
        except Exception:
            return 1
    else:
        # Stop if chunking fails instead of using an undefined all_chunks.
        try:
            all_chunks = convert_py_to_chunks(files) + convert_to_chunks(files)
        except Exception:
            return 1

        if not all_chunks:
            return 0

        # Prepare corpus statistics once so later questions can reuse them.
        try:
            chunks_tf, idf = prepare_chunks(all_chunks)
            # Create the output folder if it doesn't exist.
            Path("data/processed").mkdir(parents=True, exist_ok=True)

            # Collect everything needed to search later.
            index = {
                # Save hashes of the same files used to build these chunks.
                "file_hashes": file_hashes,
                "chunks": all_chunks,
                "chunks_tf": chunks_tf,
                "idf": idf,
            }

            # Save it to a JSON file.
            with open("data/processed/index.json", "w", encoding="utf-8") as file:
                json.dump(index, file, indent=2)
        except Exception:
            return 1

    question = (
        "What command can be used to evaluate the accuracy of a quantized "
        "model using lm_eval with vLLM?"
    )
    try:
        top_chunks = retrieve(question, all_chunks, chunks_tf, idf, k=5)
    except Exception:
        return 1

    print(top_chunks)
    context = "\n\n".join(chunk["text"] for chunk in top_chunks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
