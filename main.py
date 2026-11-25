from src.ingestion import ingest_path
from src.chunking import convert_py_to_chunks, convert_to_chunks
from src.retrieval import retrieve
from src.tf_idf import prepare_chunks
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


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


def index(max_chunk_size: int = 2000) -> None:
    """Build and save the index for the files under data/raw/."""
    if type(max_chunk_size) is not int or not 1 <= max_chunk_size <= 2000:
        raise SystemExit("--max_chunk_size must be an integer between 1 and 2000")

    files = ingest_path("data/raw/")
    if not files:
        raise SystemExit("No readable source files found under data/raw/")

    # Pass the selected size to both chunkers before computing TF-IDF.
    all_chunks = convert_py_to_chunks(files, max_chunk_size=max_chunk_size)
    all_chunks += convert_to_chunks(files, max_chunk_size=max_chunk_size)
    if not all_chunks:
        raise SystemExit("No chunks were produced from data/raw/")
    chunks_tf, idf = prepare_chunks(all_chunks)

    # Store one current content hash under each file's path.
    file_hashes: dict[str, str] = {}
    for file_path, text in files.items():
        # Convert the file's text into the bytes SHA-256 expects.
        contents_bytes = text.encode("utf-8")

        # Calculate a hash object from those bytes.
        hash_object = hashlib.sha256(contents_bytes)

        # Get a hash string that can be saved in JSON and compared later.
        file_hashes[file_path] = hash_object.hexdigest()

    index_data = {
        "file_hashes": file_hashes,
        "chunks": all_chunks,
        "chunks_tf": chunks_tf,
        "idf": idf,
    }

    # Keep the default filename and save custom sizes separately.
    cache_name = "index.json" if max_chunk_size == 2000 else f"index_{max_chunk_size}.json"
    cache_path = Path("data/processed") / cache_name
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Replace the previous index after the complete JSON has been written.
        with TemporaryDirectory(dir=cache_path.parent) as temporary_directory:
            temporary_path = Path(temporary_directory) / cache_name
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(index_data, file, indent=2)
            temporary_path.replace(cache_path)
    except OSError as error:
        raise SystemExit(f"Could not save the index: {error}") from error
    print(f"Index saved to {cache_path}")


def search(
    query: str = "",
    k: int = 5,
    index_path: str = "data/processed/index.json",
) -> list[dict[str, str | int]]:
    """Return up to k ranked source locations for one query."""
    if not isinstance(query, str) or not query.strip():
        print('Usage: uv run python -m src search "your question" [--k 5]')
        return []

    if type(k) is not int or k <= 0:
        raise SystemExit("--k must be a positive integer")

    try:
        chunks, chunks_tf, idf = load_index(Path(index_path))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Could not load index: {error}") from error

    matches = retrieve(query, chunks, chunks_tf, idf, k=k)
    if not matches:
        print("No matching passages found.")
    return _source_locations(matches)


def _source_locations(
    matches: list[dict[str, str | int]],
) -> list[dict[str, str | int]]:
    return [
        {
            "file_path": chunk["file_path"],
            "first_character_index": chunk["first_character_index"],
            "last_character_index": chunk["last_character_index"],
        }
        for chunk in matches
    ]


def build_context(sources) -> str:
    """Combine the passages at the given source locations in ranked order."""
    passages = []

    for source in sources:
        file_path = source["file_path"]
        start = source["first_character_index"]
        end = source["last_character_index"]

        with open(file_path, encoding="utf-8", newline="") as file:
            file_text = file.read()

        passage = file_text[start:end]
        passages.append(f"Source: {file_path}\n{passage}")

    return "\n\n".join(passages)


def build_prompt(question: str, context: str) -> str:
    """Combine answer instructions, retrieved passages, and the question."""
    return (
        "Answer using only the passages below. "
        "If they don't contain enough information, say so.\n\n"
        f"Passages:\n{context}\n\n"
        f"Question:\n{question}"
    )


def search_dataset(
    dataset_path: str = "",
    save_directory: str = "",
    k: int = 5,
    index_path: str = "data/processed/index.json",
) -> None:
    """Search each question in a dataset and save the ranked source locations."""
    if any(not isinstance(path, str) or not path.strip() for path in (dataset_path, save_directory)):
        print(
            "Usage: uv run python -m src search_dataset "
            "--dataset_path questions.json --save_directory results/ [--k 5]"
        )
        return

    if type(k) is not int or k <= 0:
        raise SystemExit("--k must be a positive integer")

    try:
        input_path = Path(dataset_path)
        saved_index_path = Path(index_path)
        output_path = Path(save_directory) / input_path.name
        if output_path.resolve() in (input_path.resolve(), saved_index_path.resolve()):
            raise ValueError("Choose an output folder that preserves the dataset and index.")

        with input_path.open(encoding="utf-8") as file:
            questions = json.load(file)["rag_questions"]
        if not isinstance(questions, list):
            raise ValueError("rag_questions must be a list.")

        # Load the index once for the entire dataset.
        chunks, chunks_tf, idf = load_index(saved_index_path)
        results = []
        for item in questions:
            question_id = item["question_id"]
            question = item["question"]
            if not isinstance(question, str):
                raise ValueError("Each question must be a string.")
            matches = retrieve(question, chunks, chunks_tf, idf, k=k) if question.strip() else []
            results.append({
                "question_id": question_id,
                "question": question,
                "retrieved_sources": _source_locations(matches),
            })

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_path.parent) as temporary_directory:
            temporary_path = Path(temporary_directory) / output_path.name
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump({"search_results": results, "k": k}, file, indent=2)
            temporary_path.replace(output_path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Dataset search failed: {error}") from error
    print(f"Search results saved to {output_path}")
