from src.ingestion import ingest_path
from src.chunking import convert_py_to_chunks, convert_to_chunks
from src.retrieval import retrieve
from src.tf_idf import prepare_chunks
from src.generation import (
    MODEL_NAME, load_model, tokenize_prompt, generate_answer,
)
from src.models import (
    MinimalSource, UnansweredQuestion, RagDataset, MinimalSearchResults,
    MinimalAnswer, StudentSearchResults, StudentSearchResultsAndAnswer,
)
from src.evaluation import evaluate_results
import hashlib
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm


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


def _save_json(path: Path, data: dict[str, Any]) -> None:
    """Write index data or validated model output as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def index(
    max_chunk_size: int = 2000,
    raw_path: str = "data/raw/",
    save_directory: str = "data/processed",
) -> None:
    """Build and save the index for the files under data/raw/."""
    if type(max_chunk_size) is not int or not 1 <= max_chunk_size <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000.")

    files = ingest_path(raw_path)
    if not files:
        raise ValueError(f"No readable source files found under {raw_path}")

    # Pass the selected size to both chunkers before computing TF-IDF.
    all_chunks = convert_py_to_chunks(files, max_chunk_size=max_chunk_size)
    all_chunks += convert_to_chunks(files, max_chunk_size=max_chunk_size)
    if not all_chunks:
        raise ValueError("No chunks were produced from the corpus.")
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
    cache_name = ("index.json" if max_chunk_size == 2000
                  else f"index_{max_chunk_size}.json")
    cache_path = Path(save_directory) / cache_name
    if cache_path.resolve().is_relative_to(Path(raw_path).resolve()):
        raise ValueError("Save the index outside the raw corpus.")
    _save_json(cache_path, index_data)
    print(f"Index saved to {cache_path}")


def search(
    query: str = "",
    k: int = 5,
    index_path: str = "data/processed/index.json",
    save_directory: str = "data/output/search_results/single",
) -> list[dict[str, Any]]:
    """Return up to k ranked sources and save the required search JSON."""
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer.")
    question = UnansweredQuestion(question=query)
    matches: list[dict[str, str | int]] = []
    if query.strip() and k:
        chunks, chunks_tf, idf = load_index(Path(index_path))
        matches = retrieve(query, chunks, chunks_tf, idf, k=k)
    sources = _source_locations(matches)
    result = MinimalSearchResults(
        question_id=question.question_id, question=query,
        retrieved_sources=sources,
    )
    output = StudentSearchResults(search_results=[result], k=k)
    path = Path(save_directory) / "search.json"
    if path.resolve() == Path(index_path).resolve():
        raise ValueError("The output must not overwrite the index.")
    _save_json(path, output.model_dump())
    if not matches:
        print("No matching passages found.")
    return [source.model_dump() for source in sources]


def _source_locations(
    matches: list[dict[str, str | int]],
) -> list[MinimalSource]:
    """Validate the source locations using the subject's source model."""
    return [MinimalSource.model_validate(chunk) for chunk in matches]


def build_context(sources: list[MinimalSource]) -> str:
    """Combine the passages at the given source locations in ranked order."""
    passages: list[str] = []

    for source in sources:
        file_path = source.file_path
        start = source.first_character_index
        end = source.last_character_index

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
    """Search each question and save validated ranked source locations."""
    if not dataset_path.strip() or not save_directory.strip():
        raise ValueError("dataset_path and save_directory are required.")
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer.")

    input_path = Path(dataset_path)
    saved_index_path = Path(index_path)
    output_path = Path(save_directory) / input_path.name
    if output_path.resolve() in (
        input_path.resolve(), saved_index_path.resolve()
    ):
        raise ValueError("Choose an output folder that preserves input files.")

    questions = RagDataset.model_validate_json(
        input_path.read_text(encoding="utf-8")
    ).rag_questions

    # Load the index once for the entire dataset.
    chunks, chunks_tf, idf = (load_index(saved_index_path)
                              if questions and k else ([], [], {}))
    results: list[MinimalSearchResults] = []
    for item in tqdm(questions, desc="Searching", unit="question"):
        question_id = item.question_id
        question = item.question
        matches = (retrieve(question, chunks, chunks_tf, idf, k=k)
                   if question.strip() and k else [])
        results.append(MinimalSearchResults(
            question_id=question_id,
            question=question,
            retrieved_sources=_source_locations(matches),
        ))

    output = StudentSearchResults(search_results=results, k=k)
    _save_json(output_path, output.model_dump())
    print(f"Search results saved to {output_path}")


def _answer_question(
    question: str, sources: list[MinimalSource], tokenizer: Any, model: Any,
) -> str:
    """Use your context, prompt and generation functions for one answer."""
    if not sources or not question.strip():
        return "The retrieved sources do not contain enough information."
    context = build_context(sources)
    inputs = tokenize_prompt(tokenizer, build_prompt(question, context))
    # Reserve the 200 new tokens requested by your generate_answer function.
    input_budget = int(model.config.max_position_embeddings) - 200
    while inputs["input_ids"].shape[1] > input_budget:
        if not context:
            raise ValueError("Question exceeds the model's token budget.")
        context = context[:len(context) // 2]
        inputs = tokenize_prompt(tokenizer, build_prompt(question, context))
    generated_ids = generate_answer(model, inputs)
    return str(tokenizer.decode(generated_ids, skip_special_tokens=True))


def answer(
    query: str = "", k: int = 5,
    index_path: str = "data/processed/index.json",
    save_directory: str = "data/output/search_results_and_answer/single",
    model_name: str = MODEL_NAME,
) -> str:
    """Retrieve sources and save an answer with the required answer model."""
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer.")
    question = UnansweredQuestion(question=query)
    sources: list[MinimalSource] = []
    if query.strip() and k:
        chunks, chunks_tf, idf = load_index(Path(index_path))
        sources = _source_locations(retrieve(query, chunks, chunks_tf, idf, k))
    tokenizer, model = load_model(model_name) if sources else (None, None)
    text = _answer_question(query, sources, tokenizer, model)
    result = MinimalAnswer(
        question_id=question.question_id, question=query,
        retrieved_sources=sources, answer=text,
    )
    output = StudentSearchResultsAndAnswer(search_results=[result], k=k)
    path = Path(save_directory) / "answer.json"
    if path.resolve() == Path(index_path).resolve():
        raise ValueError("The output must not overwrite the index.")
    _save_json(path, output.model_dump())
    return text


def answer_dataset(
    student_search_results_path: str = "", save_directory: str = "",
    model_name: str = MODEL_NAME,
) -> None:
    """Generate answers from saved searches using one loaded model."""
    if not student_search_results_path.strip() or not save_directory.strip():
        raise ValueError("Search results and save_directory are required.")
    input_path = Path(student_search_results_path)
    output_path = Path(save_directory) / input_path.name
    if output_path.resolve() == input_path.resolve():
        raise ValueError("The output must not overwrite the search results.")
    searches = StudentSearchResults.model_validate_json(
        input_path.read_text(encoding="utf-8")
    )
    tokenizer, model = None, None
    answers: list[MinimalAnswer] = []
    for result in tqdm(searches.search_results, desc="Answering"):
        if (model is None and result.retrieved_sources
                and result.question.strip()):
            tokenizer, model = load_model(model_name)
        text = _answer_question(
            result.question, result.retrieved_sources, tokenizer, model
        )
        answers.append(MinimalAnswer(**result.model_dump(), answer=text))
    output = StudentSearchResultsAndAnswer(
        search_results=answers, k=searches.k
    )
    _save_json(output_path, output.model_dump())
    print(f"Answers saved to {output_path}")


def evaluate(
    student_search_results_path: str = "", dataset_path: str = "",
    save_directory: str = "data/output/evaluation",
) -> None:
    """Report your own recall@k against an answered reference dataset."""
    if not student_search_results_path.strip() or not dataset_path.strip():
        raise ValueError("Search results and reference dataset required.")
    input_path = Path(student_search_results_path)
    reference_path = Path(dataset_path)
    results = StudentSearchResults.model_validate_json(
        input_path.read_text(encoding="utf-8")
    )
    dataset = RagDataset.model_validate_json(
        reference_path.read_text(encoding="utf-8")
    )
    report = evaluate_results(results, dataset)
    path = Path(save_directory) / f"{reference_path.stem}_evaluation.json"
    if path.resolve() in (input_path.resolve(), reference_path.resolve()):
        raise ValueError("The output must not overwrite input files.")
    _save_json(path, report)
    for k, recall in report.items():
        print(f"Recall@{k}: {recall:.3f}")
