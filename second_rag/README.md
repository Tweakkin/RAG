*This project has been created as part of the 42 curriculum by YOUR_42_LOGIN.*

# RAG against the machine

## Description

A RAG system for questions about the provided vLLM repository. It indexes
Python and Markdown/text files with TF-IDF, retrieves passages and uses the
local Qwen/Qwen3-0.6B model to answer questions.

Run commands from this directory. Replace `YOUR_42_LOGIN` before submission.

## Instructions and example usage

```sh
uv sync
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "How does LoRA work?" --k 5
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src answer "How does LoRA work?" --k 5
uv run python -m src answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Use the corresponding `dataset_code_public.json` for code questions. Scope
output folders by `AnsweredQuestions` or `UnansweredQuestions` to avoid
overwriting datasets with shared filenames.

`index` accepts `--raw_path` and `--save_directory`. Search and answer accept
`--index_path` and `--save_directory`; dataset paths are supplied explicitly.
A non-default chunk size saves `data/processed/index_<size>.json`; select it
with `--index_path`. Answer commands accept `--model_name`, including a local
model path. Use `uv run python -m src <command> --help` for each signature.

Qwen weights download into `.cache/models/` on first use. Set the environment
variable `HF_HUB_OFFLINE=1` to use already downloaded weights without network
checks. The project uses CPU PyTorch wheels.

The Makefile contains the required `install`, `run`, `debug`, `clean` and
`lint` rules. For example, `make run ARGS='search "LoRA"'`. Without Make:

```sh
uv run flake8 .
uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
```

## System architecture

The layout follows the original code:

- `main.py`: the original indexing, search, context and prompt functions,
  plus the required answer and evaluation commands.
- `src/ingestion.py`: reads source files.
- `src/chunking.py`: the original two chunking functions.
- `src/tokenizer.py`, `src/tf_idf.py`, `src/retrieval.py`: the original
  tokenization, statistics and scoring functions.
- `src/generation.py`: the original three model functions with type hints
  and Qwen chat formatting.
- `src/models.py`: only the eight Pydantic classes supplied in the subject.
- `src/evaluation.py`: the required local recall calculation.
- `src/__main__.py`: Python Fire commands and graceful CLI error reporting.

The required classes validate questions, sources and outputs. Internal index
dictionaries keep their original fields and format. No additional service
classes or internal data models are needed.

## Chunking strategy and retrieval method

The original Markdown/text chunker splits on blank lines, packs adjacent
paragraphs that fit, and cuts oversized paragraphs. The original Python
chunker uses top-level AST statements, then cuts oversized statements.
Chunks keep source paths, character offsets and text. The configured maximum
is 2000 characters; original line endings are preserved.

Tokenization keeps complete identifiers and adds their components. Query
tokenization selectively expands identifiers. Scoring sums the original
`(1 + log(TF)) * (log(total_chunks / DF) + 1)` contributions for query words.
Common question words receive weight 0.2. The original retrieval loop returns
the top positive-scoring chunks.

## Performance analysis

The public datasets contain 100 docs questions and 99 code questions.
Recall averages the fraction of reference sources found for each question.
A match requires the exact same path and character IoU of at least 0.05.
Measured locally on 29 November 2026 using the original scoring loop:

| Maximum chunk size | Docs Recall@5 | Code Recall@5 |
| --- | --- | --- |
| 2000 | 83.0% | 65.7% |
| 1000 | 81.0% | 62.6% |

The default corpus index took 24.3 seconds to build. Searching both public
datasets took 52.5 seconds for 199 questions, including index loads and
output writes. Smaller chunks reduced Recall@5 here, so the original
2000-character default is retained. These are local evaluator results;
official defense scoring uses the independent moulinette.

## Design decisions and challenges faced

Existing functions and algorithms are retained. Changes are limited to the
subject's Pydantic input/output models, required missing commands, progress
bars, configurable paths, type hints, lint formatting and CLI error handling.
Source paths use forward slashes to match the evaluator on Windows and Linux.
The duplicate chunker definitions in ingestion are removed; their original
implementation remains in `chunking.py`.

Answer generation uses the original context and prompt functions. Context is
shortened only when needed to reserve 200 generated tokens inside the model's
window. Batch answering loads the model once. Without retrieved evidence,
the system reports that the sources do not contain enough information.

## Resources and AI usage

- Assignment: `info/project_subject.pdf`.
- [Pydantic](https://docs.pydantic.dev/latest/concepts/models/).
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).
- [Python AST](https://docs.python.org/3/library/ast.html).
- [Python Fire](https://github.com/google/python-fire).
- [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/).

AI helped read the subject, connect the required models to the existing
functions, complete missing commands and verify the result. The original
chunking, tokenizer and TF-IDF algorithms remain the basis of the project.
Be able to explain each function and class before peer evaluation.

Verification: flake8, the required mypy flags, regression comparisons with
the original functions, CLI edge cases, and a real cached-Qwen answer.
Local regression checks are in the ignored `tmp/` directory:

```sh
uv run python -m unittest discover -s tmp -p test_second_rag.py
```

Data, model weights, generated files and the virtual environment are ignored
by Git. The evaluator supplies data and regenerates indexes and outputs.
