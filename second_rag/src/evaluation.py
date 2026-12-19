"""Calculate the recall@k required by the subject without using moulinette."""

from .models import (
    MinimalSource, AnsweredQuestion, RagDataset, StudentSearchResults,
)


def source_overlap(first: MinimalSource, second: MinimalSource) -> float:
    """Return character-span intersection over union within the same file."""
    if first.file_path != second.file_path:
        return 0.0
    overlap = max(0, min(first.last_character_index,
                         second.last_character_index)
                  - max(first.first_character_index,
                        second.first_character_index))
    union = (first.last_character_index - first.first_character_index
             + second.last_character_index - second.first_character_index
             - overlap)
    return overlap / union if union > 0 else 0.0


def evaluate_results(
    results: StudentSearchResults, dataset: RagDataset,
) -> dict[str, float]:
    """Average reference-source recall per question at IoU >= 0.05."""
    questions = dataset.rag_questions
    if not questions:
        raise ValueError("Evaluation requires an answered dataset.")
    by_id = {item.question_id: item for item in results.search_results}
    totals = {str(k): 0.0 for k in (1, 3, 5, 10)}
    for question in questions:
        if not isinstance(question, AnsweredQuestion) or not question.sources:
            raise ValueError("Evaluation requires reference sources.")
        result = by_id.get(question.question_id)
        retrieved = result.retrieved_sources if result else []
        for k in (1, 3, 5, 10):
            found = sum(
                any(source_overlap(reference, candidate) >= 0.05
                    for candidate in retrieved[:k])
                for reference in question.sources
            )
            totals[str(k)] += found / len(question.sources)
    return {k: total / len(questions) for k, total in totals.items()}
