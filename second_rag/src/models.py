"""The eight Pydantic models required by the subject."""

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A source file and the character range containing a passage."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question, with a generated ID when none is provided."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A reference answer and its supporting source locations."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of answered or unanswered RAG questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The ranked sources retrieved for a single question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """A generated answer with its retrieved sources."""

    answer: str


class StudentSearchResults(BaseModel):
    """The JSON output of a single or batch search."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """The JSON output of single or batch answer generation."""

    search_results: list[MinimalAnswer]
    k: int
