"""
app/services/rag_service.py
RAG evaluation and golden dataset business logic.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.orm import Session

from app.repositories.rag_repo import (
    GoldenDatasetRepository,
    RAGRepository,
    ScorecardRepository,
)

logger = logging.getLogger(__name__)


class RAGService:
    """Orchestrates RAG evaluation persistence."""

    def __init__(self, db: Session) -> None:
        self._rag = RAGRepository(db)
        self._datasets = GoldenDatasetRepository(db)
        self._scorecard = ScorecardRepository(db)

    def save_evaluation(
        self,
        *,
        question: str,
        answer: str,
        context: str,
        faithfulness: float | None,
        relevancy: float | None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        eval_obj = self._rag.create(
            {
                "question": question,
                "answer": answer,
                "context": context,
                "faithfulness": faithfulness,
                "relevancy": relevancy,
                "metadata_json": metadata or {},
            }
        )
        logger.debug(
            "RAG evaluation saved id=%d faithfulness=%s relevancy=%s",
            eval_obj.id,
            faithfulness,
            relevancy,
        )
        return eval_obj.id

    def save_dataset(
        self,
        *,
        name: str,
        description: str | None,
        data: list[dict[str, Any]],
    ) -> int:
        dataset = self._datasets.create(
            {
                "name": name,
                "description": description,
                "data_json": data,
                "row_count": len(data),
            }
        )
        return dataset.id

    def get_scorecard(self, limit: int = 100) -> list[Any]:
        return self._scorecard.list(limit=limit)
