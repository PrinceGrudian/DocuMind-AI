"""Run the small local RAG evaluation dataset and save measured metrics."""

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import re
import statistics
import tempfile
import time

from backend.config import get_settings
from backend.document_service import DocumentService
from backend.rag_service import RagService

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evaluation" / "dataset.json"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "for",
    "how",
    "in",
    "is",
    "it",
    "must",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "within",
}


def content_tokens(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOP_WORDS and not re.fullmatch(r"s\d+", token)
    }


def token_f1(reference: str, generated: str) -> float:
    expected = content_tokens(reference)
    actual = content_tokens(generated)
    if not expected or not actual:
        return 0.0
    overlap = len(expected & actual)
    precision = overlap / len(actual)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall) if overlap else 0.0


def evaluate(output_path: Path) -> dict[str, object]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    sample_path = ROOT / "evaluation" / dataset["document"]
    sample_text = sample_path.read_bytes()
    base_settings = get_settings()
    rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="documind-eval-") as temporary:
        temp_path = Path(temporary)
        settings = replace(
            base_settings,
            upload_dir=temp_path / "uploads",
            database_path=temp_path / "documents.db",
            chroma_path=temp_path / "chroma",
        )
        documents = DocumentService(settings)
        document = documents.upload(sample_path.name, sample_text)
        rag = RagService(settings)
        try:
            rag.index_document(document, documents.get_pages(document.document_id))

            for item in dataset["questions"]:
                started = time.perf_counter()
                result = rag.answer(item["question"])
                elapsed = time.perf_counter() - started
                expected_page = item["relevant_page"]
                relevant = any(
                    source.filename == sample_path.name
                    and source.page_number == expected_page
                    for source in result.sources
                )
                evidence_text = " ".join(
                    source.excerpt for source in result.sources
                )
                answer_tokens = content_tokens(result.answer)
                evidence_tokens = content_tokens(evidence_text)
                faithfulness = (
                    len(answer_tokens & evidence_tokens) / len(answer_tokens)
                    if answer_tokens and evidence_tokens
                    else 0.0
                )
                rows.append(
                    {
                        "question": item["question"],
                        "latency_seconds": elapsed,
                        "answer": result.answer,
                        "abstained": result.abstained,
                        "retrieval_relevant": relevant,
                        "answer_token_f1": (
                            token_f1(item["reference_answer"], result.answer)
                            if item["answerable"]
                            else None
                        ),
                        "context_lexical_faithfulness": faithfulness,
                        "unsupported_question_abstained": (
                            result.abstained if not item["answerable"] else None
                        ),
                        "sources": [
                            {
                                "filename": source.filename,
                                "page_number": source.page_number,
                                "relevance_score": source.relevance_score,
                            }
                            for source in result.sources
                        ],
                    }
                )
        finally:
            rag.close()
            del rag
            gc.collect()

    answerable_rows = [
        row for row in rows if row["answer_token_f1"] is not None
    ]
    unsupported_rows = [
        row for row in rows if row["unsupported_question_abstained"] is not None
    ]
    latencies = [float(row["latency_seconds"]) for row in rows]
    metrics = {
        "dataset": str(DATASET_PATH.relative_to(ROOT)),
        "question_count": len(rows),
        "retrieval_relevance_at_configured_k": (
            sum(bool(row["retrieval_relevant"]) for row in answerable_rows)
            / len(answerable_rows)
            if answerable_rows
            else 0.0
        ),
        "answer_token_f1": (
            sum(float(row["answer_token_f1"]) for row in answerable_rows)
            / len(answerable_rows)
            if answerable_rows
            else 0.0
        ),
        "context_lexical_faithfulness": (
            sum(
                float(row["context_lexical_faithfulness"])
                for row in answerable_rows
            )
            / len(answerable_rows)
            if answerable_rows
            else 0.0
        ),
        "unsupported_question_abstention_accuracy": (
            sum(
                bool(row["unsupported_question_abstained"])
                for row in unsupported_rows
            )
            / len(unsupported_rows)
            if unsupported_rows
            else 0.0
        ),
        "mean_latency_seconds": statistics.mean(latencies) if latencies else 0.0,
        "median_latency_seconds": (
            statistics.median(latencies) if latencies else 0.0
        ),
        "methodology_note": (
            "Token F1 and lexical faithfulness are lightweight overlap measures, "
            "not human or model-judge evaluations."
        ),
        "results": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "evaluation" / "results.json",
        help="Path for the measured evaluation result JSON.",
    )
    arguments = parser.parse_args()
    results = evaluate(arguments.output)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
