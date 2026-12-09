"""Shapes of the JSON the API sends back. Used ONLY to document the /docs page accurately.

The endpoints still build their answers by hand; tests check that every real answer matches these shapes.
"""

from typing import Literal

from pydantic import BaseModel, Field

Sentiment = Literal["positive", "negative", "mixed", "neutral"]
Topic = Literal["food", "delivery", "price", "service", "quality"]


class Health(BaseModel):
    status: Literal["ok"] = Field(examples=["ok"])


class AnalyzeResult(BaseModel):
    sentiment: Sentiment = Field(description="How the customer felt. mixed = clear praise AND a clear complaint.")
    confidence: float = Field(ge=0, le=1, description="0 to 1, at most 2 decimals")
    topics: list[Topic] = Field(description="No duplicates, always in the order food, delivery, price, service, quality")
    source: Literal["ai", "fallback"] = Field(description="ai = the AI answered and passed all checks; fallback = built-in rules")

    model_config = {
        "json_schema_extra": {
            "example": {"sentiment": "mixed", "confidence": 0.9, "topics": ["food", "delivery"], "source": "ai"}
        }
    }


class BatchItem(AnalyzeResult):
    index: int = Field(ge=0, description="Position of the review in the request, counting from 0")

    model_config = {
        "json_schema_extra": {
            "example": {"index": 0, "sentiment": "positive", "confidence": 0.95, "topics": ["food"], "source": "ai"}
        }
    }


class BatchSummary(BaseModel):
    total: int = Field(ge=1)
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    mixed: int = Field(ge=0)
    neutral: int = Field(ge=0)
    average_confidence: float = Field(ge=0, le=1, description="Mean confidence, rounded to 2 decimals")


class BatchResult(BaseModel):
    results: list[BatchItem]
    summary: BatchSummary

    model_config = {
        "json_schema_extra": {
            "example": {
                "results": [
                    {"index": 0, "sentiment": "positive", "confidence": 0.95, "topics": ["food"], "source": "ai"},
                    {"index": 1, "sentiment": "negative", "confidence": 0.7, "topics": ["price"], "source": "fallback"},
                ],
                "summary": {"total": 2, "positive": 1, "negative": 1, "mixed": 0, "neutral": 0, "average_confidence": 0.83},
            }
        }
    }


class ErrorDetail(BaseModel):
    code: Literal["VALIDATION_ERROR", "NOT_FOUND", "METHOD_NOT_ALLOWED", "INTERNAL_ERROR"]
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


def error_doc(description: str, code: str, message: str) -> dict:
    """One documented error response for the /docs page."""
    return {
        "model": ErrorResponse,
        "description": description,
        "content": {"application/json": {"example": {"error": {"code": code, "message": message}}}},
    }


ANALYZE_ERRORS = {
    400: error_doc(
        "Bad input: broken JSON, empty body, missing/empty/too long review, wrong type or unknown field",
        "VALIDATION_ERROR", "review must not be empty",
    ),
    405: error_doc("Wrong method, for example GET instead of POST", "METHOD_NOT_ALLOWED", "method not allowed for this address"),
    500: error_doc("Only for a truly unexpected bug. The AI failing never causes this.", "INTERNAL_ERROR", "unexpected error"),
}

BATCH_ERRORS = {
    **ANALYZE_ERRORS,
    400: error_doc(
        "Bad input: reviews missing, not a list, 0 or more than 10 items, or a bad item (named in the message)",
        "VALIDATION_ERROR", "reviews[1] must not be empty",
    ),
}
