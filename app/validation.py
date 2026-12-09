"""Input checks. Everything the customer sends is checked here BEFORE the AI sees it.

Any problem raises ValidationFailed, which main.py turns into a 400 VALIDATION_ERROR.
"""

import json

MAX_REVIEW_CHARS = 1000
MAX_BATCH = 10
MAX_BODY_BYTES = 200_000


class ValidationFailed(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def parse_object(raw: bytes) -> dict:
    """Turn the raw request body into a dict, or fail."""
    if len(raw) > MAX_BODY_BYTES:
        raise ValidationFailed("request body is too large")
    if not raw or not raw.strip():
        raise ValidationFailed("request body must be a JSON object")
    try:
        data = json.loads(raw)
    except Exception:
        raise ValidationFailed("request body is not valid JSON")
    if not isinstance(data, dict):
        raise ValidationFailed("request body must be a JSON object")
    return data


def clean_review(value, label: str) -> str:
    """One review: must be a string of 1-1000 characters after trimming spaces."""
    if value is None:
        raise ValidationFailed(f"{label} is required")
    if not isinstance(value, str):
        raise ValidationFailed(f"{label} must be a string")
    text = value.strip()
    if not text:
        raise ValidationFailed(f"{label} must not be empty")
    if len(text) > MAX_REVIEW_CHARS:
        raise ValidationFailed(f"{label} must be at most {MAX_REVIEW_CHARS} characters")
    return text


def reject_unknown_fields(data: dict, allowed: set[str]) -> None:
    extra = sorted(set(data) - allowed)
    if extra:
        raise ValidationFailed(f"unknown field: {extra[0]}")


def validate_analyze(data: dict) -> str:
    reject_unknown_fields(data, {"review"})
    return clean_review(data.get("review"), "review")


def validate_batch(data: dict) -> list[str]:
    reject_unknown_fields(data, {"reviews"})
    reviews = data.get("reviews")
    if reviews is None:
        raise ValidationFailed("reviews is required")
    if not isinstance(reviews, list):
        raise ValidationFailed("reviews must be a list")
    if not reviews:
        raise ValidationFailed("reviews must contain at least 1 item")
    if len(reviews) > MAX_BATCH:
        raise ValidationFailed(f"reviews must contain at most {MAX_BATCH} items")
    return [clean_review(item, f"reviews[{i}]") for i, item in enumerate(reviews)]
