# Mock problem statement: Review Mood API (with AI)

> Practice problem written in the style of the Byte City preliminary. Fictional shop, fictional reviews.
> It is **not** the real contest problem.

A food-delivery shop receives hundreds of customer reviews. Build an HTTP JSON API that reads a review and tells the
shop **how the customer felt** and **what the review is about**. The reading must use **AI** (a language model).
The automated grader will call your public base URL with public and hidden tests.
**Field names, status codes and error codes must match this document exactly.**

## General rules

1. Requests and responses use JSON.
2. Every error response has exactly this shape:
   ```json
   { "error": { "code": "VALIDATION_ERROR", "message": "Human readable text" } }
   ```
3. Bad input of any kind (broken JSON, empty body, body that is not an object, missing field, wrong type, unknown field,
   value out of range) → `400` with code `VALIDATION_ERROR`.
4. Unknown address → `404 NOT_FOUND`. Wrong HTTP method on a known address → `405 METHOD_NOT_ALLOWED`.
5. **Time limit: every request must be answered in under 3 seconds**, even when the AI is slow or down.
6. The AI may fail, be slow, or answer in the wrong format. The API must **still answer correctly with the right format**
   (it must never return `500` because of the AI).
7. No API key or secret may ever appear in a response.

## Allowed values

| Name | Allowed values |
|---|---|
| `sentiment` | `positive` (only praise), `negative` (only complaints), `mixed` (clear praise **and** a clear complaint, e.g. "the food was hot but the delivery was late"), `neutral` (no opinion, just facts) |
| `topics` items | `food`, `delivery`, `price`, `service`, `quality` |
| `source` | `ai` (the AI answered and its answer passed all checks) or `fallback` (the built-in rules answered) |

## Endpoints

### `GET /health`
`200` → `{"status":"ok"}`

### `POST /analyze`
Body: `{"review": "The food was cold and the delivery was late"}`

- `review`: required string, **1–1000 characters after trimming spaces**. No other fields are allowed.
- Spaces at the start and end are ignored.

`200` →
```json
{
  "sentiment": "negative",
  "confidence": 0.8,
  "topics": ["food", "delivery", "quality"],
  "source": "fallback"
}
```
- `confidence`: number from `0` to `1`, at most 2 decimals.
- `topics`: list without duplicates, in this fixed order: `food`, `delivery`, `price`, `service`, `quality`. Can be empty.
- Same review → same `sentiment` and `topics` whenever the same `source` answers.

### `POST /analyze/batch`
Body: `{"reviews": ["Great food!", "Too expensive"]}`

- `reviews`: required list of **1–10** strings. Each follows the same rules as `review` above. No other fields.
- The first bad item makes the whole request `400`, and the message must name the item, for example `reviews[1] must not be empty`.

`200` →
```json
{
  "results": [
    { "index": 0, "sentiment": "positive", "confidence": 0.7, "topics": ["food"], "source": "ai" },
    { "index": 1, "sentiment": "negative", "confidence": 0.7, "topics": ["price"], "source": "fallback" }
  ],
  "summary": { "total": 2, "positive": 1, "negative": 1, "mixed": 0, "neutral": 0, "average_confidence": 0.7 }
}
```
- `results` keep the same order as `reviews`; `index` counts from 0.
- `summary.total` equals the number of reviews; the four counts add up to `total`.
- `average_confidence`: mean of all `confidence` values, rounded to 2 decimals.

## Error codes

| Code | Status | When |
|---|---|---|
| `VALIDATION_ERROR` | 400 | Input breaks a rule above |
| `NOT_FOUND` | 404 | Unknown address |
| `METHOD_NOT_ALLOWED` | 405 | Wrong method |
| `INTERNAL_ERROR` | 500 | Only for a truly unexpected bug. The AI failing must never cause this. |
