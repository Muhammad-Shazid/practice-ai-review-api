"""The addresses (endpoints) of the API, and the one error format."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import analyzer
from app.schemas import ANALYZE_ERRORS, BATCH_ERRORS, AnalyzeResult, BatchResult, Health
from app.validation import ValidationFailed, parse_object, validate_analyze, validate_batch


@asynccontextmanager
async def lifespan(app):
    # Open the AI connection in the background at startup, so the first review is not the slow one.
    threading.Thread(target=analyzer.warm_up, daemon=True).start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Review Mood API (practice)",
    description="Reads a customer review and says how the customer felt. Uses AI with a safe fallback.",
)


def json_body_docs(example: dict) -> dict:
    """Docs only: shows a JSON body box on /docs. The real checks are done by hand in validation.py."""
    return {
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}, "example": example}},
        }
    }


def error_body(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


# ---------------------------------------------------------------------------
# Errors: every failure leaves through one of these doors, in one shape
# ---------------------------------------------------------------------------
@app.exception_handler(ValidationFailed)
async def validation_failed_handler(request: Request, exc: ValidationFailed):
    return JSONResponse(error_body("VALIDATION_ERROR", exc.message), status_code=400)


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(error_body("VALIDATION_ERROR", "invalid request"), status_code=400)


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        return JSONResponse(error_body("NOT_FOUND", "address not found"), status_code=404)
    if exc.status_code == 405:
        return JSONResponse(
            error_body("METHOD_NOT_ALLOWED", "method not allowed for this address"),
            status_code=405,
            headers=exc.headers,
        )
    return JSONResponse(error_body("VALIDATION_ERROR", str(exc.detail)), status_code=exc.status_code)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    return JSONResponse(error_body("INTERNAL_ERROR", "unexpected error"), status_code=500)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", responses={200: {"model": Health, "description": "The API is alive"}})
async def health():
    return {"status": "ok"}


@app.post(
    "/analyze",
    openapi_extra=json_body_docs({"review": "The food was cold and the delivery was late"}),
    responses={200: {"model": AnalyzeResult, "description": "The review was analysed"}, **ANALYZE_ERRORS},
)
async def analyze_one(request: Request):
    review = validate_analyze(parse_object(await request.body()))
    # The AI call waits on the network, so run it off the main thread to keep the server responsive.
    return await run_in_threadpool(analyzer.analyze, review)


@app.post(
    "/analyze/batch",
    openapi_extra=json_body_docs({"reviews": ["Great food!", "Too expensive and terrible"]}),
    responses={200: {"model": BatchResult, "description": "Every review analysed, plus a summary"}, **BATCH_ERRORS},
)
async def analyze_batch(request: Request):
    reviews = validate_batch(parse_object(await request.body()))

    def run_all() -> list[dict]:
        with ThreadPoolExecutor(max_workers=len(reviews)) as pool:  # all reviews at once, so total time stays short
            return list(pool.map(analyzer.analyze, reviews))

    answers = await run_in_threadpool(run_all)
    results = [{"index": i, **answer} for i, answer in enumerate(answers)]
    counts = {name: sum(1 for r in results if r["sentiment"] == name) for name in analyzer.SENTIMENTS}
    return {
        "results": results,
        "summary": {
            "total": len(results),
            **counts,
            "average_confidence": round(sum(r["confidence"] for r in results) / len(results), 2),
        },
    }
