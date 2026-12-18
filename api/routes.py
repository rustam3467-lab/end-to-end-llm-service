
from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from services.processor import process_text

router = APIRouter()


# ------------------------------------------------------------------ #
#  Request / Response models                                          #
# ------------------------------------------------------------------ #
class ProcessRequest(BaseModel):
    """Validated inbound request."""

    text: str = Field(
        ...,
        description="User text to process (5–2000 chars after trimming).",
    )
    mode: str = Field(
        default="summary",
        description="Processing mode: 'summary' or 'key_points'.",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("text must not be empty or whitespace-only")
        if len(stripped) < 5:
            raise ValueError("text must be at least 5 characters after trimming")
        if len(stripped) > 2000:
            raise ValueError("text must be at most 2000 characters after trimming")
        return stripped

    @field_validator("mode")
    @classmethod
    def mode_must_be_valid(cls, v: str) -> str:
        if v not in ("summary", "key_points"):
            raise ValueError("mode must be 'summary' or 'key_points'")
        return v


class ProcessResponse(BaseModel):
    status: str
    result: str
    cached: bool


# ------------------------------------------------------------------ #
#  Endpoints                                                          #
# ------------------------------------------------------------------ #
@router.post("/process", response_model=ProcessResponse)
def post_process(req: ProcessRequest) -> ProcessResponse:
    """Process user text via YandexGPT with caching.

    Returns 200 on success, 503 on LLM fallback.
    Pydantic validation errors are automatically 422.
    """
    result = process_text(req.text, req.mode)

    if result.get("status") == "fallback":
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=result,
        )

    return ProcessResponse(
        status=result["status"],
        result=result["result"],
        cached=result["cached"],
    )


@router.get("/health")
def get_health() -> dict:
    """Simple health-check endpoint."""
    return {"status": "ok"}
