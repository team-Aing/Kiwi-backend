from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from app.admin.credits import router as admin_credits_router
from app.admin.keys import router as admin_keys_router
from app.errors import ApiError, api_error_handler, request_validation_handler

app = FastAPI(title="Kiwi AI API 중계 서버")
app.add_exception_handler(ApiError, api_error_handler)
app.add_exception_handler(RequestValidationError, request_validation_handler)
app.include_router(admin_credits_router)
app.include_router(admin_keys_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
