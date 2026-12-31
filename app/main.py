from fastapi import FastAPI

from app.errors import register_error_handlers
from app.relay import router

app = FastAPI(title="Kiwi AI API 중계 서버")
register_error_handlers(app)
app.include_router(router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
