from fastapi import FastAPI

from app.admin.credits import router as admin_credits_router
from app.admin.keys import router as admin_keys_router
from app.errors import register_error_handlers
from app.model_list import router as model_list_router
from app.relay import router as relay_router

app = FastAPI(title="Kiwi AI API 중계 서버")
register_error_handlers(app)
app.include_router(admin_credits_router)
app.include_router(admin_keys_router)
app.include_router(relay_router)
app.include_router(model_list_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
