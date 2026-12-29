from fastapi import FastAPI

app = FastAPI(title="Kiwi AI API 중계 서버")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
