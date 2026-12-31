"""중계 서버의 공개 오류 응답 형식.

FastAPI 기본 HTTPException은 {"detail": ...}을 내보내서 명세와 맞지 않으므로
{"error": {"code", "message"}} 형식을 따로 만든다.
"""

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
    )


# 입력 값에는 비밀이 섞일 수 있으므로 exc.errors()나 요청 본문을 응답에 넣지 않는다.
async def request_validation_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "code": "invalid_request",
                "message": "요청 형식이 올바르지 않습니다.",
            }
        },
    )
