"""오류를 OpenAI 형식의 JSON 응답으로 바꾼다."""

from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _error_body(message: str, code: str) -> dict[str, dict[str, Any]]:
    return {"error": {"message": message, "type": code, "param": None, "code": code}}


def _field_names(errors: Sequence[Mapping[str, Any]]) -> list[str]:
    # 입력값은 메시지에 넣지 않고 필드 위치만 알려준다.
    names: list[str] = []
    for error in errors:
        # JSON 문법 오류는 위치 정보가 의미 없으므로 건너뛴다.
        if error.get("type") == "json_invalid":
            continue
        parts = [str(part) for part in error.get("loc", ()) if part != "body"]
        name = ".".join(parts)
        if name and name not in names:
            names.append(name)
    return names


async def _handle_api_error(_: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code, content=_error_body(exc.message, exc.code)
    )


async def _handle_validation_error(
    _: Request, exc: RequestValidationError
) -> JSONResponse:
    message = "잘못된 요청입니다"
    fields = _field_names(exc.errors())
    if fields:
        message += ": " + ", ".join(fields)
    return JSONResponse(
        status_code=400, content=_error_body(message, "invalid_request")
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
