"""관리자 API 인증 자리.

#13에서 실제 로그인 검증으로 이 본문을 바꾼다.
검증 수단이 아직 없으므로 모든 요청을 거부한다(fail closed).
Bearer 토큰이 와도 통과시키지 않는다.
"""

from app.errors import ApiError


async def require_admin() -> None:
    raise ApiError(401, "unauthorized", "관리자 로그인이 필요합니다.")
