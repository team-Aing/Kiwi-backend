from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # SecretStr: 로그나 에러 메시지에 진짜 키가 그대로 찍히지 않게 한다.
    anthropic_api_key: SecretStr = SecretStr("")

    # 키에 max_tokens 상한을 따로 정하지 않았을 때 쓰는 기본값
    default_max_tokens_limit: int = Field(default=4096, gt=0)

    # AI 회사 응답을 기다리는 최대 시간(초)
    provider_timeout_seconds: float = Field(default=120, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
