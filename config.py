from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    github_token: str
    github_webhook_secret: str
    openai_api_key: str
    host: str = "0.0.0.0"
    port: int = 8000

    class Config:
        env_file = ".env"


settings = Settings()
