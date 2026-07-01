import os
from typing import Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App Settings
    APP_ENV: Literal["development", "production", "testing"] = "development"
    APP_PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    # OpenAI Settings
    OPENAI_API_KEY: str
    OPENAI_MODEL: str = "gpt-4o-mini"

    # OCR Settings
    OCR_PROVIDER: Literal["tesseract", "azure", "google"] = "tesseract"
    TESSERACT_CMD: Optional[str] = None

    # Load configuration from environment or .env file
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Instantiate settings. We capture potential validation errors (like missing OPENAI_API_KEY)
# gracefully so the app does not crash immediately on load if keys are not set,
# or we let it fail if required to force configurations.
try:
    settings = Settings()
except Exception as e:
    # If .env is missing or variables are invalid, we attempt to fallback to mock settings
    # or print a warning (in a production setting we'd raise it, but for setup we'll be helpful)
    print(f"WARNING: Settings initialization failed: {e}")
    # Create a fallback settings instance if keys are set in shell environment directly
    if "OPENAI_API_KEY" in os.environ:
        settings = Settings(OPENAI_API_KEY=os.environ["OPENAI_API_KEY"])
    else:
        # Dummy config for setup/tests where api key is injected dynamically
        settings = Settings(OPENAI_API_KEY="dummy_key_for_setup")
