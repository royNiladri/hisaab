"""Typed settings from env / .env (12-factor config). One place, validated at startup.

API keys (ANTHROPIC_API_KEY / OPENAI_API_KEY) are read by the provider SDKs from
os.environ. We load .env into the process here, so you never `export` the key
in your shell. (An exported ANTHROPIC_API_KEY would also make Claude Code bill
the API instead of using your Pro plan.)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="HISAAB_", extra="ignore")

    data_dir: Path = Path("data")
    db_path: Path = Path("data/hisaab.db")
    vault_path: Path = Path("data/vault.db")
    chroma_dir: Path = Path("data/chroma")
    vault_key: SecretStr  # required: `python -c "import secrets;print(secrets.token_hex(32))"`

    # hybrid = cloud reasoner + local tools/masking; local_only = everything on Ollama
    privacy_mode: Literal["hybrid", "local_only"] = "hybrid"

    cloud_provider: Literal["anthropic", "openai"] = "anthropic"
    cloud_model: str = "claude-haiku-5-5"
    local_model: str = "qwen3.5:9b"  # ~6.6 GB Q4; fallback qwen3.5:4b
    embed_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment: str = "hisaab"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
