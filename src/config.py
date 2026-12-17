"""Load YAML configuration and environment variables."""
from pathlib import Path
import os
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def load_config() -> dict:
    """Load config.yaml and resolve relative paths from the project root."""
    config_path = PROJECT_ROOT / "config.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    for key in ("raw_docs", "vector_store"):
        config["paths"][key] = str(PROJECT_ROOT / config["paths"][key])
    return config


def get_api_key() -> str:
    """Return the OpenRouter key or raise an actionable error."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing. Create a .env file in the project "
            "root and add OPENROUTER_API_KEY=your_key."
        )
    return api_key
