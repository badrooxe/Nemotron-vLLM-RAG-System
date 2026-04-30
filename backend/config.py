"""
config.py — Typed configuration loaded from .env via python-dotenv.

All constants are module-level so they can be imported anywhere without
instantiating a class.  Just do:  from backend.config import CHATBOT_MODEL
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env from project root (two levels up from backend/)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env", override=True)

# ---------------------------------------------------------------------------
# Inference mode
# ---------------------------------------------------------------------------
INFERENCE_MODE: str = os.getenv("INFERENCE_MODE", "local").strip().lower()
IS_API_MODE: bool = INFERENCE_MODE == "nvidia_api"
IS_LOCAL_MODE: bool = INFERENCE_MODE == "local"

# ---------------------------------------------------------------------------
# NVIDIA API Catalog (only used when IS_API_MODE=True)
# ---------------------------------------------------------------------------
NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_API_BASE_URL: str = os.getenv(
    "NVIDIA_API_BASE_URL", "https://integrate.api.nvidia.com/v1"
)
NVIDIA_API_CHATBOT_MODEL: str = os.getenv(
    "NVIDIA_API_CHATBOT_MODEL", "nvidia/nemotron-nano-12b-v2-vl"
)
NVIDIA_API_INGESTION_MODEL: str = os.getenv(
    "NVIDIA_API_INGESTION_MODEL", "nvidia/nemotron-nano-12b-v2-vl"
)

# ---------------------------------------------------------------------------
# Local vLLM models (only used when IS_LOCAL_MODE=True)
# ---------------------------------------------------------------------------
CHATBOT_MODEL: str = os.getenv(
    "CHATBOT_MODEL", "nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4"
)
INGESTION_MODEL: str = os.getenv(
    "INGESTION_MODEL", "nvidia/NVIDIA-Nemotron-Nano-12B-v2-NVFP4"
)
CHATBOT_PORT: int = int(os.getenv("CHATBOT_PORT", "8000"))
INGESTION_PORT: int = int(os.getenv("INGESTION_PORT", "8001"))

# ---------------------------------------------------------------------------
# CPU models (always resident in RAM — both modes)
# ---------------------------------------------------------------------------
EMBED_MODEL: str = os.getenv(
    "EMBED_MODEL", "nvidia/llama-nemotron-embed-vl-1b-v2"
)
RERANK_MODEL: str = os.getenv(
    "RERANK_MODEL", "nvidia/llama-nemotron-rerank-vl-1b-v2"
)

# ---------------------------------------------------------------------------
# Qdrant
# ---------------------------------------------------------------------------
QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "rag_knowledge_base")
METADATA_COLLECTION: str = os.getenv("METADATA_COLLECTION", "rag_source_metadata")

# ---------------------------------------------------------------------------
# Context window & retrieval parameters
# ---------------------------------------------------------------------------
MAX_MODEL_LEN: int = int(os.getenv("MAX_MODEL_LEN", "65536"))
SYSTEM_PROMPT_TOKENS: int = int(os.getenv("SYSTEM_PROMPT_TOKENS", "512"))
HISTORY_TOKENS_BUDGET: int = int(os.getenv("HISTORY_TOKENS_BUDGET", "4096"))
CONTEXT_CHUNKS_TOKENS: int = int(os.getenv("CONTEXT_CHUNKS_TOKENS", "3072"))
TOP_K_RETRIEVE: int = int(os.getenv("TOP_K_RETRIEVE", "20"))
TOP_K_RERANK: int = int(os.getenv("TOP_K_RERANK", "5"))

# ---------------------------------------------------------------------------
# Derived helpers
# ---------------------------------------------------------------------------

def get_active_chatbot_model() -> str:
    """Return the correct chatbot model name for the current inference mode."""
    return NVIDIA_API_CHATBOT_MODEL if IS_API_MODE else CHATBOT_MODEL


def get_active_ingestion_model() -> str:
    """Return the correct ingestion model name for the current inference mode."""
    return NVIDIA_API_INGESTION_MODEL if IS_API_MODE else INGESTION_MODEL


def is_fp8_local_mode() -> bool:
    """True when the user has configured an FP8 fallback model (6 GB VRAM)."""
    return IS_LOCAL_MODE and "FP8" in CHATBOT_MODEL.upper()


def validate() -> list[str]:
    """
    Run basic validation and return a list of warning strings.
    Called at startup — warnings are logged but do not abort the server.
    """
    warnings: list[str] = []

    if IS_API_MODE and not NVIDIA_API_KEY:
        warnings.append(
            "INFERENCE_MODE=nvidia_api but NVIDIA_API_KEY is not set. "
            "API requests will fail."
        )

    if IS_API_MODE and NVIDIA_API_KEY and not NVIDIA_API_KEY.startswith("nvapi-"):
        warnings.append(
            "NVIDIA_API_KEY does not look like a valid nvapi-* key."
        )

    if IS_LOCAL_MODE and not CHATBOT_MODEL:
        warnings.append("CHATBOT_MODEL is empty — vLLM cannot start.")

    if CONTEXT_CHUNKS_TOKENS + HISTORY_TOKENS_BUDGET + SYSTEM_PROMPT_TOKENS >= MAX_MODEL_LEN:
        warnings.append(
            "Token budget exceeds MAX_MODEL_LEN. Check your .env settings."
        )

    return warnings
