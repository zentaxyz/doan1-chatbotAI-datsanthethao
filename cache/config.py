"""Environment-driven configuration for the Hybrid Response Cache (L1 Exact + L2 Semantic)."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}
_SAFE_TAG_RE = re.compile(r"[^a-z0-9_]+")


def _read_dotenv(env_path: Path) -> dict[str, str]:
    """Parse simple ``KEY=VALUE`` pairs from a ``.env`` file without external dependencies."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            values[key] = val
    except OSError:
        return values
    return values


def _get_raw(name: str, dotenv: dict[str, str]) -> str | None:
    """Process environment takes precedence over ``.env`` file values."""
    val = os.getenv(name)
    if val is not None:
        return val
    return dotenv.get(name)


def _get_bool(name: str, default: bool, dotenv: dict[str, str]) -> bool:
    raw = _get_raw(name, dotenv)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    return default


def _get_int(
    name: str, default: int, dotenv: dict[str, str], *, min_value: int = 0
) -> int:
    raw = _get_raw(name, dotenv)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_value, int(raw.strip()))
    except ValueError:
        return default


def _get_float(
    name: str,
    default: float,
    dotenv: dict[str, str],
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    raw = _get_raw(name, dotenv)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if min_value is not None:
        val = max(min_value, val)
    if max_value is not None:
        val = min(max_value, val)
    return val


def _get_str(name: str, default: str, dotenv: dict[str, str]) -> str:
    raw = _get_raw(name, dotenv)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _get_optional_str(name: str, dotenv: dict[str, str]) -> str | None:
    raw = _get_raw(name, dotenv)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def compute_default_version_tag(dotenv: dict[str, str] | None = None) -> str:
    """Compute a short, RediSearch-TAG-safe version hash from RAG pipeline & LLM model."""
    env_map = dotenv or {}
    explicit = _get_raw("CACHE_VERSION_TAG", env_map)
    if explicit and explicit.strip():
        cleaned = _SAFE_TAG_RE.sub("_", explicit.strip().lower()).strip("_")
        if cleaned:
            return cleaned[:24]

    try:
        from functions.knowledge.config import PIPELINE_VERSION
    except Exception:
        PIPELINE_VERSION = "default"
    model = _get_str("OLLAMA_MODEL", "qwen3:4b-instruct", env_map)
    digest = hashlib.sha256(f"{PIPELINE_VERSION}|{model}".encode("utf-8")).hexdigest()[:8]
    return f"v_{digest}"


@dataclass(frozen=True)
class CacheConfig:
    """Immutable settings for Redis-backed L1 Exact + L2 Semantic response caching."""

    enabled: bool = True
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_username: str | None = None
    redis_password: str | None = None
    redis_ssl: bool = False
    redis_max_connections: int = 32
    redis_client_name: str = "chatbot-rag-cache"
    ttl_seconds: int = 3600
    sliding_ttl: bool = True
    semantic_enabled: bool = True
    semantic_similarity_threshold: float = 0.85
    semantic_rerank_enabled: bool = True
    semantic_rerank_threshold: float = 0.65
    socket_timeout: float = 0.5
    circuit_cooldown_seconds: float = 30.0
    version_tag: str = "v_default"

    # Redis namespaces & vector index schema
    exact_prefix: str = "rag:exact:"
    semantic_prefix: str = "rag:semantic:"
    semantic_index_name: str = "idx:rag_semantic"
    embedding_dim: int = 384


def load_cache_config(env_path: Path | None = None) -> CacheConfig:
    """Load :class:`CacheConfig` from environment variables (with optional ``.env`` fallback)."""
    dotenv = _read_dotenv(env_path if env_path is not None else DEFAULT_ENV_FILE)
    return CacheConfig(
        enabled=_get_bool("CACHE_ENABLED", True, dotenv),
        redis_host=_get_str("REDIS_HOST", "localhost", dotenv),
        redis_port=_get_int("REDIS_PORT", 6379, dotenv, min_value=1),
        redis_db=_get_int("REDIS_DB", 0, dotenv, min_value=0),
        redis_username=_get_optional_str("REDIS_USERNAME", dotenv),
        redis_password=_get_optional_str("REDIS_PASSWORD", dotenv),
        redis_ssl=_get_bool("REDIS_SSL", False, dotenv),
        redis_max_connections=_get_int(
            "REDIS_MAX_CONNECTIONS", 32, dotenv, min_value=1
        ),
        redis_client_name=_get_str("REDIS_CLIENT_NAME", "chatbot-rag-cache", dotenv),
        ttl_seconds=_get_int("CACHE_TTL_SECONDS", 3600, dotenv, min_value=1),
        sliding_ttl=_get_bool("CACHE_SLIDING_TTL", True, dotenv),
        semantic_enabled=_get_bool("SEMANTIC_CACHE_ENABLED", True, dotenv),
        semantic_similarity_threshold=_get_float(
            "SEMANTIC_SIMILARITY_THRESHOLD",
            0.85,
            dotenv,
            min_value=0.0,
            max_value=1.0,
        ),
        semantic_rerank_enabled=_get_bool("SEMANTIC_RERANK_ENABLED", True, dotenv),
        semantic_rerank_threshold=_get_float(
            "SEMANTIC_RERANK_THRESHOLD",
            0.65,
            dotenv,
            min_value=0.0,
            max_value=1.0,
        ),
        socket_timeout=_get_float(
            "REDIS_SOCKET_TIMEOUT", 0.5, dotenv, min_value=0.05, max_value=30.0
        ),
        circuit_cooldown_seconds=_get_float(
            "CACHE_CIRCUIT_COOLDOWN_SECONDS", 30.0, dotenv, min_value=0.0, max_value=600.0
        ),
        version_tag=compute_default_version_tag(dotenv),
    )
