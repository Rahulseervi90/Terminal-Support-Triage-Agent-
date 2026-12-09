"""Configuration and environment loading for the support triage agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PROVIDER_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
}


def load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ without overwriting existing vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass(frozen=True)
class EscalationThresholds:
    """Configurable thresholds governing retrieval confidence and safety escalation."""

    min_retrieval_score: float = 8.0
    min_token_overlap: int = 2
    min_query_coverage: float = 0.45
    strong_score_override: float = 18.0
    min_domain_inference_score: float = 18.0
    min_domain_margin: float = 5.0
    ambiguous_in_scope_score: float = 22.0
    max_chunk_chars: int = 1200
    chunk_overlap_chars: int = 180
    top_k: int = 5
    escalate_feature_requests: bool = True


@dataclass(frozen=True)
class TriageConfig:
    """Runtime configuration for retrieval, LLM inference, caching, and debugging."""

    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = field(init=False)
    cache_dir: Path = field(init=False)
    debug_dir: Path = field(init=False)

    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    api_key: str = ""
    llm_base_url: str = ""
    temperature: float = 0.0
    max_retries: int = 1
    no_llm: bool = False
    hybrid: bool = False
    thresholds: EscalationThresholds = field(default_factory=EscalationThresholds)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", self.repo_root / "data")
        object.__setattr__(self, "cache_dir", self.repo_root / ".cache")
        object.__setattr__(self, "debug_dir", self.repo_root / "debug")

    @classmethod
    def from_env(
        cls,
        repo_root: Path | None = None,
        no_llm: bool = False,
        hybrid: bool = False,
        cache_dir: Path | None = None,
        debug_dir: Path | None = None,
    ) -> "TriageConfig":
        """Build configuration from .env and process environment variables."""
        root = repo_root or Path(__file__).resolve().parent.parent
        load_dotenv(root / ".env")

        provider = os.environ.get("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
        default_model = DEFAULT_PROVIDER_MODELS.get(provider, "gemini-3.5-flash-lite")
        model = os.environ.get("LLM_MODEL", default_model).strip() or default_model
        api_key = os.environ.get("API_KEY", "").strip()
        base_url = os.environ.get("LLM_BASE_URL", "").strip()

        esc_features_raw = os.environ.get("ESCALATE_FEATURE_REQUESTS", "true").strip().lower()
        escalate_feature_requests = esc_features_raw not in {"0", "false", "no"}

        thresholds = EscalationThresholds(
            min_retrieval_score=float(os.environ.get("MIN_RETRIEVAL_SCORE", "8.0")),
            min_token_overlap=int(os.environ.get("MIN_TOKEN_OVERLAP", "2")),
            min_query_coverage=float(os.environ.get("MIN_QUERY_COVERAGE", "0.45")),
            min_domain_inference_score=float(
                os.environ.get("MIN_DOMAIN_INFERENCE_SCORE", "18.0")
            ),
            min_domain_margin=float(os.environ.get("MIN_DOMAIN_MARGIN", "5.0")),
            ambiguous_in_scope_score=float(os.environ.get("AMBIGUOUS_IN_SCOPE_SCORE", "22.0")),
            top_k=int(os.environ.get("RETRIEVAL_TOP_K", "5")),
            escalate_feature_requests=escalate_feature_requests,
        )

        cfg = cls(
            repo_root=root,
            llm_provider=provider,
            llm_model=model,
            api_key=api_key,
            llm_base_url=base_url,
            no_llm=no_llm or (not api_key),
            hybrid=hybrid,
            thresholds=thresholds,
        )
        if cache_dir is not None:
            object.__setattr__(cfg, "cache_dir", cache_dir)
        if debug_dir is not None:
            object.__setattr__(cfg, "debug_dir", debug_dir)
        return cfg
