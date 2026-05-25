import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if value and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            os.environ.setdefault(key, value)


@dataclass
class LLMConfig:
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    temperature: float = 0.3


@dataclass
class PipelineContext:
    """Shared context passed between agents in the pipeline."""
    user_interest: str = ""
    search_queries: list[str] = field(default_factory=list)
    arxiv_categories: list[str] = field(default_factory=list)
    raw_papers: list[dict] = field(default_factory=list)
    scored_papers: list[dict] = field(default_factory=list)
    knowledge_graph: dict = field(default_factory=dict)
    final_report: str = ""

    def to_dict(self) -> dict:
        return {
            "user_interest": self.user_interest,
            "search_queries": self.search_queries,
            "arxiv_categories": self.arxiv_categories,
            "paper_count": len(self.raw_papers),
            "scored_count": len(self.scored_papers),
        }
