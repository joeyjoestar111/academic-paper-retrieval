"""
Base agent class — all specialized agents inherit from this.
"""
from abc import ABC, abstractmethod
from config import LLMConfig, PipelineContext


class BaseAgent(ABC):
    """Abstract base for all agents in the pipeline."""

    def __init__(self, name: str, llm_config: LLMConfig):
        self.name = name
        self.llm_config = llm_config

    def log(self, message: str):
        print(f"[{self.name}] {message}")

    @abstractmethod
    def run(self, context: PipelineContext) -> PipelineContext:
        """
        Execute the agent's task. Reads from context, writes results back to context.
        Returns the modified context for chaining.
        """
        ...
