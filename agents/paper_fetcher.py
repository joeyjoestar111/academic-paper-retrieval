"""
Agent 2: PaperFetcherAgent — 从多个学术数据源抓取论文。

职责：
  - 调用 arXiv API 按分类抓取最新论文
  - 调用 Semantic Scholar API 按搜索词抓取论文
  - 去重合并，形成统一的论文列表
"""
from agents.base import BaseAgent
from config import LLMConfig, PipelineContext
from fetchers.arxiv_fetcher import fetch_arxiv_papers
from fetchers.semanticscholar_fetcher import fetch_semanticscholar_papers


class PaperFetcherAgent(BaseAgent):
    """Agent 2: 多源论文抓取与去重合并。"""

    def __init__(
        self,
        llm_config: LLMConfig,
        arxiv_max: int = 30,
        ss_max: int = 20,
    ):
        super().__init__("PaperFetcher", llm_config)
        self.arxiv_max = arxiv_max
        self.ss_max = ss_max

    def run(self, context: PipelineContext) -> PipelineContext:
        self.log("开始从学术数据源抓取论文...")

        papers: list[dict] = []

        # Fetch from arXiv
        if context.arxiv_categories:
            self.log(f"抓取 arXiv: {context.arxiv_categories}")
            arxiv_papers = fetch_arxiv_papers(
                categories=context.arxiv_categories,
                max_results=self.arxiv_max,
            )
            self.log(f"arXiv 返回 {len(arxiv_papers)} 篇论文")
            papers.extend(arxiv_papers)
        else:
            self.log("无 arXiv 分类，跳过 arXiv 抓取")

        # Fetch from Semantic Scholar
        if context.search_queries:
            self.log(f"抓取 Semantic Scholar: {len(context.search_queries)} 个查询")
            ss_papers = fetch_semanticscholar_papers(
                queries=context.search_queries,
                max_results=self.ss_max,
            )
            self.log(f"Semantic Scholar 返回 {len(ss_papers)} 篇论文")
            papers.extend(ss_papers)
        else:
            self.log("无搜索查询，跳过 Semantic Scholar 抓取")

        # Deduplicate by arxiv_id (cross-source)
        deduped = self._deduplicate(papers)
        self.log(f"去重后共 {len(deduped)} 篇论文（原始 {len(papers)} 篇）")

        context.raw_papers = deduped
        return context

    def _deduplicate(self, papers: list[dict]) -> list[dict]:
        seen_arxiv: set[str] = set()
        seen_ss: set[str] = set()
        seen_titles: set[str] = set()
        result: list[dict] = []

        for p in papers:
            arxiv_id = p.get("arxiv_id", "")
            paper_id = p.get("paper_id", "")
            title = p.get("title", "").strip().lower()

            if arxiv_id and arxiv_id in seen_arxiv:
                continue
            if paper_id and paper_id in seen_ss:
                continue
            if title and title in seen_titles:
                continue

            if arxiv_id:
                seen_arxiv.add(arxiv_id)
            if paper_id:
                seen_ss.add(paper_id)
            if title:
                seen_titles.add(title)

            result.append(p)

        return result
