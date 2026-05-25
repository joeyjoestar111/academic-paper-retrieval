"""
Agent 5: KnowledgeGraphAgent — 构建论文知识图谱，分析研究趋势与关联。

职责：
  - 提取论文间的引用关系、共享作者、主题关联
  - 分析高频关键词和研究趋势
  - 识别潜在的研究空白和交叉方向
"""
import json
from collections import Counter
from agents.base import BaseAgent
from config import LLMConfig, PipelineContext
from llm import LLMClient


KG_SYSTEM = """你是一个学术知识图谱分析专家。根据一组相关论文，分析其中的知识结构和研究趋势。

输出严格JSON格式：
{
  "keyword_trends": [
    {"keyword": "关键词", "frequency": 5, "trend": "rising/stable/declining"}
  ],
  "author_networks": [
    {"authors": ["作者A", "作者B"], "topic": "合作的领域", "paper_count": 3}
  ],
  "research_gaps": [
    {
      "gap_description": "研究空白的描述",
      "related_papers": ["paper_index_1", "paper_index_2"],
      "potential_direction": "可能的研究方向"
    }
  ],
  "methodology_evolution": "方法论演进趋势的中文描述...",
  "emerging_topics": ["新兴主题1", "新兴主题2"],
  "interdisciplinary_connections": "跨学科关联分析..."
}

请使用中文撰写所有分析文本。"""


class KnowledgeGraphAgent(BaseAgent):
    """Agent 5: 知识图谱构建与趋势分析。"""

    def __init__(self, llm_config: LLMConfig):
        super().__init__("KnowledgeGraph", llm_config)

    def run(self, context: PipelineContext) -> PipelineContext:
        papers = context.scored_papers
        if not papers:
            self.log("无论文可分析")
            context.knowledge_graph = {}
            return context

        self.log(f"分析 {len(papers)} 篇论文的知识结构...")

        # Statistical analysis (no LLM needed)
        stats = self._compute_statistics(papers)

        # LLM-driven deep analysis (on top papers)
        if len(papers) >= 3:
            llm_analysis = self._llm_deep_analysis(papers[:15], context.user_interest)
        else:
            llm_analysis = {}

        context.knowledge_graph = {
            "statistics": stats,
            "llm_analysis": llm_analysis,
            "paper_count": len(papers),
        }

        self.log(f"知识图谱构建完成: {len(stats.get('top_keywords', []))} 个高频关键词, "
                 f"{len(stats.get('top_authors', []))} 位活跃作者")
        return context

    def _compute_statistics(self, papers: list[dict]) -> dict:
        """Compute statistical features without LLM."""
        # Keyword frequency from titles (simple tokenization)
        all_title_words: list[str] = []
        all_authors: list[str] = []
        all_categories: list[str] = []
        total_citations = 0
        sources_dist: Counter = Counter()
        year_dist: Counter = Counter()

        for p in papers:
            title = p.get("title", "")
            all_title_words.extend(
                w.lower() for w in title.split()
                if len(w) > 3 and w.isalpha()
            )
            all_authors.extend(p.get("authors", []))
            all_categories.extend(
                p.get("categories", p.get("fields_of_study", []))
            )
            total_citations += p.get("citation_count", 0) or 0
            sources_dist[p.get("source", "unknown")] += 1
            year = p.get("year") or p.get("published", "")[:4]
            if year and year.isdigit():
                year_dist[year] += 1

        # Remove common stopwords-like tokens
        stops = {"with", "from", "using", "based", "learning", "model", "approach", "method",
                 "towards", "through", "paper", "network", "data", "system", "neural"}
        filtered_words = [w for w in all_title_words if w not in stops]

        word_freq = Counter(filtered_words).most_common(20)
        author_freq = Counter(all_authors).most_common(10)

        return {
            "top_keywords": [{"keyword": w, "count": c} for w, c in word_freq],
            "top_authors": [{"name": a, "count": c} for a, c in author_freq],
            "top_categories": Counter(all_categories).most_common(10),
            "source_distribution": dict(sources_dist),
            "year_distribution": dict(sorted(year_dist.items())),
            "total_citations": total_citations,
            "avg_citations": total_citations / max(len(papers), 1),
        }

    def _llm_deep_analysis(self, papers: list[dict], user_interest: str) -> dict:
        """LLM-powered deep knowledge graph analysis."""
        llm = LLMClient(
            model=self.llm_config.model,
            base_url=self.llm_config.base_url,
            api_key=self.llm_config.api_key,
        )

        papers_text = "\n---\n".join(
            f"[{i}] {p.get('title', '')}\n"
            f"    作者: {', '.join(p.get('authors', [])[:5])}\n"
            f"    中文摘要: {p.get('summary_cn', '')}\n"
            f"    评分: {p.get('score', 0):.1f}"
            for i, p in enumerate(papers)
        )

        try:
            response = llm.chat_json(
                system_prompt=KG_SYSTEM,
                user_prompt=f"用户兴趣: {user_interest}\n\n论文:\n{papers_text}",
                temperature=0.5,
            )
            return json.loads(response)
        except Exception as e:
            self.log(f"LLM 深度分析失败: {e}")
            return {}
