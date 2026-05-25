"""
Agent 4: ReportGeneratorAgent — 基于评分论文生成综合性学术简报。

职责：
  - 对高评分论文进行主题聚类
  - 生成结构化的 Markdown 报告（含研究概览、论文列表、跨论文洞察）
  - 支持保存到文件
"""
import json
import os
from datetime import datetime, timezone
from agents.base import BaseAgent
from config import LLMConfig, PipelineContext
from llm import LLMClient


REPORT_SYSTEM = """你是一个学术情报分析师。基于一系列与用户研究兴趣高度相关的论文，生成一份专业的学术简报。

输出严格JSON格式：
{
  "overview_cn": "用2-3句话概括今日论文的整体趋势和亮点...",
  "theme_analysis": [
    {
      "theme": "主题名称",
      "summary": "该主题下的关键进展...",
      "papers": ["paper_index_1", "paper_index_2"]
    }
  ],
  "highlight_papers": [
    {
      "title": "论文标题",
      "why_important": "为什么值得关注",
      "key_contribution": "核心贡献"
    }
  ],
  "cross_trends": "跨论文的共同趋势或方法论迁移...",
  "suggested_reading_order": ["paper_index_1", "paper_index_2", ...]
}

请使用中文撰写所有文本内容。paper_index 指论文在输入中的序号（从0开始）。"""


class ReportGeneratorAgent(BaseAgent):
    """Agent 4: 综合报告生成。"""

    def __init__(self, llm_config: LLMConfig, top_n: int = 15):
        super().__init__("ReportGenerator", llm_config)
        self.top_n = top_n

    def run(self, context: PipelineContext) -> PipelineContext:
        papers = context.scored_papers[:self.top_n]
        if not papers:
            self.log("没有论文可生成报告")
            context.final_report = "# 学术论文检索报告\n\n暂无符合条件的论文。"
            return context

        self.log(f"基于前 {len(papers)} 篇论文生成报告...")

        llm = LLMClient(
            model=self.llm_config.model,
            base_url=self.llm_config.base_url,
            api_key=self.llm_config.api_key,
        )

        # Build paper list for LLM
        papers_text = "\n---\n".join(
            f"[{i}] 标题: {p.get('title', '')}\n"
            f"    作者: {', '.join(p.get('authors', [])[:3])}\n"
            f"    评分: {p.get('score', 0):.1f}/10\n"
            f"    中文摘要: {p.get('summary_cn', '')}\n"
            f"    来源: {p.get('source', '')} | URL: {p.get('url', '')}\n"
            f"    引用数: {p.get('citation_count', 'N/A')}"
            for i, p in enumerate(papers)
        )

        try:
            response = llm.chat_json(
                system_prompt=REPORT_SYSTEM,
                user_prompt=f"用户兴趣: {context.user_interest}\n\n论文列表:\n{papers_text}",
                temperature=0.5,
            )
            report_data = json.loads(response)
        except Exception as e:
            self.log(f"LLM 报告生成失败: {e}")
            report_data = self._fallback_report(papers)

        report = self._render_markdown(report_data, papers, context)
        context.final_report = report
        self.log(f"报告生成完成 ({len(report)} 字符)")
        return context

    def _render_markdown(
        self, data: dict, papers: list[dict], context: PipelineContext
    ) -> str:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        lines = [
            f"# 学术论文检索日报",
            f"**日期**: {today}  |  **论文数**: {len(context.scored_papers)} 篇  |  **检索查询**: {len(context.search_queries)} 个",
            "",
            "---",
            "",
            "## 今日概览",
            "",
            data.get("overview_cn", ""),
            "",
            "---",
            "",
            "## 主题分析",
            "",
        ]

        for t in data.get("theme_analysis", []):
            lines.append(f"### {t.get('theme', '')}")
            lines.append(f"{t.get('summary', '')}")
            indices = t.get("papers", [])
            if indices:
                lines.append("相关论文：")
                for idx in indices:
                    if isinstance(idx, int) and idx < len(papers):
                        p = papers[idx]
                        lines.append(f"- [{p.get('title', '')[:80]}]({p.get('url', '')}) "
                                     f"⭐{p.get('score', 0):.1f}")
            lines.append("")

        lines.extend([
            "---",
            "",
            "## 重点论文推荐",
            "",
        ])

        for hp in data.get("highlight_papers", [])[:5]:
            lines.append(f"### {hp.get('title', '')}")
            lines.append(f"- **为什么重要**: {hp.get('why_important', '')}")
            lines.append(f"- **核心贡献**: {hp.get('key_contribution', '')}")
            lines.append("")

        lines.extend([
            "---",
            "",
            "## 高评分论文列表",
            "",
        ])

        for i, p in enumerate(papers):
            lines.append(f"### {i + 1}. {p.get('title', 'Unknown')}")
            lines.append(f"- **评分**: ⭐{p.get('score', 0):.1f}/10  |  "
                         f"**来源**: {p.get('source', '')}  |  "
                         f"**引用**: {p.get('citation_count', 'N/A')}")
            lines.append(f"- **作者**: {', '.join(p.get('authors', [])[:5])}")
            lines.append(f"- **中文摘要**: {p.get('summary_cn', '无')}")
            lines.append(f"- **链接**: [{p.get('url', '#')}]({p.get('url', '#')})")
            lines.append("")

        if data.get("cross_trends"):
            lines.extend([
                "---",
                "",
                "## 跨论文趋势观察",
                "",
                data["cross_trends"],
                "",
            ])

        if data.get("suggested_reading_order"):
            lines.extend([
                "---",
                "",
                "## 推荐阅读顺序",
                "",
            ])
            for rank, idx in enumerate(data["suggested_reading_order"][:10], 1):
                if isinstance(idx, int) and idx < len(papers):
                    p = papers[idx]
                    lines.append(f"{rank}. [{p.get('title', '')[:100]}]({p.get('url', '')}) — ⭐{p.get('score', 0):.1f}")
            lines.append("")

        lines.extend([
            "---",
            "",
            f"*报告由 Multi-Agent 学术论文检索系统自动生成 | {today}*",
        ])

        return "\n".join(lines)

    def _fallback_report(self, papers: list[dict]) -> dict:
        return {
            "overview_cn": f"今日共检索到 {len(papers)} 篇相关论文，涵盖多个研究方向。",
            "theme_analysis": [],
            "highlight_papers": [
                {
                    "title": p.get("title", ""),
                    "why_important": "评分较高",
                    "key_contribution": p.get("summary_cn", ""),
                }
                for p in papers[:3]
            ],
            "cross_trends": "",
            "suggested_reading_order": list(range(min(5, len(papers)))),
        }

    @staticmethod
    def save_report(report: str, output_dir: str = "./output"):
        os.makedirs(output_dir, exist_ok=True)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        path = os.path.join(output_dir, f"report_{today}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"[ReportGenerator] 报告已保存到 {path}")
        return path
