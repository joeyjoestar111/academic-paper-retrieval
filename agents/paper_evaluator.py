"""
Agent 3: PaperEvaluatorAgent — 使用 LLM 对论文进行相关性评分和中文摘要生成。

职责：
  - 根据用户兴趣对每篇论文打分（1-10）
  - 生成中文摘要（3-5句话）
  - 筛选高于阈值的论文进入后续流程
"""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from agents.base import BaseAgent
from config import LLMConfig, PipelineContext
from llm import LLMClient


EVALUATOR_SYSTEM = """你是一个学术论文评审专家。根据用户的研究兴趣，对论文进行严格的评分和摘要。

输出严格JSON格式：
{
  "score": 7.5,
  "relevance": "high/medium/low",
  "summary_cn": "用3-5句中文总结论文核心贡献和方法...",
  "reason": "为什么这篇论文与用户兴趣相关或不相关"
}

评分标准：
- 9-10: 高度相关，核心贡献直接对应用户兴趣方向
- 7-8: 相关，方法论或应用场景与用户兴趣有明确交集
- 5-6: 部分相关，有一定参考价值但非核心方向
- 3-4: 弱相关，仅涉及边缘概念
- 1-2: 不相关

请用中文撰写 summary_cn 和 reason。"""


class PaperEvaluatorAgent(BaseAgent):
    """Agent 3: LLM 驱动的论文评分与摘要。"""

    def __init__(
        self,
        llm_config: LLMConfig,
        min_score: float = 5.0,
        max_workers: int = 5,
    ):
        super().__init__("PaperEvaluator", llm_config)
        self.min_score = min_score
        self.max_workers = max_workers

    def run(self, context: PipelineContext) -> PipelineContext:
        papers = context.raw_papers
        if not papers:
            self.log("没有论文需要评估")
            context.scored_papers = []
            return context

        self.log(f"开始评估 {len(papers)} 篇论文...")

        scored: list[dict] = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._evaluate_one, p, context.user_interest): i
                for i, p in enumerate(papers)
            }
            for future in tqdm(
                as_completed(futures), total=len(futures),
                desc="[PaperEvaluator] 评估中", unit="篇"
            ):
                try:
                    result = future.result()
                    if result and result.get("score", 0) >= self.min_score:
                        scored.append(result)
                except Exception as e:
                    self.log(f"评估论文失败: {e}")

        scored.sort(key=lambda x: x.get("score", 0), reverse=True)
        self.log(f"评分完成: {len(scored)} 篇论文通过阈值 ({self.min_score})")

        context.scored_papers = scored
        return context

    def _evaluate_one(self, paper: dict, user_interest: str) -> dict | None:
        llm = LLMClient(
            model=self.llm_config.model,
            base_url=self.llm_config.base_url,
            api_key=self.llm_config.api_key,
        )

        user_prompt = f"""用户研究兴趣：
{user_interest}

论文信息：
- 标题: {paper.get('title', 'Unknown')}
- 作者: {', '.join(paper.get('authors', [])[:5])}
- 摘要: {paper.get('abstract', '无摘要')[:1500]}
- 来源: {paper.get('source', '')}
- 分类: {paper.get('categories', paper.get('fields_of_study', []))}

请评估这篇论文。"""

        try:
            response = llm.chat_json(
                system_prompt=EVALUATOR_SYSTEM,
                user_prompt=user_prompt,
                temperature=0.3,
            )
            result = json.loads(response)
        except Exception:
            return None

        paper["score"] = result.get("score", 0)
        paper["relevance"] = result.get("relevance", "unknown")
        paper["summary_cn"] = result.get("summary_cn", "")
        paper["eval_reason"] = result.get("reason", "")
        return paper
