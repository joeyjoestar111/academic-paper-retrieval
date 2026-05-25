"""
Agent 1: QueryPlannerAgent — 解析用户兴趣，生成优化的多维搜索策略。

职责：
  - 解析用户的自然语言研究兴趣描述
  - 生成关键词搜索查询（用于 Semantic Scholar）
  - 推断相关的 arXiv 分类
  - 输出结构化的搜索计划
"""
import json
from agents.base import BaseAgent
from config import LLMConfig, PipelineContext
from llm import LLMClient


QUERY_PLANNER_SYSTEM = """你是一个学术文献检索专家。用户会用自然语言描述自己的研究兴趣，你需要：
1. 提取核心研究主题
2. 为每个主题生成 3-5 个精确的英文搜索关键词组合（用于 Semantic Scholar 等学术搜索引擎）
3. 推断最相关的 arXiv 分类（如 cs.AI, cs.CL, cs.LG, cs.CV, stat.ML 等）

输出严格JSON格式：
{
  "topics": ["主题1", "主题2", ...],
  "search_queries": ["query1", "query2", ...],
  "arxiv_categories": ["cs.AI", "cs.CL", ...]
}

规则：
- search_queries 必须是高质量的英文搜索词，适合学术搜索引擎，数量5-10个
- arxiv_categories 严格从 arXiv 官方分类列表中选择（以 cs. 或 stat. 开头为主）
- topics 用中文简短概括核心方向"""


class QueryPlannerAgent(BaseAgent):
    """Agent 1: 将用户兴趣转化为结构化搜索计划。"""

    def __init__(self, llm_config: LLMConfig):
        super().__init__("QueryPlanner", llm_config)

    def run(self, context: PipelineContext) -> PipelineContext:
        self.log("分析用户研究兴趣，生成搜索计划...")

        if not context.user_interest.strip():
            self.log("用户兴趣为空，使用默认搜索策略")
            context.search_queries = ["artificial intelligence", "machine learning"]
            context.arxiv_categories = ["cs.AI", "cs.LG"]
            return context

        llm = LLMClient(
            model=self.llm_config.model,
            base_url=self.llm_config.base_url,
            api_key=self.llm_config.api_key,
        )

        if llm.available:
            try:
                response = llm.chat_json(
                    system_prompt=QUERY_PLANNER_SYSTEM,
                    user_prompt=f"以下是我的研究兴趣描述：\n\n{context.user_interest}\n\n请生成搜索计划。",
                    temperature=0.3,
                )
                plan = json.loads(response)
            except Exception as e:
                self.log(f"LLM 调用失败: {e}，回退到关键词提取")
                plan = self._fallback_plan(context.user_interest)
        else:
            self.log("LLM 不可用（无 API key），使用关键词提取回退方案")
            plan = self._fallback_plan(context.user_interest)

        context.search_queries = plan.get("search_queries", [])
        context.arxiv_categories = plan.get("arxiv_categories", [])

        self.log(f"生成 {len(context.search_queries)} 个搜索查询, "
                 f"{len(context.arxiv_categories)} 个 arXiv 分类")
        self.log(f"搜索查询: {context.search_queries[:5]}...")
        self.log(f"arXiv 分类: {context.arxiv_categories}")

        return context

    # 中英文常见研究领域关键词映射
    _DOMAIN_KEYWORDS = {
        "大语言模型": "large language model",
        "大模型": "large language model",
        "推理": "reasoning",
        "推理优化": "inference optimization",
        "agent": "agent",
        "智能体": "agent",
        "多模态": "multimodal",
        "多模态学习": "multimodal learning",
        "机器学习": "machine learning",
        "深度学习": "deep learning",
        "自然语言处理": "natural language processing",
        "计算机视觉": "computer vision",
        "强化学习": "reinforcement learning",
        "扩散模型": "diffusion model",
        "知识图谱": "knowledge graph",
        "图神经网络": "graph neural network",
        "联邦学习": "federated learning",
        "对比学习": "contrastive learning",
        "自监督学习": "self-supervised learning",
        "迁移学习": "transfer learning",
        "元学习": "meta learning",
        "生成对抗网络": "generative adversarial network",
        "transformer": "transformer",
        "注意力机制": "attention mechanism",
        "预训练": "pretraining",
        "微调": "fine-tuning",
        "对齐": "alignment",
        "安全": "safety",
        "可解释性": "explainability",
        "代码生成": "code generation",
        "文本生成": "text generation",
        "语音识别": "speech recognition",
        "图像生成": "image generation",
        "检索增强": "retrieval augmented",
        "向量数据库": "vector database",
    }

    _CATEGORY_MAP = {
        "large language model": ["cs.CL", "cs.AI"],
        "reasoning": ["cs.AI", "cs.LG"],
        "agent": ["cs.AI", "cs.MA"],
        "multimodal": ["cs.CV", "cs.AI", "cs.CL"],
        "machine learning": ["cs.LG"],
        "deep learning": ["cs.LG"],
        "natural language processing": ["cs.CL"],
        "computer vision": ["cs.CV"],
        "reinforcement learning": ["cs.LG", "cs.AI"],
        "diffusion model": ["cs.CV", "cs.LG"],
        "knowledge graph": ["cs.AI", "cs.IR"],
        "graph neural network": ["cs.LG"],
        "federated learning": ["cs.LG", "cs.DC"],
        "code generation": ["cs.SE", "cs.AI"],
        "safety": ["cs.AI", "cs.CR"],
    }

    def _fallback_plan(self, interest_text: str) -> dict:
        """Keyword-based extraction when LLM is unavailable, with Chinese→English mapping."""
        text_lower = interest_text.lower()
        matched_queries: list[str] = []
        matched_categories: set[str] = set()
        matched_topics: list[str] = []

        for cn_keyword, en_query in self._DOMAIN_KEYWORDS.items():
            if cn_keyword in interest_text or cn_keyword.lower() in text_lower:
                matched_queries.append(en_query)
                matched_topics.append(cn_keyword)
                for cat in self._CATEGORY_MAP.get(en_query, ["cs.AI"]):
                    matched_categories.add(cat)

        if not matched_queries:
            matched_queries = ["machine learning", "deep learning"]
            matched_topics = ["机器学习"]
            matched_categories = {"cs.AI", "cs.LG"}

        return {
            "topics": matched_topics[:5],
            "search_queries": matched_queries[:8],
            "arxiv_categories": list(matched_categories)[:5],
        }
