#!/usr/bin/env python3
"""
Multi-Agent 学术论文检索系统

基于 iDeer 项目架构设计的 multi-agent 论文检索与推荐系统，
包含 5 个协作 Agent：

  Agent 1 — QueryPlannerAgent:     用户兴趣 → 搜索策略
  Agent 2 — PaperFetcherAgent:      多源抓取（arXiv + Semantic Scholar）
  Agent 3 — PaperEvaluatorAgent:    LLM 评分 + 中文摘要生成
  Agent 4 — ReportGeneratorAgent:   综合学术简报
  Agent 5 — KnowledgeGraphAgent:    知识图谱 + 趋势分析

使用示例:
  python main.py --interest "我对大型语言模型的推理优化和agent技术感兴趣"
  python main.py --interest-file ./my_interest.txt --output-dir ./results --min-score 6.0
"""
import argparse
import os
import sys
import json
from datetime import datetime, timezone

from config import load_dotenv, LLMConfig, PipelineContext
from agents.query_planner import QueryPlannerAgent
from agents.paper_fetcher import PaperFetcherAgent
from agents.paper_evaluator import PaperEvaluatorAgent
from agents.report_generator import ReportGeneratorAgent
from agents.knowledge_graph import KnowledgeGraphAgent


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Multi-Agent 学术论文检索系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --interest "large language model reasoning and agent"
  python main.py --interest "计算机视觉中的扩散模型" --min-score 7.0 --arxiv-max 50
  python main.py --interest-file ./research_interest.txt --output-dir ./output
        """,
    )

    # 用户兴趣
    interest_group = parser.add_mutually_exclusive_group(required=True)
    interest_group.add_argument(
        "--interest", "-i", type=str,
        help="研究兴趣描述（自然语言，中英文均可）",
    )
    interest_group.add_argument(
        "--interest-file", "-f", type=str,
        help="从文件读取研究兴趣描述",
    )

    # LLM 配置
    parser.add_argument("--model", type=str, default=os.getenv("MODEL_NAME", "gpt-4o-mini"))
    parser.add_argument("--base-url", type=str, default=os.getenv("BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", type=str, default=os.getenv("API_KEY", ""))
    parser.add_argument("--temperature", type=float, default=float(os.getenv("TEMPERATURE", "0.3")))

    # 检索配置
    parser.add_argument("--arxiv-max", type=int, default=int(os.getenv("ARXIV_MAX_RESULTS", "30")),
                        help="arXiv 最大抓取数")
    parser.add_argument("--ss-max", type=int, default=int(os.getenv("SEMANTIC_SCHOLAR_MAX_RESULTS", "20")),
                        help="Semantic Scholar 最大抓取数")
    parser.add_argument("--min-score", type=float, default=5.0,
                        help="论文最低评分阈值 (1-10)")

    # 输出配置
    parser.add_argument("--output-dir", type=str, default=os.getenv("OUTPUT_DIR", "./output"),
                        help="输出目录")
    parser.add_argument("--save-json", action="store_true",
                        help="同时保存 JSON 格式结果")
    parser.add_argument("--skip-kg", action="store_true",
                        help="跳过知识图谱分析")
    parser.add_argument("--skip-eval", action="store_true",
                        help="跳过 LLM 评分（仅抓取和报告）")
    parser.add_argument("--skip-report", action="store_true",
                        help="跳过报告生成")

    args = parser.parse_args()

    # --- Load user interest ---
    if args.interest:
        user_interest = args.interest
    else:
        with open(args.interest_file, "r", encoding="utf-8") as f:
            user_interest = f.read()

    if not user_interest.strip():
        print("错误: 研究兴趣描述为空")
        sys.exit(1)

    # --- Build config ---
    llm_config = LLMConfig(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
    )

    # --- Validate LLM availability ---
    print("=" * 60)
    print("Multi-Agent 学术论文检索系统")
    print("=" * 60)
    print(f"模型: {llm_config.model}")
    print(f"API: {llm_config.base_url}")
    print(f"研究兴趣: {user_interest[:100]}{'...' if len(user_interest) > 100 else ''}")
    print("=" * 60)

    if not llm_config.api_key:
        print("\n⚠️  未设置 API_KEY，LLM 评估和报告生成将跳过。仅执行抓取。\n")
        args.skip_eval = True
        args.skip_report = True
        args.skip_kg = True

    # Test LLM
    if not args.skip_eval:
        try:
            from llm import LLMClient
            test_client = LLMClient(llm_config.model, llm_config.base_url, llm_config.api_key)
            test_client.chat("你是一个助手", "回复'OK'", temperature=0.1)
            print("LLM 连接测试: ✓ 正常\n")
        except Exception as e:
            print(f"LLM 连接测试: ✗ 失败 — {e}")
            print("将跳过所有 LLM 相关步骤\n")
            args.skip_eval = True
            args.skip_report = True
            args.skip_kg = True

    # --- Initialize pipeline context ---
    context = PipelineContext(user_interest=user_interest)

    # --- Build agent pipeline ---
    agents = []

    # Agent 1: Query Planner
    agents.append(("1. 查询规划", QueryPlannerAgent(llm_config)))

    # Agent 2: Paper Fetcher
    agents.append(("2. 论文抓取", PaperFetcherAgent(
        llm_config, arxiv_max=args.arxiv_max, ss_max=args.ss_max)))

    # Agent 3: Paper Evaluator (optional)
    if not args.skip_eval:
        agents.append(("3. 论文评估", PaperEvaluatorAgent(
            llm_config, min_score=args.min_score)))
    else:
        # Without evaluation, copy raw papers to scored
        print("\n[跳过] 论文评估（--skip-eval）\n")

    # Agent 4: Report Generator (optional)
    if not args.skip_report:
        agents.append(("4. 报告生成", ReportGeneratorAgent(llm_config)))
    else:
        print("[跳过] 报告生成（--skip-report）\n")

    # Agent 5: Knowledge Graph (optional)
    if not args.skip_kg:
        agents.append(("5. 知识图谱", KnowledgeGraphAgent(llm_config)))
    else:
        print("[跳过] 知识图谱（--skip-kg）\n")

    # --- Execute pipeline ---
    print(f"\n启动 Pipeline ({len(agents)} 个 Agent):\n")

    for step_name, agent in agents:
        print(f"\n{'─' * 50}")
        print(f"▶ {step_name} — {agent.name}")
        print(f"{'─' * 50}")
        try:
            context = agent.run(context)
        except Exception as e:
            print(f"✗ {step_name} 执行失败: {e}")
            import traceback
            traceback.print_exc()

    # --- Handle skip-eval path ---
    if args.skip_eval:
        context.scored_papers = [
            {**p, "score": p.get("citation_count", 0) or 0, "summary_cn": (p.get("abstract") or "")[:200]}
            for p in context.raw_papers
        ]
        context.scored_papers.sort(key=lambda x: x.get("score", 0), reverse=True)

    # --- Save outputs ---
    os.makedirs(args.output_dir, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Save report
    if context.final_report:
        report_path = os.path.join(args.output_dir, f"report_{today}.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(context.final_report)
        print(f"\n✓ 报告已保存: {report_path}")

    # Save JSON
    if args.save_json:
        json_path = os.path.join(args.output_dir, f"papers_{today}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "user_interest": user_interest,
                "date": today,
                "search_queries": context.search_queries,
                "arxiv_categories": context.arxiv_categories,
                "paper_count": len(context.raw_papers),
                "scored_count": len(context.scored_papers),
                "papers": context.scored_papers,
                "knowledge_graph": {
                    k: v for k, v in context.knowledge_graph.items()
                    if k != "llm_analysis"
                },
            }, f, ensure_ascii=False, indent=2)
        print(f"✓ JSON 已保存: {json_path}")

        if context.knowledge_graph.get("llm_analysis"):
            kg_json_path = os.path.join(args.output_dir, f"knowledge_graph_{today}.json")
            with open(kg_json_path, "w", encoding="utf-8") as f:
                json.dump(context.knowledge_graph["llm_analysis"], f, ensure_ascii=False, indent=2)
            print(f"✓ 知识图谱已保存: {kg_json_path}")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("执行摘要")
    print("=" * 60)
    print(f"  搜索查询数:    {len(context.search_queries)}")
    print(f"  抓取论文数:    {len(context.raw_papers)}")
    print(f"  评分通过数:    {len(context.scored_papers)} (阈值≥{args.min_score})")
    if context.scored_papers:
        top_score = context.scored_papers[0].get("score", 0)
        print(f"  最高评分:      {top_score:.1f}/10")
        print(f"  平均评分:      {sum(p.get('score', 0) for p in context.scored_papers) / len(context.scored_papers):.1f}/10")
    print(f"  输出目录:      {os.path.abspath(args.output_dir)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
