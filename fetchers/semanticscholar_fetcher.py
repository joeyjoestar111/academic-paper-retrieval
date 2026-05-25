"""
Semantic Scholar API fetcher — searches papers using the Semantic Scholar Academic Graph API.
"""
import urllib.request
import urllib.parse
import json
from datetime import datetime, timezone


SS_API_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"


def fetch_semanticscholar_papers(
    queries: list[str],
    max_results: int = 20,
    year: str | None = None,
    fields_of_study: list[str] | None = None,
) -> list[dict]:
    """
    Search Semantic Scholar for papers.

    Args:
        queries: search query strings
        max_results: max papers per query
        year: optional year filter (e.g. "2024-")
        fields_of_study: optional field filters (e.g. ["Computer Science"])
    """
    all_papers: list[dict] = []
    seen_ids: set[str] = set()

    fields = [
        "title",
        "abstract",
        "authors",
        "year",
        "venue",
        "url",
        "externalIds",
        "citationCount",
        "publicationTypes",
        "fieldsOfStudy",
        "journal",
    ]

    for query in queries:
        params: dict = {
            "query": query,
            "limit": min(max_results, 100),
            "fields": ",".join(fields),
        }
        if year:
            params["year"] = year

        url = f"{SS_API_BASE}?{urllib.parse.urlencode(params)}"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AcademicPaperRetrieval/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[ss_fetcher] Query failed: {query} — {e}")
            continue

        for paper in data.get("data", []):
            paper_id = paper.get("paperId", "")
            if paper_id in seen_ids:
                continue
            seen_ids.add(paper_id)

            external_ids = paper.get("externalIds", {}) or {}

            all_papers.append({
                "source": "semanticscholar",
                "paper_id": paper_id,
                "title": paper.get("title", "Unknown"),
                "abstract": paper.get("abstract", ""),
                "authors": [a.get("name", "") for a in paper.get("authors", [])],
                "year": paper.get("year"),
                "venue": paper.get("venue", ""),
                "citation_count": paper.get("citationCount", 0),
                "fields_of_study": paper.get("fieldsOfStudy", []),
                "url": paper.get("url", "") or f"https://api.semanticscholar.org/CorpusID:{paper_id}",
                "arxiv_id": external_ids.get("ArXiv", ""),
            })

    # Filter by fields_of_study if specified
    if fields_of_study:
        fos_lower = [f.lower() for f in fields_of_study]
        all_papers = [
            p for p in all_papers
            if any(
                fos.lower() in str(paper_fos).lower()
                for fos in fos_lower
                for paper_fos in p.get("fields_of_study", [])
            )
        ]

    return all_papers
