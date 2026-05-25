"""
arXiv API fetcher — fetches papers from arxiv.org based on categories and search queries.
"""
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone


ARXIV_API_BASE = "http://export.arxiv.org/api/query"


def fetch_arxiv_papers(
    categories: list[str] | None = None,
    search_queries: list[str] | None = None,
    max_results: int = 30,
) -> list[dict]:
    """
    Fetch papers from arXiv.

    Args:
        categories: arXiv categories like ["cs.AI", "cs.CL"]
        search_queries: free-text search terms
        max_results: maximum number of papers per query
    """
    all_papers: list[dict] = []

    queries_to_run: list[str] = []

    if categories:
        for cat in categories:
            queries_to_run.append(f"cat:{cat}")

    if search_queries:
        for q in search_queries:
            encoded = urllib.parse.quote(q)
            queries_to_run.append(f"all:{encoded}")

    if not queries_to_run:
        queries_to_run.append("cat:cs.AI")

    seen_ids: set[str] = set()

    for query in queries_to_run:
        params = urllib.parse.urlencode({
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        })
        url = f"{ARXIV_API_BASE}?{params}"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AcademicPaperRetrieval/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                xml_data = resp.read().decode("utf-8")
        except Exception as e:
            print(f"[arxiv_fetcher] Query failed: {query} — {e}")
            continue

        root = ET.fromstring(xml_data)
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }

        for entry in root.findall("atom:entry", ns):
            paper_id = entry.find("atom:id", ns)
            id_text = paper_id.text.strip() if paper_id is not None else ""

            # Deduplicate
            arxiv_id = id_text.replace("http://arxiv.org/abs/", "").replace("https://arxiv.org/abs/", "")
            if arxiv_id in seen_ids:
                continue
            seen_ids.add(arxiv_id)

            title_el = entry.find("atom:title", ns)
            title = " ".join(title_el.text.split()) if title_el is not None and title_el.text else "Unknown"

            summary_el = entry.find("atom:summary", ns)
            abstract = " ".join(summary_el.text.split()) if summary_el is not None and summary_el.text else ""

            published_el = entry.find("atom:published", ns)
            published = published_el.text.strip() if published_el is not None and published_el.text else ""

            authors = [
                author.find("atom:name", ns).text.strip()
                for author in entry.findall("atom:author", ns)
                if author.find("atom:name", ns) is not None
            ]

            primary_cat_el = entry.find("arxiv:primary_category", ns)
            primary_category = (
                primary_cat_el.attrib.get("term", "") if primary_cat_el is not None else ""
            )

            categories_found = [
                cat_el.attrib.get("term", "")
                for cat_el in entry.findall("arxiv:category", ns)
            ]

            link_el = entry.find("atom:link[@href]", ns) or entry.find("atom:link", ns)
            paper_url = link_el.attrib.get("href", id_text) if link_el is not None else id_text

            all_papers.append({
                "source": "arxiv",
                "arxiv_id": arxiv_id,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "published": published,
                "primary_category": primary_category,
                "categories": categories_found,
                "url": paper_url,
            })

    return all_papers
