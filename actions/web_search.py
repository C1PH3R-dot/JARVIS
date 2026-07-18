#web_search.py
import json
import re
import sys
from pathlib import Path

def _get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


BASE_DIR        = _get_base_dir()
API_CONFIG_PATH = BASE_DIR / "config" / "api_keys.json"


def _get_api_key() -> str:
    with open(API_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["gemini_api_key"]


def _gemini_search(query: str) -> str:
    from google import genai

    client   = genai.Client(api_key=_get_api_key())
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=query,
        config={"tools": [{"google_search": {}}]},
    )

    text = ""
    for part in response.candidates[0].content.parts:
        if hasattr(part, "text") and part.text:
            text += part.text

    text = text.strip()
    if not text:
        raise ValueError("Gemini returned an empty response.")
    return text


def _ddg_search(query: str, max_results: int = 6) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS

    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title":   r.get("title",  ""),
                "snippet": r.get("body",   ""),
                "url":     r.get("href",   ""),
            })
    return results


def _format_ddg(query: str, results: list[dict]) -> str:
    if not results:
        return f"No results found for: {query}"

    lines = [f"Search results for: {query}\n"]
    for i, r in enumerate(results, 1):
        if r.get("title"):   lines.append(f"{i}. {r['title']}")
        if r.get("snippet"): lines.append(f"   {r['snippet']}")
        if r.get("url"):     lines.append(f"   {r['url']}")
        lines.append("")
    return "\n".join(lines).strip()


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def _extract_min_words(query: str) -> int | None:
    match = re.search(r"(\d+)\s*words?", query, flags=re.IGNORECASE)
    if match:
        return max(50, int(match.group(1)))
    return None


def _looks_like_report_request(query: str) -> bool:
    lowered = query.lower()
    report_terms = (
        "report", "essay", "article", "write about", "write a report",
        "make report", "research writeup", "summary", "introduce", "explore",
    )
    return any(term in lowered for term in report_terms)


def _fallback_structured_report(query: str, target_words: int) -> str:
    topic = re.sub(
        r"^(write|make|create|generate|draft|prepare)\s+(a\s+)?(structured\s+)?(report|essay|article|write-up)\s+(about|on|for)\s+",
        "",
        query,
        flags=re.IGNORECASE,
    ).strip(" .") or query.strip(" .")

    title = f"Report on {topic.title()}"
    introduction = (
        f"Introduction\n"
        f"{topic.title()} is a topic worth examining because it affects practical decisions, long-term planning, and the way people understand related problems. "
        f"A clear report should explain the main idea, show why it matters, and connect the topic to realistic examples. "
        f"This introduction frames the subject so the reader knows what is being discussed and why it deserves attention."
    )
    body = (
        f"Body\n"
        f"The first point is that {topic} should be considered in terms of its core definition, its main components, and the conditions that shape it. "
        f"The second point is that a practical understanding comes from examples, common use cases, and the most important relationships around the subject. "
        f"The third point is that limitations, trade-offs, and future possibilities help complete the picture and make the report more useful. "
        f"Together these ideas create a balanced explanation instead of a short summary that misses important context."
    )
    conclusion = (
        f"Conclusion\n"
        f"In conclusion, {topic} is best understood through a structured explanation that includes definition, context, significance, and practical implications. "
        f"A complete report should not stop at a brief mention; it should connect the topic to real-world meaning and end with a clear takeaway. "
        f"This closing section reinforces the main idea and leaves the reader with a coherent final view of the subject."
    )

    report = "\n\n".join([title, introduction, body, conclusion])
    if _word_count(report) < target_words:
        report += (
            f"\n\nAdditional context: {topic.title()} can also be examined from historical, technical, and practical angles, "
            f"which helps the report remain complete, readable, and appropriately detailed for the requested length."
        )
    return report


def _structured_report(query: str) -> str:
    from or_client import client

    target_words = _extract_min_words(query) or 200
    system = (
        "You are a research writer. Keep the same language as the user's request. "
        f"Write at least {target_words} words and do not produce fewer. "
        "Use a clear report format with: Title, Introduction, Body, and Conclusion. "
        "Use short headings or paragraphs, not a flat paragraph dump. "
        "Do not mention the word count."
    )
    prompt = (
        f"Write a structured report about the topic below. "
        f"Make it informative, coherent, and complete.\n\nTopic: {query}"
    )

    report = client.chat(prompt, system=system, temperature=0.5)
    if _word_count(report) < target_words:
        report = client.chat(
            f"Expand the following report to at least {target_words} words while preserving its structure, intro, body, and conclusion.\n\n{report}",
            system=system,
            temperature=0.4,
        )
    if _word_count(report) < target_words:
        report = _fallback_structured_report(query, target_words)
    return report

def _compare(items: list[str], aspect: str) -> str:
    query = (
        f"Compare {', '.join(items)} in terms of {aspect}. "
        "Give specific facts and data."
    )
    try:
        return _gemini_search(query)
    except Exception as e:
        print(f"[WebSearch] ⚠️ Gemini compare failed: {e} — falling back to DDG")

    # DDG fallback: fetch results per item and merge
    all_results: dict[str, list] = {}
    for item in items:
        try:
            all_results[item] = _ddg_search(f"{item} {aspect}", max_results=3)
        except Exception:
            all_results[item] = []

    lines = [f"Comparison — {aspect.upper()}", "─" * 40]
    for item in items:
        lines.append(f"\n▸ {item}")
        for r in all_results.get(item, [])[:2]:
            if r.get("snippet"):
                lines.append(f"  • {r['snippet']}")
    return "\n".join(lines)

def web_search(
    parameters:     dict,
    response=None,
    player=None,
    session_memory=None,
) -> str:
    params = parameters or {}
    query  = params.get("query", "").strip()
    mode   = params.get("mode",  "search").lower().strip()
    items  = params.get("items", [])
    aspect = params.get("aspect", "general").strip() or "general"

    if not query and not items:
        return "Please provide a search query, sir."

    if items and mode != "compare":
        mode = "compare"

    if player:
        player.write_log(f"[Search] {query or ', '.join(items)}")

    print(f"[WebSearch] 🔍 Query: {query!r}  Mode: {mode}")
    if mode == "compare" and items:
        return _compare(items, aspect)

    if query and _looks_like_report_request(query):
        try:
            result = _structured_report(query)
            print("[WebSearch] ✅ Structured report generated.")
            return result
        except Exception as e:
            print(f"[WebSearch] ⚠️ Report generation failed ({e}) — falling back to search.")

    try:
        from or_client import client
        result = client.chat(
            query,
            system=(
                "You are a web search assistant. Answer factually and concisely. "
                "If the user asks for a report or essay, provide a structured answer with a clear introduction, body, and conclusion."
            )
        )
        print("[WebSearch] ✅ OpenRouter OK.")
        return result
    except Exception as e:
        print(f"[WebSearch] ⚠️ OpenRouter failed ({e}) — trying DDG...")
        results = _ddg_search(query)
        result  = _format_ddg(query, results)
        print(f"[WebSearch] ✅ DDG: {len(results)} result(s).")
        return result
