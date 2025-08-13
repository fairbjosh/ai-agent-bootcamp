# ============================================
# tools.py — Tools callable by the agent
# Phase 1 (core tools) + Phase 2 (vector memory)
# ============================================

# ---------- [1] IMPORTS ----------
from dataclasses import dataclass
from typing import Callable, Dict, Any, Tuple
import os, time, json
import requests
from bs4 import BeautifulSoup

from model import embed_text  # used by legacy in-memory write (kept), not required for vector tools
from memory import save_vector_note, search_vector_notes  # Phase 2 vector memory

AGENT_STUB = os.getenv("AGENT_STUB", "0") == "1"

# ---------- [2] IN-MEMORY NOTES (Phase 1 simple memory) ----------
MEMORY: list[str] = []

# ---------- [3] TOOL STRUCT ----------
@dataclass
class Tool:
    name: str
    description: str
    schema: Dict[str, str]
    fn: Callable[[Dict[str, Any]], Tuple[bool, Dict[str, Any]]]


# ============================================
# Core tools
# ============================================

# ---------- [4] CALCULATOR ----------
def calculator(args: Dict[str, Any]):
    expr = args.get("expression", "")
    if not expr or any(c not in "0123456789+-*/(). " for c in expr):
        return False, {"error": "Invalid or empty expression."}
    try:
        result = eval(expr, {"__builtins__": {}})
        return True, {"result": result}
    except Exception as e:
        return False, {"error": str(e)}

# ---------- [5] SIMPLE MEMORY.WRITE / .SEARCH (Phase 1 demo) ----------
def memory_write(args: Dict[str, Any]):
    note = args.get("note", "").strip()
    if not note:
        return False, {"error": "note is required"}
    MEMORY.append(note)
    return True, {"saved": note, "count": len(MEMORY)}

def memory_search(args: Dict[str, Any]):
    q = args.get("query", "").lower().strip()
    hits = [m for m in MEMORY if q in m.lower()]
    return True, {"matches": hits[:5]}

# ---------- [6] WEB.SEARCH ----------
def web_search(args: Dict[str, Any]):
    # Optional stub mode
    if AGENT_STUB:
        return True, {"results": [
            {"title": "Low Voltage Wiring Basics — Offline Stub", "url": "https://example.com/low-voltage-basics"},
            {"title": "Structured Cabling 101 — Offline Stub", "url": "https://example.com/structured-cabling-101"},
        ][: int(args.get("k", 2) or 2)]}

    q = args.get("query", "").strip()
    k = int(args.get("k", 3) or 3)
    if not q:
        return False, {"error": "query is required"}
    try:
        r = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": q},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        soup = BeautifulSoup(r.text, "html.parser")
        items = []
        for a in soup.select(".result__a"):
            href = a.get("href")
            title = a.get_text(" ", strip=True)
            if href and href.startswith("http"):
                items.append({"title": title, "url": href})
                if len(items) >= k:
                    break
        if not items:
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.startswith("http"):
                    title = a.get_text(" ", strip=True)[:80] or href
                    items.append({"title": title, "url": href})
                    if len(items) >= k:
                        break
        return True, {"results": items}
    except Exception as e:
        return False, {"error": str(e)}

# ---------- [7] WEB.SCRAPE ----------
def web_scrape(args: Dict[str, Any]):
    if AGENT_STUB:
        return True, {"title": "Offline Stub Page",
                      "content": "Offline stub: Cat6/Cat6a/fiber, <=50V, NEC/OSHA, labeling, testing."}
    url = args.get("url", "").strip()
    if not url.startswith("http"):
        return False, {"error": "Valid 'url' is required"}
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "lxml")
        title = (soup.title.get_text(strip=True) if soup.title else url)[:200]
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = " ".join(" ".join(paras).split())
        if not text:
            return False, {"error": "No readable text found"}
        return True, {"title": title, "content": text[:8000]}
    except Exception as e:
        return False, {"error": str(e)}

# ---------- [8] SUMMARIZE.TEXT ----------
def summarize_text(args: Dict[str, Any]):
    if AGENT_STUB:
        return True, {"summary": "- Offline bullet 1\n- Offline bullet 2\n- Offline bullet 3\n- Offline bullet 4\n- Offline bullet 5"}
    text = args.get("text", "").strip()
    if not text:
        return False, {"error": "text is required"}
    try:
        from model import generate
        summary = generate(
            system="You compress long technical text into 5 concise bullet points for a busy professional.",
            prompt=f"Summarize in 5 bullets, no fluff:\n\n{text[:7000]}",
            json_mode=False,
        )
        return True, {"summary": summary}
    except Exception as e:
        return False, {"error": f"summarizer failed: {e}"}


# ============================================
# Phase 2 — Vector memory tools (Chroma via memory.py)
# ============================================

# ---------- [9] MEMORY.VECTOR.WRITE ----------
def memory_vector_write(args: Dict[str, Any]):
    """
    Args:
      text: str (required)
      tag:  str (optional)
    """
    text = (args.get("text") or "").strip()
    tag  = (args.get("tag")  or "").strip() or None
    if not text:
        return False, {"error": "text is required"}
    try:
        info = save_vector_note(text, tag=tag)
        if not info.get("ok"):
            return False, {"error": info.get("error", "unknown error")}
        return True, {"id": info["id"], "saved": True, "tag": info["tag"], "count": info["count"]}
    except Exception as e:
        return False, {"error": f"vector write failed: {e}"}

# ---------- [10] MEMORY.VECTOR.SEARCH ----------
def memory_vector_search(args: Dict[str, Any]):
    """
    Args:
      query: str (required)
      k:     int (optional, default 5)
      tag:   str (optional)
    """
    query = (args.get("query") or "").strip()
    k     = int(args.get("k", 5) or 5)
    tag   = (args.get("tag") or "").strip() or None
    if not query:
        return False, {"error": "query is required"}
    try:
        hits = search_vector_notes(query, k=k, tag=tag)
        if hits and isinstance(hits[0], dict) and hits[0].get("ok") is False:
            return False, {"error": hits[0].get("error", "search error")}
        return True, {"results": hits}
    except Exception as e:
        return False, {"error": f"vector search failed: {e}"}


# ============================================
# Registry + dispatcher
# ============================================

# ---------- [11] TOOL REGISTRY ----------
TOOLS: Dict[str, Tool] = {
    "calculator": Tool(
        name="calculator",
        description="Evaluate basic arithmetic. Args: {expression:str}.",
        schema={"expression": "str"},
        fn=calculator,
    ),
    "memory.write": Tool(
        name="memory.write",
        description="Save a short note. Args: {note:str}.",
        schema={"note": "str"},
        fn=memory_write,
    ),
    "memory.search": Tool(
        name="memory.search",
        description="Search saved notes by substring. Args: {query:str}.",
        schema={"query": "str"},
        fn=memory_search,
    ),
    "web.search": Tool(
        name="web.search",
        description="Search the web and return top links. Args: {query:str, k:int (optional)}",
        schema={"query": "str"},
        fn=web_search,
    ),
    "web.scrape": Tool(
        name="web.scrape",
        description="Fetch a web page and return {title, content}. Args: {url:str}",
        schema={"url": "str"},
        fn=web_scrape,
    ),
    "summarize.text": Tool(
        name="summarize.text",
        description="Summarize long text into 5 bullets. Args: {text:str}",
        schema={"text": "str"},
        fn=summarize_text,
    ),
    "memory.vector.write": Tool(
        name="memory.vector.write",
        description="Store a long-term memory embedding. Args: {text:str, tag?:str}.",
        schema={"text": "str"},
        fn=memory_vector_write,
    ),
    "memory.vector.search": Tool(
        name="memory.vector.search",
        description="Search long-term memory via embeddings. Args: {query:str, k?:int, tag?:str}.",
        schema={"query": "str"},
        fn=memory_vector_search,
    ),
}

# ---------- [12] PROMPT SPECS ----------
def list_tool_specs_for_prompt() -> str:
    lines = []
    for t in TOOLS.values():
        lines.append(f"- {t.name}: {t.description} Schema={t.schema}")
    return "\n".join(lines)

# ---------- [13] DISPATCH ----------
def call_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name not in TOOLS:
        return {"ok": False, "error": f"Unknown tool '{name}'"}
    tool = TOOLS[name]
    for k in tool.schema.keys():
        if k not in args:
            return {"ok": False, "error": f"Missing arg '{k}' for tool {name}"}
    ok, payload = tool.fn(args)
    return {"ok": ok, **payload}
