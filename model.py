# ================================
# model.py  (corrected)
# ================================

# Toggle stub mode only if you want offline fake responses
STUB_MODE = False  # leave False for real API calls

# --- Imports ---
import os, time
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, RateLimitError, APITimeoutError, APIStatusError

# Optional env toggle: $env:AGENT_STUB="1" to force stub mode
AGENT_STUB = os.getenv("AGENT_STUB", "0") == "1"

# --- Env & client (globals) ---
load_dotenv()
_API_KEY = os.getenv("OPENAI_API_KEY")
if not _API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found in .env")

_client = OpenAI(api_key=_API_KEY)
DEFAULT_MODEL = "gpt-4o-mini"

# Embedding model for vector memory
EMBED_MODEL = "text-embedding-3-small"

# --- Embeddings helper (used by tools.py) ---
def embed_text(text: str) -> list[float]:
    """Return a single embedding vector for the given text."""
    resp = _client.embeddings.create(model=EMBED_MODEL, input=text)
    return resp.data[0].embedding

# --- Chat completion wrapper with retries ---
def generate(
    prompt: str,
    system: str = "You are a concise, helpful assistant.",
    model: str = DEFAULT_MODEL,
    timeout: int = 15,
    json_mode: bool = False,
    retries: int = 2,
    backoff: float = 1.5,
) -> str:
    # Stub mode (optional)
    if STUB_MODE or AGENT_STUB:
        print("⚠️ Running in STUB MODE — no OpenAI call made.")
        return '{"final_answer": "[offline stub] Model disabled (AGENT_STUB/STUB_MODE)."}'

    params = dict(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        timeout=timeout,
    )
    if json_mode:
        params["response_format"] = {"type": "json_object"}

    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = _client.chat.completions.create(**params)
            return resp.choices[0].message.content.strip()
        except (APIConnectionError, APITimeoutError, APIStatusError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(backoff ** attempt)
                continue
            raise RuntimeError("Network error reaching OpenAI API.") from e
        except RateLimitError as e:
            raise RuntimeError("Rate limit or quota issue with the OpenAI API.") from e
        except Exception as e:
            raise RuntimeError(f"Model error: {e}") from e
