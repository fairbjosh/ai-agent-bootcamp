# === Imports ===
import json, re
from typing import Dict, Any
from model import generate
from tools import list_tool_specs_for_prompt, call_tool
import json
import hashlib
DEBUG_TRANSCRIPT = True  # set True to print the full transcript on finish

# --- JSON sanitization helpers ---
def _cleanup_json_text(txt: str) -> str:
    """
    Normalize common model mistakes:
    - strip code fences/backticks
    - remove leading/trailing prose
    - convert single quotes to double quotes IF it looks like JSON
    - remove trailing commas before ] or }
    """
    s = txt.strip()
    if s.startswith("```"):
        s = s.strip("`")  # drop code fences
    # Heuristic: only swap quotes if we see JSON-ish tokens
    if ("{" in s or "[" in s) and ("'" in s and '"' not in s):
        s = s.replace("'", '"')
    # remove trailing commas: ", ]" or ", }"
    s = s.replace(", ]", " ]").replace(", }", " }")
    return s

def parse_model_json(txt: str):
    """
    Try strict parse; if that fails, try cleanup strategies.
    Returns a Python object or raises.
    """
    import json
    try:
        return json.loads(txt)
    except Exception:
        s = _cleanup_json_text(txt)
        return json.loads(s)


def beautify(output) -> str:
    # If the model already gave us structured data (list/dict), use it directly
    if isinstance(output, (list, dict)):
        data = output
    else:
        # Otherwise try to parse JSON from a string
        try:
            data = json.loads(output)
        except Exception:
            return str(output)

    # Case 1: list of {title, url}
    if isinstance(data, list) and data and isinstance(data[0], dict):
        lines = []
        for i, item in enumerate(data, 1):
            title = item.get("title") or item.get("name") or "Untitled"
            url = item.get("url") or item.get("link") or ""
            lines.append(f"{i}. {title}" + (f" — {url}" if url else ""))
        return "\n".join(lines)

    # Case 2: list of strings
    if isinstance(data, list) and all(isinstance(x, str) for x in data):
        return "\n".join(f"- {x}" for x in data)

    # Fallback: pretty-print other JSON
    return json.dumps(data, indent=2)

# === Globals ===
SYSTEM = (
    "You are a careful AI agent. Work step-by-step, using tools as needed, "
    "and stop when the goal is met. Return STRICTLY ONE JSON OBJECT per reply—"
    "no extra text, no markdown, no code fences.\n"
    "Allowed outputs ONLY:\n"
    '1) {"thought": str, "action": str, "args": object}\n'
    '2) {"final_answer": any}\n'
    "Rules:\n"
    "- 'args' MUST be a JSON object, never a string.\n"
    "- Use only the listed tools. If you see an error listing allowed tools, pick from that list and correct your args.\n"
    "- Do not end with final_answer until all required tools (if any) are completed.\n"
)

TOOL_SPECS = list_tool_specs_for_prompt()
REQUIRED_ACTIONS_TPL = "Required tools before finishing: {required_actions_list}."

PROMPT_TEMPLATE = """
TOOLS AVAILABLE:
{tool_specs}

RULES:
- Think briefly as 'thought'.
- If you need a tool, output JSON with "action" and "args".
- When done, output JSON with only "final_answer".
- No prose, no code blocks.
- {required_actions_text}

TASK: {task}
TRANSCRIPT SO FAR:
{transcript}
"""

JSON_CANDIDATE = re.compile(r"\{.*?\}", re.DOTALL)

# === Functions ===
def ask_model(task: str, transcript: str, required_actions_text: str) -> Dict[str, Any]:
    safe_tool_specs = TOOL_SPECS.replace("{", "{{").replace("}", "}}")
    prompt = PROMPT_TEMPLATE.format(
        tool_specs=safe_tool_specs,
        task=task,
        transcript=transcript,
        required_actions_text=required_actions_text,
    )
    try:
        out = generate(system=SYSTEM, prompt=prompt, json_mode=True)
        data = parse_model_json(out)  # your sanitizing parser from earlier
        if isinstance(data.get("args"), str):
            try:
                parsed = parse_model_json(data["args"])
                if isinstance(parsed, dict):
                    data["args"] = parsed
            except Exception:
                pass
        return data
    except RuntimeError as e:
        # Let run_agent respond nicely to network/availability errors
        return {"error": "MODEL_UNAVAILABLE", "detail": str(e)}

def run_agent(task: str, required_actions=None, max_steps: int = 10) -> str:
    required_actions = required_actions or []
    required_set = set(required_actions)
    done_set = set()

    if required_actions:
        required_actions_text = REQUIRED_ACTIONS_TPL.format(
            required_actions_list=", ".join(required_actions)
        ) + " Do not produce final_answer until ALL are completed."
    else:
        required_actions_text = "If tools are needed, use them before final_answer."

    transcript = ""
    json_error_retries = 0
    MAX_JSON_RETRIES = 2

    # ---- Early-stop trackers (ADD) ----
    seen_pairs = set()            # set of (action, json.dumps(args, sort_keys=True))
    last_obs_fingerprint = None   # md5 of last successful observation
    repeat_streak = 0
    REPEAT_LIMIT = 2              # allow two repeats before stopping

    for step in range(1, max_steps + 1):
        msg = ask_model(task, transcript, required_actions_text)

        # Consolidated error handling: MODEL unavailable or bad JSON
        if "error" in msg:
            if msg.get("error") == "MODEL_UNAVAILABLE":
                return "⚠️ The language model is unreachable (likely no internet or API outage). Please reconnect and run again."

            # JSON parse/format error path with small auto-retry
            if json_error_retries < MAX_JSON_RETRIES:
                json_error_retries += 1
                transcript += (
                    f"\nSTEP {step} OBS: "
                    f"{{\"ok\": false, \"error\": \"Invalid JSON. "
                    f"Return ONE JSON object only with keys thought/action/args OR final_answer.\"}}\n"
                )
                continue
            return f"Agent error at step {step}: {msg['error']}"

        json_error_retries = 0  # reset on success

        # Finalize?
        if "final_answer" in msg:
            if required_set - done_set:
                unmet = ", ".join(sorted(required_set - done_set))
                transcript += (
                    f"\nSTEP {step} MODEL_TRIED_FINALIZE: {json.dumps(msg)}\n"
                    f"STEP {step} OBS: {{\"ok\": false, \"error\": "
                    f"\"Cannot finalize: missing required tools -> {unmet}. Continue.\"}}\n"
                )
                continue
            return beautify(msg["final_answer"])

        action = msg.get("action")
        args = msg.get("args", {})

        # Validate tool name
        from tools import TOOLS  # local import avoids circulars
        allowed_names = set(TOOLS.keys())

        if "action" in msg and (not action or action not in allowed_names):
            bad = action if action else "None"
            transcript += (
                f"\nSTEP {step} OBS: {{\"ok\": false, \"error\": "
                f"\"Unknown or missing tool '{bad}'. "
                f"Use one of: {sorted(list(allowed_names))}.\"}}\n"
            )
            continue

        if not action:
            transcript += (
                f"\nSTEP {step} OBS: {{\"ok\": false, \"error\": "
                f"\"Missing 'action'. Provide a valid tool call.\"}}\n"
            )
            continue

        # ---- Early-stop: repeated intent (ADD) ----
        args_key = json.dumps(args, sort_keys=True)
        pair = (action, args_key)
        if pair in seen_pairs:
            repeat_streak += 1
        else:
            repeat_streak = 0
            seen_pairs.add(pair)

        if repeat_streak >= REPEAT_LIMIT:
            return f"Stopped early: model repeated the same action/args {REPEAT_LIMIT + 1} times in a row."

        # Execute tool with one retry on failure
        obs = call_tool(action, args)
        if not obs.get("ok"):
            # Give the model a concrete, actionable error
            transcript += (
                f"\nSTEP {step} MODEL: {json.dumps(msg)}\n"
                f"STEP {step} OBS: {json.dumps({'ok': False, 'error': obs.get('error', 'tool failed'), 'hint': 'Check args match schema and try again.'})}\n"
            )
            # Allow the loop to continue so the model can correct args/tool
            continue

        # ---- Early-stop: repeated observation (ADD) ----
        obs_key = json.dumps(obs, sort_keys=True)
        obs_hash = hashlib.md5(obs_key.encode("utf-8")).hexdigest()
        if last_obs_fingerprint == obs_hash:
            repeat_streak += 1
        else:
            repeat_streak = 0
            last_obs_fingerprint = obs_hash

        if repeat_streak >= REPEAT_LIMIT:
            return "Stopped early: tool produced the same observation repeatedly (no progress)."

        # Success path
        done_set.add(action)
        transcript += (
            f"\nSTEP {step} MODEL: {json.dumps(msg)}\n"
            f"STEP {step} OBS: {json.dumps(obs)}\n"
        )

        # Optional debug prints
        # print(transcript)  # DEBUG
        if DEBUG_TRANSCRIPT:
            print("\n--- TRANSCRIPT DEBUG ---\n", transcript)

    return "Max steps reached without final_answer."

# ============================================
# Agent Test B — recall from vector memory
# ============================================
if __name__ == "__main__":
    task = (
        "Use memory.vector.search to retrieve the most relevant notes for "
        "'what are the basics of structured cabling?' filtered by tag 'cabling'. "
        "Return the top 3 results as a JSON array with just their 'text'."
    )
    print(
        run_agent(
            task,
            required_actions=["memory.vector.search"],
            max_steps=6,
        )
    )






