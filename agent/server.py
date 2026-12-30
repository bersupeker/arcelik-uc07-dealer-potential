"""
agent/server.py - one FastAPI app that serves the dashboard and the dealer agent (phase 3).

Routes (all behind HTTP Basic auth, user/password from APP_USERNAME / APP_PASSWORD):
  GET  /            -> dashboard/index.html
  POST /api/chat    -> {"message": str, "history": [...], "filters": {...}}  ->  answer + tool calls + sources
  GET  /healthz     -> {"ok": true}   (no auth, no data - for the host's health check)

The Anthropic API key is read from the ANTHROPIC_API_KEY env var on the server only; the
browser never sees it and never calls Anthropic. Cost guards: max_tokens <= 1200 per reply,
<= 6 tool calls per question, message <= 1,000 characters, 20 requests/min per IP, and a daily
request cap (DAILY_REQUEST_CAP, default 300). Token usage is logged per request to logs/usage.jsonl.

Run locally:  .venv/bin/uvicorn agent.server:app --port 8000      (reads .env)
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"), override=False)

from agent.data_layer import get_data_layer  # noqa: E402
from agent.prompts import SYSTEM_PROMPT, TOOL_NAMES, TOOLS  # noqa: E402

MODEL_NAME = os.environ.get("MODEL_NAME", "claude-sonnet-5-5")
MAX_TOKENS = min(int(os.environ.get("MAX_TOKENS", "1200")), 1200)
MAX_TOOL_CALLS = 6
MAX_MESSAGE_CHARS = 1000
RATE_LIMIT_PER_MIN = 20
DAILY_REQUEST_CAP = int(os.environ.get("DAILY_REQUEST_CAP", "300"))
LOG_DIR = os.environ.get("LOG_DIR", os.path.join(ROOT, "logs"))
os.makedirs(LOG_DIR, exist_ok=True)

# per-model request settings: keep thinking off so short replies fit in 1,200 tokens
FALLBACK_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-fable-5")
if MODEL_NAME.startswith("claude-sonnet-5-5"):
    MODEL_KW = {"thinking": {"type": "between_tools"}, "output_config": {"effort": "medium"}}
elif MODEL_NAME.startswith("claude-haiku-5-5"):
    MODEL_KW = {"thinking": {"type": "disabled"}, "output_config": {"effort": "medium"}}
else:
    MODEL_KW = {"output_config": {"effort": "low"}}
if MODEL_NAME.startswith(FALLBACK_MODELS):          # server-side refusal fallback (beta), routed by category
    MODEL_KW |= {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

app = FastAPI(title="Arçelik dealer agent", docs_url=None, redoc_url=None, openapi_url=None)
security = HTTPBasic(realm="Arcelik dealer dashboard")


def require_login(creds: HTTPBasicCredentials = Depends(security)):
    user, pw = os.environ.get("APP_USERNAME", ""), os.environ.get("APP_PASSWORD", "")
    if not user or not pw:
        raise HTTPException(503, "Login is not configured on the server (set APP_USERNAME / APP_PASSWORD).")
    ok = secrets.compare_digest(creds.username.encode(), user.encode()) and secrets.compare_digest(creds.password.encode(), pw.encode())
    if not ok:
        raise HTTPException(401, "Wrong username or password", headers={"WWW-Authenticate": 'Basic realm="Arcelik dealer dashboard"'})
    return creds.username


# ---------------------------------------------------------------- rate limit + daily cap
_lock = threading.Lock()
_hits: dict[str, deque] = defaultdict(deque)
_CAP_FILE = os.path.join(LOG_DIR, "daily_count.json")


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def check_rate(ip: str, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    with _lock:
        q = _hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_MIN:
            return False
        q.append(now)
        return True


def take_daily_slot() -> bool:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _lock:
        try:
            data = json.load(open(_CAP_FILE, encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if data.get("date") != today:
            data = {"date": today, "count": 0}
        if data["count"] >= DAILY_REQUEST_CAP:
            return False
        data["count"] += 1
        json.dump(data, open(_CAP_FILE, "w", encoding="utf-8"))
        return True


def log_usage(entry: dict):
    with _lock, open(os.path.join(LOG_DIR, "usage.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- LLM client (overridable in tests)
_client = None


def get_client():
    global _client
    if _client is None and os.environ.get("AGENT_FAKE_LLM") == "1":     # offline UI check only - never in production
        from agent.fake_llm import FakeClient
        _client = FakeClient()
    if _client is None:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise HTTPException(503, "The agent is not configured on the server (ANTHROPIC_API_KEY missing).")
        import anthropic
        _client = anthropic.Anthropic(api_key=key, max_retries=2, timeout=60.0)
    return _client


# ---------------------------------------------------------------- tools
def run_tool(name: str, args: dict) -> dict:
    if name not in TOOL_NAMES:
        return {"error": f"unknown tool {name}"}
    dl = get_data_layer()
    schema = next(t for t in TOOLS if t["name"] == name)["input_schema"]
    unknown = set(args) - set(schema["properties"])
    if unknown:
        return {"error": f"unknown argument(s) {sorted(unknown)} for {name}"}
    try:
        if name == "rank_dealers":
            f = {k: args[k] for k in ("province", "district", "segment", "tier", "dealer_type", "model_flag", "rule_flag") if k in args}
            return dl.rank_dealers(args.get("sort_by", "gap_try"), args.get("order", "desc"), args.get("limit", 10), **f)
        return getattr(dl, name)(**args)
    except (TypeError, ValueError, KeyError) as e:
        return {"error": f"{name} failed: {e}"}


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[dict] = Field(default_factory=list)
    filters: dict = Field(default_factory=dict)


def _block_dict(b):
    """Assistant content block -> plain dict for the next request."""
    return b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else dict(b)


def answer_question(msg: str, history: list[dict], filters: dict, client=None) -> dict:
    client = client or get_client()
    messages = []
    for h in history[-6:]:                                     # short text-only memory of the panel
        if h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str) and h["content"].strip():
            messages.append({"role": h["role"], "content": h["content"][:2000]})
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    user_blocks = [{"type": "text", "text": msg}]
    active = {k: v for k, v in (filters or {}).items() if v not in (None, "", [])}
    if active:
        user_blocks.append({"type": "text", "text": "[Dashboard filters currently set: "
                            + ", ".join(f"{k}={v}" for k, v in sorted(active.items()))
                            + ". Use them only if I refer to these/current/selected dealers.]"})
    messages.append({"role": "user", "content": user_blocks})

    calls, usage, stops = [], {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                                "cache_creation_input_tokens": 0}, []
    final_text, served_model = "", MODEL_NAME
    for _ in range(MAX_TOOL_CALLS + 2):
        no_more_tools = len(calls) >= MAX_TOOL_CALLS
        resp = client.beta.messages.create(
            model=MODEL_NAME, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT, tools=TOOLS, messages=messages,
            cache_control={"type": "ephemeral"}, tool_choice={"type": "none"} if no_more_tools else {"type": "auto"},
            **MODEL_KW)
        served_model = getattr(resp, "model", MODEL_NAME)
        for k in usage:
            usage[k] += int(getattr(resp.usage, k, 0) or 0)
        stops.append(resp.stop_reason)
        if resp.stop_reason == "refusal":
            final_text = "I can't help with that request. Sources: none."
            break
        tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        if resp.stop_reason != "tool_use" or not tool_uses:
            final_text = text
            break
        messages.append({"role": "assistant", "content": [_block_dict(b) for b in resp.content]})
        results = []
        for tu in tool_uses:
            if len(calls) >= MAX_TOOL_CALLS:
                out = {"error": f"tool call limit ({MAX_TOOL_CALLS}) reached - answer with the results you already have"}
            else:
                out = run_tool(tu.name, dict(tu.input or {}))
                src = out.get("source", {}) if isinstance(out, dict) else {}
                calls.append({"tool": tu.name, "input": dict(tu.input or {}), "ok": "error" not in out,
                              "status": out.get("status", "error" if "error" in out else "ok"),
                              "rows_matched": src.get("rows_matched"), "source": src})
            results.append({"type": "tool_result", "tool_use_id": tu.id,
                            "content": json.dumps(out, ensure_ascii=False, default=str), "is_error": "error" in out})
        messages.append({"role": "user", "content": results})
    if not final_text:
        final_text = "I could not finish this answer within the tool-call limit. Sources: " + \
                     (", ".join(c["tool"] for c in calls) or "none")
    return {"answer": final_text, "tool_calls": calls, "usage": usage, "model": served_model, "stop_reasons": stops}


# ---------------------------------------------------------------- routes
@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi import Response
    return Response(status_code=204)


@app.get("/", dependencies=[Depends(require_login)])
def dashboard():
    return FileResponse(os.path.join(ROOT, "dashboard", "index.html"), media_type="text/html")


@app.post("/api/chat")
def chat(body: ChatIn, request: Request, user: str = Depends(require_login)):
    if len(body.message) > MAX_MESSAGE_CHARS:
        raise HTTPException(413, f"Message too long: max {MAX_MESSAGE_CHARS} characters.")
    ip = client_ip(request)
    if not check_rate(ip):
        raise HTTPException(429, f"Too many requests: max {RATE_LIMIT_PER_MIN} per minute.")
    if not take_daily_slot():
        return JSONResponse({"error": "daily limit reached", "answer": "Daily limit reached – the agent will be back tomorrow (UTC)."},
                            status_code=429)
    t0 = time.time()
    try:
        out = answer_question(body.message.strip(), body.history, body.filters)
    except HTTPException:
        raise
    except Exception as e:  # anthropic.APIError and friends - keep details server-side
        log_usage({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "error": type(e).__name__,
                   "detail": str(e)[:300], "model": MODEL_NAME})
        raise HTTPException(502, "The language model is unavailable right now. Please try again.")
    log_usage({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "user": user,
               "ip_hash": hashlib.sha256(ip.encode()).hexdigest()[:12], "model": out["model"],
               "question_chars": len(body.message), "tool_calls": [c["tool"] for c in out["tool_calls"]],
               "iterations": len(out["stop_reasons"]), "usage": out["usage"], "latency_s": round(time.time() - t0, 2)})
    return out
