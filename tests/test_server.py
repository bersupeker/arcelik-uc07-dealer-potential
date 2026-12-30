"""Server tests with a mocked LLM client - no network, no spend."""
import base64
import json
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

import agent.server as srv
from agent.fake_llm import FakeClient

AUTH = {"Authorization": "Basic " + base64.b64encode(b"grader:secret-pw").decode()}


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_USERNAME", "grader")
    monkeypatch.setenv("APP_PASSWORD", "secret-pw")
    monkeypatch.setattr(srv, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(srv, "_CAP_FILE", str(tmp_path / "daily.json"))
    srv._hits.clear()
    fake = FakeClient()
    monkeypatch.setattr(srv, "_client", fake)
    return fake


@pytest.fixture
def client():
    return TestClient(srv.app)


def test_login_required(client):
    assert client.get("/").status_code == 401
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401
    bad = {"Authorization": "Basic " + base64.b64encode(b"grader:wrong").decode()}
    assert client.get("/", headers=bad).status_code == 401
    r = client.get("/", headers=AUTH)
    assert r.status_code == 200 and "Dealer Potential" in r.text
    assert client.get("/healthz").json() == {"ok": True}


def test_login_not_configured(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "")
    assert client.get("/", headers=AUTH).status_code == 503


def test_chat_answer_with_tools_and_sources(client, env):
    r = client.post("/api/chat", headers=AUTH, json={"message": "Which 5 dealers have the biggest target gap?", "filters": {"province": "İstanbul"}})
    out = r.json()
    assert r.status_code == 200 and "Sources:" in out["answer"]
    assert out["tool_calls"][0]["tool"] == "rank_dealers" and out["tool_calls"][0]["rows_matched"] == 120
    sent = env.calls[0]
    assert sent["max_tokens"] <= 1200 and "Dashboard filters currently set" in sent["messages"][0]["content"][1]["text"]
    assert all(c["max_tokens"] <= 1200 for c in env.calls)


def test_message_cap(client):
    r = client.post("/api/chat", headers=AUTH, json={"message": "x" * 1001})
    assert r.status_code == 413


def test_rate_limit(client):
    codes = [client.post("/api/chat", headers=AUTH, json={"message": "competitor prices?"}).status_code for _ in range(21)]
    assert codes[:20] == [200] * 20 and codes[20] == 429


def test_daily_cap(client, monkeypatch):
    monkeypatch.setattr(srv, "DAILY_REQUEST_CAP", 2)
    codes = [client.post("/api/chat", headers=AUTH, json={"message": "competitor prices?"}) for _ in range(3)]
    assert [c.status_code for c in codes] == [200, 200, 429]
    assert codes[2].json()["error"] == "daily limit reached"


def test_usage_logged(client, tmp_path):
    client.post("/api/chat", headers=AUTH, json={"message": "Which dealers have the biggest gap?"})
    line = json.loads((tmp_path / "usage.jsonl").read_text().splitlines()[-1])
    assert line["usage"]["input_tokens"] > 0 and line["tool_calls"] == ["rank_dealers"]


class LoopingClient:
    """Always asks for another tool call - the server must stop at 6 and force a final answer."""
    def __init__(self):
        self.calls = []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        u = NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        if kw["tool_choice"]["type"] == "none":
            return NS(model=kw["model"], stop_reason="end_turn", usage=u, content=[NS(type="text", text="done. Sources: model_info")])
        tu = NS(type="tool_use", id=f"t{len(self.calls)}", name="model_info", input={},
                model_dump=lambda **_: {"type": "tool_use", "id": "t", "name": "model_info", "input": {}})
        return NS(model=kw["model"], stop_reason="tool_use", usage=u, content=[tu])


def test_tool_call_cap(monkeypatch):
    lc = LoopingClient()
    out = srv.answer_question("loop forever", [], {}, client=lc)
    assert len(out["tool_calls"]) == 6 and lc.calls[-1]["tool_choice"] == {"type": "none"}
    assert out["answer"].startswith("done")


def test_no_key_means_503(client, monkeypatch):
    monkeypatch.setattr(srv, "_client", None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_FAKE_LLM", raising=False)
    assert client.post("/api/chat", headers=AUTH, json={"message": "hi"}).status_code == 503


def test_unknown_tool_args_rejected():
    assert "error" in srv.run_tool("rank_dealers", {"sort_by": "gap_try", "sql": "drop table"})
    assert "error" in srv.run_tool("exec_python", {})
