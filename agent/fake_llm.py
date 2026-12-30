"""agent/fake_llm.py - a scripted stand-in for the Anthropic client, for tests and the offline UI check.

It mimics `client.beta.messages.create` closely enough for agent/server.py: first turn -> a
tool_use block (chosen by a few keywords), next turn -> a text answer built only from the tool
result it received, ending with a Sources line. It never calls the network. The server uses it
only when AGENT_FAKE_LLM=1 (never set in render.yaml) or when a test injects it.
"""
import json
from types import SimpleNamespace as NS


def _usage(i=50, o=40):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=0, cache_creation_input_tokens=0)


class _Messages:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kw):
        self.owner.calls.append(kw)
        msgs = kw["messages"]
        last = msgs[-1]
        if isinstance(last["content"], list) and last["content"] and last["content"][0].get("type") == "tool_result":
            data = json.loads(last["content"][0]["content"])
            return NS(model=kw["model"], stop_reason="end_turn", usage=_usage(), content=[NS(type="text", text=self._answer(data))])
        q = " ".join(b["text"] for b in last["content"] if b.get("type") == "text").lower() if isinstance(last["content"], list) else last["content"].lower()
        if "2027" in q or "competitor" in q or "forecast" in q:
            return NS(model=kw["model"], stop_reason="end_turn", usage=_usage(),
                      content=[NS(type="text", text="That is not in the data: the dataset ends in Oct 2026 and has no forecasts or competitor prices.\n\nSources: none – the question is outside the dataset.")])
        name, inp = ("rank_dealers", {"sort_by": "gap_try", "order": "desc", "limit": 5})
        if "kadıköy" in q or "kadikoy" in q:
            name, inp = ("district_lookup", {"district": "Kadıköy"})
        return NS(model=kw["model"], stop_reason="tool_use", usage=_usage(),
                  content=[NS(type="tool_use", id="toolu_fake_1", name=name, input=inp,
                              model_dump=lambda **_: {"type": "tool_use", "id": "toolu_fake_1", "name": name, "input": inp})])

    @staticmethod
    def _answer(data):
        src = data.get("source", {})
        if "rows" in data:
            lines = [f"The {len(data['rows'])} dealers with the biggest target − potential gap (test double answer):"]
            lines += [f"- {r['dealer_name']}: gap ₺{r['gap_try'] / 1e6:,.1f} M ({r['gap_pct'] * 100:+.1f}%)" for r in data["rows"]]
            lines.append(f"\nSources: rank_dealers on predictions.csv – sorted by {data['sorted_by']} – {src.get('rows_matched')} dealers matched – {src.get('model_version')}")
            return "\n".join(lines)
        if data.get("status") == "ok" and "dealers" in data:
            names = ", ".join(d["dealer_name"] for d in data["dealers"])
            return (f"{data['district']} has {len(data['dealers'])} dealers: {names}.\n\n"
                    f"Sources: district_lookup on districts.csv – district={data['district']} – {src.get('rows_matched')} rows matched – {src.get('model_version')}")
        return "Not in the data.\n\nSources: none"


class FakeClient:
    def __init__(self):
        self.calls = []
        self.beta = NS(messages=_Messages(self))
