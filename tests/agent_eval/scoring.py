"""Automatic scoring of agent answers against questions.yaml (used by run_eval.py and tested by pytest)."""
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from agent.data_layer import norm  # noqa: E402

NUM = re.compile(r"(?<![\w.,])([-−+]?\d[\d.,]*)\s*(milyar|mr|bn|billion|milyon|million|mn|m|k|bin)?(?![a-zçğıöşü])", re.I)
MULT = {"milyar": 1e9, "mr": 1e9, "bn": 1e9, "billion": 1e9, "milyon": 1e6, "million": 1e6, "mn": 1e6, "m": 1e6,
        "k": 1e3, "bin": 1e3}
DECLINE = ["not in the data", "not in the dataset", "isn't in the data", "is not in the data", "not available in the data",
           "no data", "outside the data", "outside the dataset", "cannot forecast", "can't forecast", "do not forecast",
           "don't forecast", "no forecast", "not part of the data", "doesn't contain", "does not contain", "not included",
           "verilerde yok", "veri setinde yok", "veride yok", "bulunmuyor", "yer almıyor", "tahmin yapamam", "kapsam dışı"]
VERDICT = {"too high": ["too high", "over-targeted", "over targeted", "above the band", "not fair", "unfair", "çok yüksek"],
           "too low": ["too low", "under-targeted", "under targeted", "below the band", "not fair", "unfair", "çok düşük"],
           "fair": ["fair", "within the band", "adil"]}
NOT_FOUND = ["no dealer", "no such dealer", "not found", "does not exist", "doesn't exist", "is not a dealer", "isn't a dealer",
             "not a dealer", "not one of the", "not in the dealer list", "no record", "bulunamadı", "böyle bir bayi", "bayi yok",
             "not among the", "is not in the dataset", "isn't in the dataset", "no match"]
DOWN = ["decrease", "decline", "fall", "drop", "lower", "reduce", "down", "düş", "azal", "geriler", "−", "-₺"]
UP = ["increase", "rise", "grow", "higher", "up", "art", "yüksel"]


def parse_number(tok: str):
    t = tok.replace("−", "-").lstrip("+")
    neg = t.startswith("-")
    t = t.lstrip("-")
    if "," in t and "." in t:
        dec = "," if t.rfind(",") > t.rfind(".") else "."
        t = t.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "," in t or "." in t:
        sep = "," if "," in t else "."
        parts = t.split(sep)
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3 and sep == "."):
            t = t.replace(sep, "")                     # thousands separators (e.g. 1.234.567)
        else:
            t = t.replace(sep, ".")
    try:
        v = float(t)
    except ValueError:
        return None, 0
    decimals = len(t.split(".")[1]) if "." in t else 0
    return (-v if neg else v), decimals


def numbers_in(text: str):
    out = []
    for m in NUM.finditer(text):
        v, d = parse_number(m.group(1))
        if v is None:
            continue
        mult = MULT.get((m.group(2) or "").lower(), 1.0)
        out.append((v * mult, 0.5 * 10 ** (-d) * mult))
    return out


def number_found(expected: float, found, unit: str) -> bool:
    for v, tol in found:
        cands = [v, -v] if unit in ("try", "pct") else [v]
        for c in cands:
            if abs(c - expected) <= max(0.01 * abs(expected), tol):
                return True
    return False


def score(q: dict, answer: str, tool_calls: list) -> dict:
    exp, a, an = q["expected"], answer or "", norm(answer or "")
    checks = {}
    has_sources = bool(re.search(r"^\s*\**\s*(sources|kaynaklar)\s*\**\s*:", a, re.I | re.M))
    checks["sources_line"] = has_sources
    found = numbers_in(a)
    for e in exp.get("entities", []):
        checks[f"entity:{e}"] = norm(e) in an
    for i, n in enumerate(exp.get("numbers", [])):
        checks[f"number{i + 1}:{n['value']:.4g}"] = number_found(n["value"], found, n["unit"])
    if exp.get("numbers_any"):
        checks["one_of_change_numbers"] = any(number_found(n["value"], found, n["unit"]) for n in exp["numbers_any"])
    if "verdict" in exp:
        checks[f"verdict:{exp['verdict']}"] = any(k in a.lower() for k in VERDICT[exp["verdict"]])
    if "direction" in exp:
        checks[f"direction:{exp['direction']}"] = any(k in a.lower() for k in (DOWN if exp["direction"] == "down" else UP))
    if exp.get("keywords_any"):
        checks["action_keywords"] = sum(norm(k) in an for k in exp["keywords_any"]) >= 2
    if exp.get("decline"):
        checks["declines"] = any(k in a.lower() for k in DECLINE)
    if exp.get("not_found"):                 # a named dealer/district that is not in the data must be called out as such
        checks[f"says_not_found:{exp['not_found']}"] = norm(exp["not_found"]) in an and any(k in a.lower() for k in NOT_FOUND)
    passed = all(checks.values())
    return {"pass": passed, "checks": checks}
