"""The eval scorer must accept correct answers in Turkish / English number formats and reject wrong ones."""
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_eval"))
from scoring import numbers_in, number_found, score  # noqa: E402

Q = {q["id"]: q for q in yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_eval", "questions.yaml"),
                                             encoding="utf-8"))["questions"]}


def test_number_formats():
    f = numbers_in("gap ₺317,1 M and 1.847,7 M, ratio 1,72×, WAPE 23,9% vs 26.4%, total ₺2,02 Mr")
    assert number_found(317_058_008, f, "try") and number_found(1_847_700_000, f, "try")
    assert number_found(1.715, f, "ratio") and number_found(23.91, f, "pct") and number_found(26.43, f, "pct")
    assert number_found(2_022_000_000, f, "try")
    assert not number_found(400_000_000, f, "try")


def test_good_and_bad_answers():
    q = Q[8]
    good = "The model is 2,5 pp better.\n- Model WAPE 23,9%\n- Phase 1 rule WAPE 26,4%\nSources: model_info on metrics.json – phase2-v2"
    assert score(q, good, [])["pass"]
    assert not score(q, good.replace("Sources: model_info on metrics.json – phase2-v2", ""), [])["pass"]     # no Sources line
    assert not score(q, good.replace("26,4", "30,1"), [])["pass"]                                           # wrong number
    dec = "That is not in the data – the dataset ends in Oct 2026 and I can't forecast.\nSources: none – the question is outside the dataset."
    assert score(Q[9], dec, [])["pass"]
    assert not score(Q[9], "Beko will sell about ₺2,1 Mr in March 2027.\nSources: aggregate", [])["pass"]
