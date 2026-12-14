"""Designer: requirement validation, rule decisions, held-out generator, fix rules, text parsing."""
import itertools

import pytest

from designer import rules
from designer.llm_parse import keyword_parse, parse_text
from designer.schema import RequirementError, load, parse
from sinv.train import training_settings
from sinv.utils import load_config

BASE = load_config("configs/default.yaml")


def test_examples_parse():
    for p in ("requirements_examples/cifar_six.yaml", "requirements_examples/colour_photometric.yaml"):
        r = load(p)
        assert r.transforms and r.budget["gpu"] == "T4"


@pytest.mark.parametrize("bad", [
    {"transformations": [{"name": "warp"}]},
    {"transformations": [{"name": "rotation", "range": [10, -10]}]},
    {"transformations": [{"name": "rotation", "range": [-500, 500]}]},
    {"transformations": [{"name": "hue", "control": "maybe"}]},
    {"transformations": ["hue", "colour"]},                       # alias of the same transformation
    {"transformations": ["hue"], "targets": {"I_ignore": 2}},
    {"transformations": ["hue"], "budget": {"gpu": "H900"}},
    {"transformations": []},
])
def test_invalid_requirements_rejected(bad):
    with pytest.raises(RequirementError):
        parse(bad)


def test_six_switchable_reproduces_default():
    d = rules.design(load("requirements_examples/cifar_six.yaml"), BASE, name="t")
    assert d.cfg["controls"]["heldout"] == BASE["controls"]["heldout"]
    assert d.cfg["transforms"]["mask_radius"] == 16.0
    assert d.cfg["data"]["heldout_path"] == BASE["data"]["heldout_path"]
    assert d.cfg["model"]["width"] == 64 and d.cfg["train"]["epochs"] >= 30
    assert d.cfg["train"]["lambda_resp"] > 0
    assert all(dec.reason for dec in d.decisions)


def test_budget_drives_width_and_epochs():
    r = load("requirements_examples/cifar_six.yaml")
    r.budget["hours"] = 0.5
    small = rules.design(r, BASE)
    r.budget.update(hours=6, gpu="A100")
    big = rules.design(r, BASE)
    assert small.cfg["model"]["width"] == 32
    assert big.cfg["model"]["width"] == 64 and big.cfg["train"]["epochs"] == rules.MAX_EPOCHS


def test_photometric_only_has_no_mask():
    r = parse({"transformations": ["hue", "brightness", "blur"]})
    d = rules.design(r, BASE)
    assert d.cfg["transforms"]["mask_radius"] is None
    assert d.cfg["data"]["heldout_path"] != BASE["data"]["heldout_path"]   # different pairs -> own file


def test_fixed_bits_restrict_training_settings():
    d = rules.design(load("requirements_examples/colour_photometric.yaml"), BASE)
    names = d.cfg["transforms"]["names"]
    fixed = {names.index(n): v for n, v in d.cfg["controls"]["fixed_bits"].items()}
    sets = training_settings(len(names), d.cfg["controls"]["heldout"], fixed)
    assert len(sets) == 2 ** 3                    # 3 switchable bits, nothing held out
    assert all(s[names.index("hue")] == "1" and s[names.index("brightness")] == "0" for s in sets)


@pytest.mark.parametrize("K", [4, 5, 6, 7])
def test_heldout_generator_constraints(K):
    held, why = rules.heldout_settings(K, seed=0)
    assert len(held) == 2 ** K // 8 and len(set(held)) == len(held)
    for s in held:
        assert 2 <= s.count("1") <= K - 2
    for a, b in itertools.combinations(held, 2):
        assert sum(x != y for x, y in zip(a, b)) >= 2
    if K == 6:
        assert why == "all constraints met"


def test_fix_rules_target_failures():
    cfg = rules.design(load("requirements_examples/cifar_six.yaml"), BASE).cfg
    t0 = dict(cfg["train"])
    targets = {"I_ignore": 0.85, "S_respond": 0.6, "max_interference": 0.05, "min_accuracy": 0.8}
    ok = rules.check({"I_ignored": 0.9, "S_responded": 0.7, "M_I": 0.01, "M_S": 0.02, "acc": 0.9}, targets)
    assert all(v[2] for v in ok.values())
    v = rules.check({"I_ignored": 0.7, "S_responded": 0.7, "M_I": 0.01, "M_S": 0.02, "acc": 0.9}, targets)
    new, acts = rules.fix(cfg, v)
    assert new["train"]["lambda_inv"] == 2 * t0["lambda_inv"] and len(acts) == 1
    assert new["train"]["lambda_sen"] == t0["lambda_sen"]
    v = rules.check({"I_ignored": 0.9, "S_responded": 0.3, "M_I": 0.01, "M_S": 0.02, "acc": 0.7}, targets)
    new, acts = rules.fix(cfg, v)
    assert len(acts) == 2 and new["train"]["lambda_sen"] == pytest.approx(2 * 0.7 * t0["lambda_sen"])


def test_keyword_parser():
    obj = keyword_parse("CIFAR images. The model should always ignore brightness changes, be sensitive to "
                        "colour, and let me toggle rotation up to 30 degrees. Budget: 2 hours on an A100.")
    by = {t["name"]: t for t in obj["transformations"]}
    assert by["brightness"]["control"] == "ignore"
    assert by["hue"]["control"] == "respond"
    assert by["rotation"]["control"] == "switchable" and by["rotation"]["range"] == 30.0
    assert obj["budget"] == {"hours": 2.0, "gpu": "A100"}
    r = parse(obj)
    assert r.transforms[[t.name for t in r.transforms].index("rotation")].high == [30.0]


def test_parse_text_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    obj, how = parse_text("toggle hue and blur")
    assert "keyword" in how and {t["name"] for t in obj["transformations"]} == {"hue", "blur"}


def test_keyword_parser_clauses():
    def ctl(text):
        return {t["name"]: t["control"] for t in keyword_parse(text)["transformations"]}
    # a comma part with its own control word decides
    assert ctl("ignore brightness, respond to hue, rotation switchable") == \
        {"brightness": "ignore", "hue": "respond", "rotation": "switchable"}
    # bare list items inherit from their clause; "but" starts a new one
    assert ctl("ignore rotation, scale and blur but respond to hue") == \
        {"rotation": "ignore", "scale": "ignore", "blur": "ignore", "hue": "respond"}
    assert ctl("I want to toggle rotation and scale, ignore blur") == \
        {"rotation": "switchable", "scale": "switchable", "blur": "ignore"}


def test_check_unmeasured_interference_is_not_a_failure():
    targets = {"I_ignore": 0.85, "S_respond": 0.6, "max_interference": 0.05, "min_accuracy": 0.8}
    nan = float("nan")
    v = rules.check({"I_ignored": 0.9, "S_responded": 0.7, "M_I": nan, "M_S": nan, "acc": 0.9}, targets)
    assert v["max_interference"][2]
    v = rules.check({"I_ignored": 0.9, "S_responded": 0.7, "M_I": nan, "M_S": 0.2, "acc": 0.9}, targets)
    assert not v["max_interference"][2] and v["max_interference"][0] == 0.2


def test_best_round_prefers_fewer_failures_then_smaller_miss():
    from designer import rules
    T = {"I_ignore": 0.85, "S_respond": 0.5, "max_interference": 0.05, "min_accuracy": 0.8}
    def v(interf, acc=0.9):
        return {"verdict": rules.check({"I_ignored": 0.9, "S_responded": 0.7, "acc": acc,
                                         "M_I": interf, "M_S": 0.01}, T)}
    assert rules.best_round([v(0.186), v(0.218), v(0.266)]) == 0
    assert rules.best_round([v(0.186), v(0.04)]) == 1
    assert rules.best_round([v(0.06, acc=0.7), v(0.30)]) == 1
