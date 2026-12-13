"""Free text -> requirements dict, either with an LLM (Gemini) or with a keyword parser.

The LLM is optional. It runs only if GEMINI_API_KEY is set in the environment (never in a
file); the model name comes from GEMINI_MODEL (default below). Whatever it returns goes
through `schema.parse`, the same validation a YAML file gets, so a bad answer is rejected
rather than silently trained on. Without a key, or if the call fails, the keyword parser
is used and the report says so.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Dict, List, Tuple

from .schema import ALIASES, GPU_SPEED, SUPPORTED

DEFAULT_MODEL = "gemini-2.5-flash"

PROMPT = """Convert the request into JSON with exactly these keys:
{{"dataset": "cifar10" or "fmnist",
  "transformations": [{{"name": one of {names}, "range": [low, high] or null, "control": "switchable" | "ignore" | "respond"}}],
  "targets": {{"I_ignore": number, "S_respond": number, "max_interference": number, "min_accuracy": number}} (only those stated),
  "budget": {{"gpu": one of {gpus}, "hours": number}} (only if stated)}}
"switchable" = the user wants to turn the behaviour on and off at test time; "ignore" = always invariant;
"respond" = always sensitive. Translation ranges are in pixels, rotation in degrees, hue as a fraction of
the hue circle, brightness as a multiplicative factor, blur as gaussian sigma in pixels. Answer with JSON only.

Request: {text}"""


def _gemini(text: str, key: str, model: str, timeout: float = 30.0) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"parts": [{"text": PROMPT.format(names=sorted(SUPPORTED), gpus=sorted(GPU_SPEED),
                                                            text=text)}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    raw = out["candidates"][0]["content"]["parts"][0]["text"]
    raw = re.sub(r"^```(json)?|```$", "", raw.strip()).strip()
    return json.loads(raw)


# --------------------------------------------------------------------------- keyword fallback
_IGNORE = r"(ignore|invariant|insensitive|robust|regardless|don'?t care|unaffected)"
_RESPOND = r"(respond|sensitive|detect|aware|encode|predict|equivariant|care about|distinguish)"
_SWITCH = r"(switch|toggle|on and off|on/off|either|at test time|choose|controllable|steer)"


def _find_names(text: str) -> List[Tuple[int, str]]:
    vocab = {**{n: n for n in SUPPORTED}, **ALIASES}
    hits = []
    for word in sorted(vocab, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(word) + r"s?\b", text):
            if not any(a <= m.start() < b for a, b, _ in hits):
                hits.append((m.start(), m.end(), vocab[word]))
    hits.sort()
    seen, out = set(), []
    for a, _, n in hits:
        if n not in seen:
            seen.add(n)
            out.append((a, n))
    return out


def keyword_parse(text: str) -> dict:
    """Rule-based reading of a request: transformation names (with aliases), whether each is
    switchable / ignored / responded to (from the words in its clause), numeric ranges such as
    '30 degrees' or '+-4 px', dataset, GPU and hours."""
    t = text.lower()
    obj: Dict = {"transformations": []}
    if "fashion" in t or "fmnist" in t:
        obj["dataset"] = "fmnist"
    elif "cifar" in t:
        obj["dataset"] = "cifar10"
    hits = _find_names(t)
    # clause boundaries: sentence ends and ", but/and/while"; each name reads its own clause
    bounds = [0] + [m.end() for m in re.finditer(r"[.;\n]|,\s*(?:but|and|while)\s|\s(?:but|while|whereas)\s", t)] + [len(t)]
    commas = sorted(set(bounds + [m.end() for m in re.finditer(r",", t)]))

    def control_in(cuts, pos):
        i = max(j for j in range(len(cuts) - 1) if cuts[j] <= pos)
        clause, rel = t[cuts[i]:cuts[i + 1]], pos - cuts[i]
        # the control word closest before the name wins ("ignore brightness, be sensitive to
        # colour"); failing that, the closest after it
        kw = [(m.start(), c) for c, pat in (("switchable", _SWITCH), ("ignore", _IGNORE), ("respond", _RESPOND))
              for m in re.finditer(pat, clause)]
        before = [k for k in kw if k[0] < rel]
        after = [k for k in kw if k[0] > rel]
        return clause, (max(before)[1] if before else min(after)[1] if after else None)

    for pos, name in hits:
        # a comma-separated part with its own control word decides ("respond to hue, rotation
        # switchable"); a bare list item inherits from its clause ("ignore rotation, scale")
        _, ctl = control_in(commas, pos)
        clause, wide = control_in(bounds, pos)
        ctl = ctl or wide or "switchable"   # nothing said: the designer's default is switchable
        entry = {"name": name, "control": ctl}
        m = re.search(r"(?:\+-|±|up to|within|by)?\s*(\d+(?:\.\d+)?)\s*(?:°|deg|degrees|px|pixels?)", clause)
        if m and name in ("rotation", "translation"):
            entry["range"] = float(m.group(1))
        obj["transformations"].append(entry)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hours?|saat)\b", t)
    gpu = next((g for g in GPU_SPEED if g.lower() in t), None)
    if m or gpu:
        obj["budget"] = {}
        if m:
            obj["budget"]["hours"] = float(m.group(1))
        if gpu:
            obj["budget"]["gpu"] = gpu
    return obj


def parse_text(text: str) -> Tuple[dict, str]:
    """Returns (requirements dict, how it was parsed)."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        try:
            return _gemini(text, key, model), f"LLM ({model})"
        except Exception as e:                      # network, quota, malformed JSON
            return keyword_parse(text), f"keyword parser (LLM call failed: {type(e).__name__})"
    return keyword_parse(text), "keyword parser (GEMINI_API_KEY not set)"
