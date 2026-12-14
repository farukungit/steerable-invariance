"""AI Designer: requirements -> design -> train -> verify -> fix (<= 2 extra rounds) -> report.

    python -m designer.run --req requirements_examples/cifar_six.yaml [--dry-run]
    python -m designer.run --text "invariant to blur, switchable rotation and hue, 2 h on a T4"
    python -m designer.run --req ... --budget-override hours=4,gpu=A100

Writes to designs/<name>/: design_report.md (every decision with its reason, the per-round
verification table and the fix actions) and config.yaml (the resolved config, also usable
directly with `python -m sinv.train --config`). With --dry-run nothing is trained.

The verify/fix loop scores the validation pairs (built from the TRAIN split), never the test
split; the test split is evaluated once, at the end, on the final model.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from typing import Dict, List, Optional

import yaml

from . import rules
from .schema import RequirementError, load, parse

BASE_CONFIG = "configs/default.yaml"


def _budget_override(req, spec: Optional[str]):
    if not spec:
        return req
    for item in spec.split(","):
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in ("hours", "gpu"):
            raise RequirementError(f"--budget-override: unknown key '{k}' (hours, gpu)")
        req.budget[k] = float(v) if k == "hours" else v.strip()
    return parse({"task": req.task, "dataset": req.dataset,
                  "transformations": [{"name": t.name, "range": [t.low, t.high], "control": t.control}
                                      for t in req.transforms],
                  "targets": req.targets, "budget": req.budget,
                  "heldout_combinations": req.heldout_combinations, "notes": req.notes})


def _md_table(rows: List[List[str]], head: List[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def write_report(path: str, design: rules.Design, source: str, rounds: List[Dict],
                 final: Optional[Dict] = None, dry: bool = False) -> None:
    req, cfg, plan = design.req, design.cfg, design.plan
    L = [f"# Design report: {os.path.basename(os.path.dirname(path))}", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Requirements read by: {source}.", "",
         "## Requirements", "",
         _md_table([[t.name, f"{t.low} .. {t.high}", t.control] for t in req.transforms],
                   ["transformation", "range", "control"]), "",
         "Targets: " + ", ".join(f"{k} {'<=' if k == 'max_interference' else '>='} {v:g}"
                                 for k, v in req.targets.items()) + ".",
         f"Budget: {req.budget['gpu']} for {float(req.budget['hours']):g} h.", ""]
    if req.notes:
        L += ["Notes: " + "; ".join(map(str, req.notes)), ""]
    L += ["## Decisions", "", _md_table([[d.topic, d.choice, d.reason] for d in design.decisions],
                                        ["topic", "choice", "reason"]), "",
          f"Estimated training time: {plan['est_train_hours']} h on {plan['gpu']} including up to "
          f"{plan['max_fix_rounds']} fix rounds of {plan['fix_epochs']} epochs each.", ""]
    if dry:
        L += ["Dry run: nothing was trained. Train with "
              f"`python -m sinv.train --config {os.path.join(os.path.dirname(path), 'config.yaml')}`.", ""]
    if rounds:
        L += ["## Verify / fix rounds (validation pairs from the train split)", ""]
        rows = []
        for r in rounds:
            for k, (v, tgt, ok) in r["verdict"].items():
                rows.append([str(r["round"]), k, f"{v:.3f}", f"{'<=' if k == 'max_interference' else '>='} {tgt:g}",
                             "pass" if ok else "FAIL"])
        L += [_md_table(rows, ["round", "target", "value", "required", "status"]), ""]
        L += [_md_table([[str(r["round"]), str(r["train"]["epochs"]),
                          *(f"{r['train'].get(k, 0):g}" for k in ("lambda_inv", "lambda_resp", "lambda_sen", "lambda_noint")),
                          os.path.basename(os.path.dirname(r["ckpt"]))] for r in rounds],
                        ["round", "epochs", "lambda_inv", "lambda_resp", "lambda_sen", "lambda_noint", "checkpoint"]), ""]
        for r in rounds:
            if r.get("actions"):
                L += [f"Round {r['round']} -> {r['round'] + 1}: " +
                      "; ".join(f"{a.choice} ({a.reason})" for a in r["actions"]), ""]
        last = rounds[-1]
        if not all(ok for _, _, ok in last["verdict"].values()):
            failed = [k for k, (_, _, ok) in last["verdict"].items() if not ok]
            L += [f"Not met after the last round: {', '.join(failed)}.", ""]
    if final:
        h = final["headline"]
        if "round" in final:
            L += [f"Kept round {final['round']}: fewest failed targets on validation, then the "
                  "smallest relative miss (a later fix round is not always better).", ""]
        L += ["## Final model on the test split", "",
              _md_table([[k, f"{v:.3f}"] for k, v in h.items()], ["metric", "value"]), "",
              f"Full verification report: `{final['out_dir']}/results.md` (heatmaps, CKA, every setting).", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def _evaluate(ckpt: str, cfg: dict, settings: str, out_dir: str, device: str, ood: bool) -> Dict:
    """Run the verification suite on `cfg`'s held-out set and return the headline numbers."""
    import torch  # noqa: F401  (heavy imports only when training)
    from sinv import evaluate as E
    from sinv.aggregate import headline
    from sinv.data import ensure_heldout
    from sinv.train import load_model
    from sinv.utils import get_device

    dev = get_device(device)
    model, _ = load_model(ckpt, dev)
    ho = ensure_heldout(cfg)
    held = cfg["controls"]["heldout"]
    sets = E.select_settings(settings, len(ho["meta"]["names"]), held)
    fixed = rules_fixed(cfg)
    sets = [s for s in sets if all(s[i] == str(v) for i, v in fixed.items())]
    res = E.evaluate_settings(E.model_embed_fn(model, "steerable"), ho, sets, held,
                              cfg["eval"].get("batch_size", 500), dev, include_ood=ood, noise_setting=sets[0])
    res["method"] = "steerable"
    res["ckpt"] = ckpt
    if ood:
        from sinv.plots import plot_cka
        res["cka"] = E.cka_bit_flips(model, ho, cfg["eval"].get("cka_n", 500), dev)
        os.makedirs(out_dir, exist_ok=True)
        plot_cka(res["cka"], os.path.join(out_dir, "cka.png"), "Layer-wise CKA, all-0 vs one bit flipped")
    E.write_reports(res, out_dir, title=f"Verification ({os.path.basename(out_dir)})")
    return headline(res)


def rules_fixed(cfg: dict) -> Dict[int, int]:
    names = cfg["transforms"]["names"]
    return {names.index(n): int(v) for n, v in (cfg["controls"].get("fixed_bits") or {}).items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Design, train and verify a steerable-invariance network")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--req", help="requirements YAML")
    src.add_argument("--text", help="free-text requirements (LLM if GEMINI_API_KEY is set, else keywords)")
    ap.add_argument("--name", default=None, help="design name (default: requirements file stem)")
    ap.add_argument("--base", default=BASE_CONFIG)
    ap.add_argument("--budget-override", default=None, help="e.g. hours=4,gpu=A100")
    ap.add_argument("--max-fix-rounds", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="write the design and config, do not train")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--val-settings", default="all",
                    help="settings scored in each verify round (after the fixed bits are applied); 'all' "
                         "keeps every one-bit neighbour so the interference matrix is defined")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override the resolved config, e.g. --set train.epochs=2 (smoke tests)")
    args = ap.parse_args(argv)
    args.max_fix_rounds = max(0, min(2, args.max_fix_rounds))

    from sinv.utils import apply_sets, load_config

    if args.req:
        req, source = load(args.req), f"YAML ({args.req})"
        name = args.name or os.path.splitext(os.path.basename(args.req))[0]
    else:
        from .llm_parse import parse_text
        obj, source = parse_text(args.text)
        req = parse(obj)
        name = args.name or "from_text"
    req = _budget_override(req, args.budget_override)
    design = rules.design(req, load_config(args.base), args.max_fix_rounds, name)
    cfg = apply_sets(design.cfg, args.set)
    design.cfg = cfg
    design.plan["fix_epochs"] = max(1, round(rules.FIX_SHARE * cfg["train"]["epochs"]))

    out = os.path.join("designs", name)
    os.makedirs(out, exist_ok=True)
    cfg_path = os.path.join(out, "config.yaml")
    report = os.path.join(out, "design_report.md")
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    if args.dry_run:
        write_report(report, design, source, [], dry=True)
        print(open(report, encoding="utf-8").read())
        return

    from sinv.train import train

    # validation pairs come from the train split, in their own file
    vcfg = copy.deepcopy(cfg)
    vcfg["data"]["heldout_source"] = "val"
    vcfg["data"]["heldout_path"] = os.path.join(out, "heldout_val.pt")
    vcfg["data"].update(n_base=min(cfg["data"]["n_base"], cfg["data"]["val_size"]),
                        n_pairs=min(1000, cfg["data"]["n_pairs"]), n_unrelated=min(1000, cfg["data"]["n_unrelated"]))
    rounds: List[Dict] = []
    cur = copy.deepcopy(cfg)
    ckpt = None
    for r in range(args.max_fix_rounds + 1):
        cur["train"]["ckpt_dir"] = os.path.join("checkpoints", name, f"round{r}")
        if r > 0:
            cur["train"].update(init_from=ckpt, epochs=design.plan["fix_epochs"], warmup_epochs=0,
                                lr=cfg["train"]["lr"] * 0.3)
        ckpt = train(cur)
        h = _evaluate(ckpt, {**vcfg, "train": cur["train"]}, args.val_settings,
                      os.path.join(out, f"val_round{r}"), args.device, ood=False)
        verdict = rules.check(h, req.targets)
        rec = {"round": r, "ckpt": ckpt, "metrics": h, "verdict": verdict, "train": dict(cur["train"])}
        rounds.append(rec)
        print(f"[designer] round {r}: " + ", ".join(f"{k}={v:.3f}{'' if ok else ' FAIL'}"
                                                   for k, (v, _, ok) in verdict.items()))
        if all(ok for _, _, ok in verdict.values()) or r == args.max_fix_rounds:
            break
        cur, acts = rules.fix(cur, verdict)
        rec["actions"] = acts
        write_report(report, design, source, rounds)

    best = rules.best_round(rounds)
    ckpt = rounds[best]["ckpt"]
    print(f"[designer] keeping round {best} (fewest failed targets, smallest miss)")
    final_dir = os.path.join("results", name)
    h = _evaluate(ckpt, cfg, "all", final_dir, args.device, ood=True)
    final_cfg = {**cfg, "train": rounds[best]["train"]}
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(final_cfg, f, sort_keys=False)
    with open(os.path.join(out, "rounds.json"), "w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "actions"} for r in rounds], f, indent=1, default=str)
    write_report(report, design, source, rounds, {"headline": h, "out_dir": final_dir, "round": best})
    print(f"[designer] final model {ckpt}; report {report}")


if __name__ == "__main__":
    main()
