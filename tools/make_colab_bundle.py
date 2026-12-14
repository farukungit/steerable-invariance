"""Build a single self-contained Colab notebook: the code of HEAD is embedded (base64 zip), so
the notebook needs no repository access. Runs everything: 3 seeds, baselines, aggregation,
one designer run.

    python tools/make_colab_bundle.py                        # -> dist/colab_full.ipynb
    python tools/make_colab_bundle.py --noint 10             # -> dist/colab_noint.ipynb

The --noint notebook trains the main model with the non-interference term (3 seeds), runs
both designer examples with the current fix rules, and adds the new runs to the summary.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def src(text: str):
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": src(text)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noint", type=float, default=None, help="lambda_noint for the follow-up notebook")
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    zpath = os.path.join(ROOT, "dist", "code.zip")
    subprocess.run(["git", "archive", "-o", zpath, "HEAD", "--", ".", ":!results", ":!designs"],
                   cwd=ROOT, check=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    blob = base64.b64encode(open(zpath, "rb").read()).decode()
    os.remove(zpath)
    base = json.load(open(os.path.join(ROOT, "notebooks", "colab_train.ipynb"), encoding="utf-8"))
    by_start = {"".join(c["source"]).split("\n")[0]: c for c in base["cells"]}

    def cell(first_line):
        return next(c for k, c in by_start.items() if k.startswith(first_line))

    cells = [
        md(f"""# Steerable Invariance: full run (single file, code {commit})

**Runtime -> Change runtime type -> GPU (A100 if available, else T4)**, then **Runtime -> Run all**.

Everything is in this notebook. It runs, in order:
1. the held-out CIFAR-10 test pairs and the unit tests,
2. the main model, 3 seeds,
3. the 11 baselines,
4. the summary over seeds (mean, 95% CI),
5. one end-to-end Designer run,
6. a zip of all results on Drive.

Checkpoints are saved to Drive (`MyDrive/steerable-invariance`) after every epoch. If the
session ends, reconnect and **Run all** again: finished runs are skipped and the current run
resumes from its last epoch. Approximate time: T4 ~17 h in total, A100 ~6 h."""),
        code("""DRIVE_DIR = "/content/drive/MyDrive/steerable-invariance"
RUN_SET = "all"        # all = 3 seeds + baselines; main = only the 3 seeds
EPOCHS = None          # None = 60 (config default); e.g. 1 for a quick check
RUN_DESIGNER = True"""),
        code(f"""import os, subprocess, sys, shutil, base64, io, zipfile
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(DRIVE_DIR, exist_ok=True)
CODE = "/content/steerable-invariance"
CODE_ZIP = "{blob}"
if not os.path.exists(CODE):
    zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP))).extractall(CODE)
os.chdir(CODE)
# Colab already has torch, numpy, sklearn, matplotlib, yaml; no pinned reinstall (would force a restart)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "scikit-learn", "matplotlib", "pytest"], check=True)
import torch; print(torch.__version__, torch.cuda.get_device_name(0))"""),
        cell("# data and the fixed held-out"),
        cell("# RUNS:"),
        cell("import time"),
        cell("# seeds -> mean"),
        code("""if RUN_DESIGNER:
    REQ = "requirements_examples/colour_photometric.yaml"
    for d in ("checkpoints", "designs", "results"):
        os.makedirs(f"{DRIVE_DIR}/designer/{d}", exist_ok=True)
        if os.path.isdir(d) and not os.path.islink(d):
            shutil.copytree(d, f"{DRIVE_DIR}/designer/{d}", dirs_exist_ok=True); shutil.rmtree(d)
        if not os.path.exists(d):
            os.symlink(f"{DRIVE_DIR}/designer/{d}", d)
    name = os.path.splitext(os.path.basename(REQ))[0]
    if not os.path.exists(f"designs/{name}/rounds.json"):
        subprocess.run([sys.executable, "-m", "designer.run", "--req", REQ, "--device", "cuda",
                        "--set", "data.root=/content/data"], check=True)
    print(open(f"designs/{name}/design_report.md").read())"""),
        code("""# one zip with every result (no checkpoints): MyDrive/steerable-invariance/results_all.zip
out = "/content/results_all"
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(f"{DRIVE_DIR}/results", f"{out}/results")
if os.path.isdir(f"{DRIVE_DIR}/designer/designs"):
    shutil.copytree(f"{DRIVE_DIR}/designer/designs", f"{out}/designs", ignore=shutil.ignore_patterns("*.pt"))
    shutil.copytree(f"{DRIVE_DIR}/designer/results", f"{out}/designer_results")
shutil.make_archive(f"{DRIVE_DIR}/results_all", "zip", out)
print("written", f"{DRIVE_DIR}/results_all.zip")"""),
    ]
    if args.noint is not None:
        cells = noint_cells(cells, cell, commit, args.noint)
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(ROOT, "dist", "colab_noint.ipynb" if args.noint is not None else "colab_full.ipynb")
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{out}: {os.path.getsize(out) / 1024:.0f} KB, code {commit}")


def noint_cells(full, cell, commit, lam):
    """Follow-up run: same setup cells, different runs and outputs."""
    setup = full[2]
    return [
        md(f"""# Steerable Invariance: non-interference follow-up (single file, code {commit})

**Runtime -> Change runtime type -> GPU (A100 if available)**, then **Runtime -> Run all**.

Uses the same Drive folder as the first run (`MyDrive/steerable-invariance`); earlier
results are kept and not retrained. It runs:
1. the main model with the non-interference term (lambda_noint = {lam:g}), 3 seeds,
2. the summary over all runs (old and new),
3. both designer examples with the current fix rules,
4. `results_noint.zip` on Drive.

If the session ends, reconnect and **Run all** again: finished parts are skipped and the
current run resumes from its last epoch. Approximate time: A100 ~2-3 h, T4 ~7 h (the extra term makes each epoch ~1.5x slower)."""),
        code(f"""DRIVE_DIR = "/content/drive/MyDrive/steerable-invariance"
LAMBDA_NOINT = {lam:g}
EPOCHS = None          # None = 60 (config default); e.g. 1 for a quick check
RUN_DESIGNER = True"""),
        setup,
        cell("# data and the fixed held-out"),
        code("""todo = {f"steerable_noint_s{s}": ("configs/default.yaml", [f"seed={s}", f"train.lambda_noint={LAMBDA_NOINT}"])
        for s in (0, 1, 2)}
print(list(todo))"""),
        cell("import time"),
        cell("# seeds -> mean"),
        code("""if RUN_DESIGNER:
    for d in ("checkpoints", "designs", "results"):
        os.makedirs(f"{DRIVE_DIR}/designer2/{d}", exist_ok=True)
        if os.path.islink(d):
            os.unlink(d)
        if os.path.isdir(d):
            shutil.copytree(d, f"{DRIVE_DIR}/designer2/{d}", dirs_exist_ok=True); shutil.rmtree(d)
        os.symlink(f"{DRIVE_DIR}/designer2/{d}", d)
    for req in ("requirements_examples/colour_photometric.yaml", "requirements_examples/cifar_six.yaml"):
        name = os.path.splitext(os.path.basename(req))[0]
        if not os.path.exists(f"results/{name}/results.json"):
            subprocess.run([sys.executable, "-m", "designer.run", "--req", req, "--device", "cuda",
                            "--set", "data.root=/content/data"], check=True)
        print(open(f"designs/{name}/design_report.md").read())"""),
        code("""# MyDrive/steerable-invariance/results_noint.zip (no checkpoints)
out = "/content/results_noint"
shutil.rmtree(out, ignore_errors=True)
for name in [n for n in os.listdir(f"{DRIVE_DIR}/results") if n.startswith("steerable_noint") or n == "summary"]:
    shutil.copytree(f"{DRIVE_DIR}/results/{name}", f"{out}/results/{name}")
if os.path.isdir(f"{DRIVE_DIR}/designer2/designs"):
    shutil.copytree(f"{DRIVE_DIR}/designer2/designs", f"{out}/designs", ignore=shutil.ignore_patterns("*.pt"))
    shutil.copytree(f"{DRIVE_DIR}/designer2/results", f"{out}/designer_results")
shutil.make_archive(f"{DRIVE_DIR}/results_noint", "zip", out)
print("written", f"{DRIVE_DIR}/results_noint.zip")"""),
    ]


if __name__ == "__main__":
    sys.exit(main())
