"""Reproducible CPIV experiment on the Free Spoken Digit Dataset (public corpus).

    git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset.git
    python experiments/fsdd_experiment.py build    --recordings free-spoken-digit-dataset/recordings --out runs/fsdd
    python experiments/fsdd_experiment.py evaluate --out runs/fsdd
    python experiments/fsdd_experiment.py report   --out runs/fsdd --markdown docs/results_fsdd.md

Every step checkpoints to disk and can be re-run: finished shards/runs are skipped. Use
``--budget SECONDS`` to stop politely before a time limit and resume later.

Design: 5 seeds. Each seed changes (a) which digits are concatenated into utterances,
(b) which speakers land in train/val/test (speaker-disjoint), and (c) every intervention's
random parameters. Confidence intervals are 95% t-intervals over the 5 seeds, so they mostly
reflect speaker-split variability. With only 6 speakers they are wide by construction.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cpiv.benchmark import (
    build_dataset,
    fsdd_sources,
    merge_datasets,
    train_and_evaluate,
)
from cpiv.benchmark.repeat import _ci
from cpiv.config import CAUSES

SEEDS = [0, 1, 2, 3, 4]
UTTS_PER_SPEAKER = 4
SHARDS = 2
RUNS = [("paired", "rf"), ("blind", "rf"), ("paired", "logreg")]  # last one is a simple baseline


class Budget:
    def __init__(self, seconds: float | None):
        self.t0, self.seconds = time.time(), seconds

    def exhausted(self, reserve: float = 0.0) -> bool:
        return self.seconds is not None and time.time() - self.t0 + reserve > self.seconds


def cmd_build(a) -> None:
    out, bud = Path(a.out), Budget(a.budget)
    for seed in SEEDS:
        items = fsdd_sources(a.recordings, UTTS_PER_SPEAKER, seed=seed)
        for k in range(SHARDS):
            d = out / f"seed{seed}" / f"shard{k}"
            if (d / "causes.json").exists():
                continue
            if bud.exhausted(reserve=a.reserve):
                print("budget reached; run again to continue")
                return
            t = time.time()
            build_dataset(items, out_dir=d, paired=True, seed=seed, per_cause=2, n_pairs=2, n_unknown=1,
                          n_jobs=1, save_audio=False, shard=(k, SHARDS), verbose=False)
            print(f"seed {seed} shard {k}: {time.time() - t:.0f}s")
    print("build complete")


def cmd_evaluate(a) -> None:
    out, bud = Path(a.out), Budget(a.budget)
    for seed in SEEDS:
        shard_dirs = [out / f"seed{seed}" / f"shard{k}" for k in range(SHARDS)]
        if not all((d / "causes.json").exists() for d in shard_dirs):
            print(f"seed {seed}: data missing, run build first")
            return
        data = None
        for mode, backend in RUNS:
            f = out / f"seed{seed}" / f"results_{mode}_{backend}.json"
            if f.exists():
                continue
            if bud.exhausted(reserve=a.reserve):
                print("budget reached; run again to continue")
                return
            data = data or merge_datasets(shard_dirs)
            t = time.time()
            faith = mode == "paired" and backend == "rf"
            res = train_and_evaluate(data, mode=mode, backend=backend, seed=seed, n_estimators=150,
                                     run_faithfulness=faith, faith_cases=40)
            res.pop("_model")
            res["n_samples"] = len(data["meta"])
            splits: dict[str, int] = {}
            for m in data["meta"]:
                splits[m["split"]] = splits.get(m["split"], 0) + 1
            res["split_sizes"] = splits
            res["test_speakers"] = sorted({m["group"] for m in data["meta"] if m["split"].startswith("test")})
            f.write_text(json.dumps(res, indent=2, default=float))
            print(f"seed {seed} {mode}/{backend}: {time.time() - t:.0f}s")
    print("evaluation complete")


def _collect(out: Path, mode: str, backend: str) -> list[dict]:
    return [json.loads((out / f"seed{s}" / f"results_{mode}_{backend}.json").read_text()) for s in SEEDS]


def _stat(vals: list[float]) -> str:
    m, sd, h = _ci(vals)
    return f"{m:.3f} ± {h:.3f}"


def cmd_report(a) -> None:
    out = Path(a.out)
    agg: dict = {}
    L = ["# CPIV results on a public corpus (Free Spoken Digit Dataset)", "",
         "All numbers are **mean ± 95% confidence half-width** (t-interval, 5 seeds). "
         "Seeds change the speaker split, the utterance composition and all intervention parameters. "
         "Reproduce with `experiments/fsdd_experiment.py`.", ""]
    runs = {(m, b): _collect(out, m, b) for m, b in RUNS}
    ref = runs[("paired", "rf")]
    L += ["## Setup", "",
          "- Corpus: Free Spoken Digit Dataset (github.com/Jakobovski/free-spoken-digit-dataset, CC BY-SA 4.0; 6 English speakers, 8 kHz). No audio is redistributed here. Each utterance = 5 random digit "
          "recordings of one speaker concatenated (about 2.5-3 s), upsampled to 16 kHz.",
          f"- Utterances per seed: {6 * UTTS_PER_SPEAKER}; samples per seed: "
          f"{int(np.mean([r['n_samples'] for r in ref]))}; split sizes (mean): "
          + ", ".join(f"{k} {np.mean([r['split_sizes'].get(k, 0) for r in ref]):.0f}"
                      for k in ("train", "val", "test_seen", "test_severity", "test_combo", "test_unknown")),
          "- Speakers are disjoint between train, validation and test (3 / 1 / 2 speakers).",
          "- Model: random forest (150 trees) on 104 interpretable features; baseline: logistic regression.",
          "- Test protocols: `test_seen`, `test_severity` (stronger than training), `test_combo` "
          "(cause pairs never seen in training), `test_unknown` (manipulations outside the known list).", ""]

    def table(title: str, key: str) -> None:
        L.extend([f"## {title}", "", "| System | seen | stronger severity | unseen combinations |", "|---|---|---|---|"])
        for (m, b), rs in runs.items():
            cells = []
            for proto in ("test_seen", "test_severity", "test_combo"):
                vals = [r["protocols"][proto][key] for r in rs]
                cells.append(_stat(vals))
                agg[f"{m}/{b}/{proto}/{key}"] = dict(zip(("mean", "std", "ci95"), _ci(vals), strict=True))
            L.append(f"| {m} / {b} | " + " | ".join(cells) + " |")
        L.append("")

    table("Micro-F1 (higher is better)", "micro_f1")
    table("Subset accuracy (every cause of a sample exactly right)", "subset_accuracy")
    table("Hamming loss (lower is better)", "hamming_loss")
    table("Expected calibration error (lower is better)", "ece")

    L += ["## Unseen cause combinations: per-cause F1 is not the whole story", "",
          "Macro-F1 over causes present: "
          + ", ".join(f"{m}/{b} {_stat([r['protocols']['test_combo']['macro_f1'] for r in rs])}"
                      for (m, b), rs in runs.items()), ""]

    L += ["## Per-cause F1 on `test_seen` (paired / rf)", "", "| Cause | F1 |", "|---|---|"]
    for c in CAUSES:
        vals = [r["protocols"]["test_seen"]["per_cause_f1"].get(c) for r in ref]
        vals = [v for v in vals if v is not None]
        if vals:
            L.append(f"| {c} | {_stat(vals)} |")
            agg[f"paired/rf/per_cause/{c}"] = dict(zip(("mean", "std", "ci95"), _ci(vals), strict=True))
    L.append("")

    L += ["## Unknown manipulations (open-set detection, AUROC; 0.5 = chance)", "",
          "| System | novelty score | uncertainty score |", "|---|---|---|"]
    for (m, b), rs in runs.items():
        nov = [r["protocols"]["test_unknown"]["novelty"]["auroc"] for r in rs]
        unc = [r["protocols"]["test_unknown"]["uncertainty"]["auroc"] for r in rs]
        L.append(f"| {m} / {b} | {_stat(nov)} | {_stat(unc)} |")
        agg[f"{m}/{b}/unknown_novelty_auroc"] = dict(zip(("mean", "std", "ci95"), _ci(nov), strict=True))
    L.append("")

    L += ["## Faithfulness of the evidence (paired / rf)", "",
          "A positive gap means the cited evidence features matter more to the model than random features.", "",
          "| k features | deletion gap | sufficiency gap |", "|---|---|---|"]
    for k in ("1", "3", "5", "10"):
        dg = [r["faithfulness"]["by_k"][k]["deletion_gap"] for r in ref if r.get("faithfulness", {}).get("n_cases")]
        sg = [r["faithfulness"]["by_k"][k]["sufficiency_gap"] for r in ref if r.get("faithfulness", {}).get("n_cases")]
        L.append(f"| {k} | {_stat(dg)} | {_stat(sg)} |")
        agg[f"faithfulness/k{k}/deletion_gap"] = dict(zip(("mean", "std", "ci95"), _ci(dg), strict=True))
        agg[f"faithfulness/k{k}/sufficiency_gap"] = dict(zip(("mean", "std", "ci95"), _ci(sg), strict=True))
    L.append("")

    conf: dict[tuple[str, str], list[float]] = {}
    for r in ref:
        for a_, row in r.get("confusion", {}).items():
            for b_, v in row.items():
                if a_ != b_:
                    conf.setdefault((a_, b_), []).append(v)
    top = sorted(((np.mean(v), k) for k, v in conf.items()), reverse=True)[:6]
    L += ["## Most confused cause pairs (mean probability given to the wrong cause)", ""]
    L += [f"- {k[0]} -> {k[1]}: {v:.2f}" for v, k in top]
    def mean_of(key: str) -> float:
        return agg[key]["mean"]

    diag = Path(__file__).parent / "results" / "combo_diagnosis.txt"
    diag_line = ""
    if diag.exists():
        import re
        m = re.findall(r"^(rf|logreg)\s+predicted causes/sample ([\d.]+) \| at least one true cause found ([\d.]+) \| "
                       r"both found ([\d.]+) \| nothing predicted ([\d.]+)", diag.read_text(), re.M)
        if m:
            diag_line = "; ".join(f"{b}: {float(c):.2f} causes predicted per sample (true: 2), both found "
                                  f"{float(bo):.2f}, nothing predicted {float(n):.2f}" for b, c, _, bo, n in m)
    suf5 = [r["faithfulness"]["by_k"]["5"]["sufficiency_gap"] for r in ref if r.get("faithfulness", {}).get("n_cases")]
    L += ["", "## What these numbers do and do not support", "",
          f"**Supported.** Single known causes are attributed well, including at stronger severity than in training "
          f"(paired/rf micro-F1 {mean_of('paired/rf/test_seen/micro_f1'):.2f} seen, "
          f"{mean_of('paired/rf/test_severity/micro_f1'):.2f} stronger severity). Having the reference recording matters: "
          f"blind mode reaches {mean_of('blind/rf/test_seen/micro_f1'):.2f}.",
          "",
          f"**Supported, with a caveat.** The evidence is not decorative: the sufficiency gap at k=5 is "
          f"{mean_of('faithfulness/k5/sufficiency_gap'):+.2f} and is positive in {sum(v > 0 for v in suf5)} of {len(suf5)} seeds. "
          "The deletion gap is partly self-consistent by construction, because evidence features are ranked by the same "
          "occlusion mechanism that the deletion test then removes; the sufficiency gap is the stronger evidence. Both "
          "measure what the model relies on, not physical proof of a mechanism.",
          "",
          f"**Not supported: unseen cause combinations.** Random-forest subset accuracy is "
          f"{mean_of('paired/rf/test_combo/subset_accuracy'):.2f}. {diag_line}. "
          "The benchmark exposes this failure; closing it is an open problem, not a result of this release.",
          "",
          f"**Not supported: reliable detection of unknown manipulations.** Novelty AUROC is "
          f"{mean_of('paired/rf/unknown_novelty_auroc'):.2f} (0.5 = chance) with a wide interval.",
          "",
          "**Not tested:** real telephone calls, real replay recordings, neural voice cloning, more than 6 speakers, "
          "languages other than English."]
    L += ["", "## Limitations of this experiment", "",
          "- Only 6 speakers and one language; confidence intervals are wide and reflect speaker-split variation.",
          "- The corpus is 8 kHz, so telephone-band and codec-bandwidth effects are partly invisible.",
          "- Perturbations are simulated (replay/room are statistical models; voice conversion is a proxy).",
          "- Digits concatenated into utterances are not natural continuous speech.",
          "- These results show the pipeline behaves as designed on real recordings. They do not prove "
          "performance on real phone calls, real replay attacks or neural voice cloning.", ""]
    md = "\n".join(L)
    Path(a.markdown).parent.mkdir(parents=True, exist_ok=True)
    Path(a.markdown).write_text(md)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(agg, indent=2, default=float))
    print(md)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("evaluate", cmd_evaluate), ("report", cmd_report)):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--budget", type=float, default=None, help="stop after this many seconds")
        s.add_argument("--reserve", type=float, default=60.0, help="do not start a step with less than this left")
        if name == "build":
            s.add_argument("--recordings", required=True)
        if name == "report":
            s.add_argument("--markdown", default="docs/results_fsdd.md")
            s.add_argument("--json", default="experiments/results/fsdd_v1.json")
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
