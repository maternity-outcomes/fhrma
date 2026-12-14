"""Command line interface: ``python -m fhrma analyse|evaluate|fs-eval|methods``."""

from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np


def _cmd_methods(args):
    from .methods import METHODS

    for m in METHODS.values():
        print(f"{m.name:10s} {m.description}")


def _cmd_analyse(args):
    from .pipeline import analyse_file

    a = analyse_file(args.file, stage2_start_min=args.stage2, root=args.root)
    out = {
        "file": args.file,
        "duration_min": len(a.fhri) / 240,
        "mean_baseline_bpm": float(np.mean(a.baseline)),
        "accelerations_s": a.accelerations[:2].T.tolist(),
        "decelerations_s": a.decelerations[:2].T.tolist(),
        "contractions_s": a.contractions[:2].T.tolist(),
        "false_signal_rate_dop": None if a.p_dop is None else float(np.mean(a.p_dop[a.recording.fhr1 > 0] >= 0.5)),
    }
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_min", "fhr", "fhri", "baseline", "toco"])
            for i in range(len(a.fhri)):
                w.writerow([i / 240, a.fhr[i], a.fhri[i], a.baseline[i], a.recording.toco[i]])
    if args.plot:
        from .plot import plot_analysis

        plot_analysis(a).savefig(args.plot, dpi=120, bbox_inches="tight")
    print(json.dumps(out, indent=2))


def _cmd_evaluate(args):
    from .datasets import load_expert_analyses
    from .evaluation import STAT_FIELDS, evaluateaam

    rows = evaluateaam(args.method, load_expert_analyses(args.root, args.subset), root=args.root, progress=True)
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["filename", *STAT_FIELDS])
            w.writeheader()
            w.writerows(rows)
    med = rows[0]
    print(f"{args.method} on {args.subset}: median MADI {med['MADI'] * 100:.2f}%  "
          f"RMSD {med['RMSD_bpm']:.2f} bpm  SI {med['SI_prct']:.2f}%  "
          f"Dec F {med['Dec_Fmes']:.3f}  Acc F {med['Acc_Fmes']:.3f}")  # fmt: skip


def _cmd_fs_eval(args):
    from .fs_evaluation import eval_fs_for_dataset

    stats, _ = eval_fs_for_dataset(args.model, args.stage, args.dataset, args.censor_mhr, root=args.root, progress=True)
    print(json.dumps(stats, indent=2, default=float))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m fhrma", description="Fetal Heart Rate Morphological Analysis")
    p.add_argument("--root", help="data folder containing FHRMAdataset/ and FSdataset/ (default: the project's data/ folder, or FHRMA_DATA)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("methods", help="list baseline / A-D methods").set_defaults(func=_cmd_methods)

    a = sub.add_parser("analyse", help="full analysis (false signals, WMFB baseline, A/D, contractions)")
    a.add_argument("file")
    a.add_argument("--stage2", type=float, help="start of 2nd stage of labour, in minutes")
    a.add_argument("--plot", help="save a figure (png, pdf, svg...)")
    a.add_argument("--csv", help="save the signals as CSV")
    a.set_defaults(func=_cmd_analyse)

    e = sub.add_parser("evaluate", help="evaluate a method against the expert consensus")
    e.add_argument("method", help="method name (see `python -m fhrma methods`) or saved analysis .mat")
    e.add_argument("--subset", choices=["train", "test"], default="train")
    e.add_argument("--out", help="per-file results CSV")
    e.set_defaults(func=_cmd_evaluate)

    f = sub.add_parser("fs-eval", help="evaluate a false-signal model on the FS dataset")
    f.add_argument("model", help="FSDop, FSMHR, FSScalp or a .mat with PDop/PScalp/PMHR")
    f.add_argument("dataset", help="DopMHRTrain, DopMHRVal, ScalpTrain or ScalpVal")
    f.add_argument("--stage", type=int, default=0, choices=[-1, 0, 1, 2])
    f.add_argument("--censor-mhr", action="store_true")
    f.set_defaults(func=_cmd_fs_eval)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
