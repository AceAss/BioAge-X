"""Command-line interface:  ``python -m bioage <command>``  (or ``bioage <command>`` once installed)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path
from typing import List, Optional

from bioage import __version__, paths


def _err(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 2


def _table(rows: List[List[str]], headers: List[str]) -> str:
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows)] if rows else [len(h) for h in headers]

    def line(r) -> str:
        return "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip()

    return "\n".join([line(headers), line(["-" * x for x in w])] + [line(r) for r in rows])


# ---------------------------------------------------------------------------------------------- datasets
def cmd_datasets(a) -> int:
    from bioage.data import catalog
    have = {d["id"]: d for d in catalog.list_datasets()}
    rows = [[s["id"], s["kind"], s["modality"], s["status"].replace("_", " ") + (" + follow-up" if (have.get(s["id"]) or {}).get("outcomes") else ""),
             s["title"]] for s in catalog.list_sources()]
    print(_table(rows, ["id", "kind", "modality", "status", "title"]))
    extra = [d for d in have.values() if d["id"] not in catalog.SOURCES]
    if extra:
        print("\nOther datasets on disk:")
        print(_table([[d["id"], d["kind"], d["modality"], f"{d['n_samples']} x {d['n_features']}", d["name"]] for d in extra],
                     ["id", "kind", "modality", "size", "name"]))
    return 0


def cmd_fetch(a) -> int:
    from bioage.data import catalog
    spec = catalog.SOURCES.get(a.source)
    if spec is None:
        return _err(f"unknown source {a.source!r}; run `bioage datasets` to list them.")
    if spec.needs_network:
        print(f"Downloading {spec.title} ({spec.download}) over HTTPS from the original provider ...", file=sys.stderr)
    ds = catalog.build_source(a.source, refresh=a.refresh, progress=lambda m, f: print(f"  {f:4.0%} {m}" if f is not None else f"       {m}", file=sys.stderr))
    print(f"{ds.id}: {ds.n_samples} samples x {ds.X.shape[1]} features ({ds.provenance.kind}); fingerprint {ds.fingerprint()[:16]}")
    return 0


def cmd_outcomes(a) -> int:
    """Link NCHS mortality follow-up to a downloaded NHANES dataset."""
    from bioage.data import catalog
    try:
        ds = catalog.link_mortality(a.dataset, refresh=a.refresh,
                                    progress=lambda m, f: print(f"  {f:4.0%} {m}" if f is not None else f"       {m}", file=sys.stderr))
    except (ValueError, FileNotFoundError) as exc:
        return _err(str(exc))
    s = ds.outcome_summary()
    for cycle, c in ds.outcome_info["counts"].items():
        print(f"  {cycle}: {c['participants']} participants, {c['with_follow_up_from_exam']} with follow-up, {c['deaths']} deaths")
    print(f"{ds.id}: follow-up linked for {s['n_with_follow_up']} participants, {s['n_events']} deaths, median "
          f"{s['median_follow_up_years']:.1f} years. Test the age gaps with: bioage run {ds.id} --outcome mortality")
    return 0


def cmd_import(a) -> int:
    from bioage.data import catalog
    from bioage.data.upload import dataset_from_csv
    try:
        ds = dataset_from_csv(Path(a.csv), name=a.name, age_column=a.age_column, id_column=a.id_column, sex_column=a.sex_column,
                              group_column=a.group_column, modality=a.modality, ds_id=a.id, filename=Path(a.csv).name,
                              followup_column=a.followup_column, event_column=a.event_column, followup_unit=a.followup_unit)
    except (ValueError, OSError) as exc:
        return _err(str(exc))
    catalog.save_dataset(ds)
    print(f"{ds.id}: {ds.n_samples} samples x {ds.X.shape[1]} features, modality {ds.modality}, kind upload")
    if ds.outcomes is not None:
        s = ds.outcome_summary()
        print(f"  follow-up: {s['n_with_follow_up']} samples, {s['n_events']} deaths, median {s['median_follow_up_years']:.1f} years")
    for n in ds.provenance.notes[1:] + ds.provenance.processing[1:]:
        print("  note:", n)
    return 0


# -------------------------------------------------------------------------------------------------- runs
def _execute(run_id: str) -> dict:
    from bioage import runs
    done = threading.Event()

    def watch() -> None:
        last = ""
        while not done.wait(0.4):
            try:
                st = runs.get_run(run_id)
            except (OSError, ValueError, FileNotFoundError):
                continue
            line = f"  {st.get('progress', 0):4.0%} {st.get('message', '')}"
            if line != last:
                print(line, file=sys.stderr)
                last = line

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        return runs.execute_run(run_id)
    finally:
        done.set()
        t.join(1)


def _finish(run_id: str, st: dict) -> int:
    from bioage import runs
    if st["state"] != "completed":
        print(f"{run_id}: {st['state']}: {st.get('error') or st.get('message')}", file=sys.stderr)
        return 1
    print(runs.get_run(run_id)["summary"])
    print(f"Report: {runs.run_dir(run_id) / 'report.html'}")
    return 0


def cmd_run(a) -> int:
    from bioage import runs
    cfg = json.loads(Path(a.config).read_text()) if a.config else {}
    cfg.update({k: v for k, v in {"models": a.models.split(",") if a.models else None, "n_repeats": a.repeats, "n_splits": a.folds,
                                   "seed": a.seed, "permutation_runs": a.permutations, "n_bootstrap": a.bootstrap,
                                   "permutation_workers": a.workers, "group_column": a.group_column,
                                   "stress": True if a.stress else None, "ablation": True if a.ablation else None,
                                   "nested_selection": a.nested, "inner_splits": a.inner_folds, "outcome": a.outcome}.items() if v is not None})
    try:
        rid = runs.create_run(a.dataset, cfg, label=a.label)
    except (ValueError, FileNotFoundError) as exc:
        return _err(str(exc))
    print(f"Run {rid}", file=sys.stderr)
    return _finish(rid, _execute(rid))


def cmd_external(a) -> int:
    from bioage import runs
    try:
        rid = runs.create_run(a.train, {"seed": a.seed, "n_bootstrap": a.bootstrap}, kind="external", test_dataset_id=a.test, model=a.model, label=a.label)
    except (ValueError, FileNotFoundError) as exc:
        return _err(str(exc))
    return _finish(rid, _execute(rid))


def cmd_runs(a) -> int:
    from bioage import runs
    rows = []
    for r in runs.list_runs():
        s = r.get("summary") or {}
        rows.append([r["run_id"], r["spec"]["kind"], r["state"], r["spec"]["dataset_id"], s.get("best_model") or s.get("model") or "",
                     f"{s['mae']:.2f}" if "mae" in s else "", (r["spec"].get("label") or "")[:30]])
    print(_table(rows, ["run", "kind", "state", "dataset", "model", "MAE", "label"]) if rows else "No runs yet. Try `bioage demo`.")
    return 0


def cmd_show(a) -> int:
    from bioage import runs
    from bioage.reporting import render_markdown
    try:
        print(render_markdown(runs.load_report(a.run)))
    except (ValueError, FileNotFoundError) as exc:
        return _err(str(exc))
    return 0


def cmd_predict(a) -> int:
    from bioage import runs
    from bioage.data.csvio import ID_COLUMNS, prediction_columns, read_table, safe_frame
    try:
        bundle = runs.load_bundle(a.run)
        df, notes = read_table(Path(a.csv).read_bytes(), text_columns=[a.id_column] if a.id_column else ID_COLUMNS)
        id_col, ages, age_notes = prediction_columns(df, a.id_column, a.age_column)
        warns = bundle.check_inputs(df)
        out = bundle.predict(df, ages)
    except (ValueError, OSError) as exc:
        return _err(str(exc))
    for n in notes + age_notes:
        print("note:", n, file=sys.stderr)
    for w in warns:
        print("warning:", w, file=sys.stderr)
    # The first column says who each prediction is for: the file's own ids where it has them, row numbers otherwise.
    ids = df[id_col].to_numpy() if id_col else range(1, len(df) + 1)
    out.insert(0, "row" if not id_col else id_col if id_col not in out.columns else f"{id_col}_in_file", ids)
    safe_frame(out.round(3)).to_csv(a.output or sys.stdout, index=False)
    if bundle.dataset_kind != "real":
        print(f"note: this model was trained on {bundle.dataset_kind} data; its predictions are not meaningful for real people.", file=sys.stderr)
    return 0


# ------------------------------------------------------------------------------------------- info/tools
def cmd_models(a) -> int:
    from bioage.models import zoo
    print(_table([[m["id"], m["family"], "yes" if m["available"] else "no: " + m["unavailable_reason"], m["label"]] for m in zoo.list_models()],
                 ["id", "family", "available", "label"]))
    return 0


def cmd_clocks(a) -> int:
    from bioage.benchmarks import clocks
    print(_table([[c["id"], c["state"], c["detail"][:90]] for c in clocks.clock_status()], ["clock", "state", "detail"]))
    print(f"\nPut official coefficient tables in {paths.reference_dir()} (see data/reference/README.md).")
    return 0


def cmd_doctor(a) -> int:
    import importlib.util
    from bioage.evaluation.protocol import environment_info
    print(f"BioAge-X {__version__}")
    for k, v in environment_info().items():
        print(f"  {k}: {v}")
    print("Optional packages (nothing is substituted silently when one is missing):")
    for pkg, why in [("xgboost", "XGBoost model"), ("shap", "TreeExplainer attributions"), ("starlette", "web app"), ("uvicorn", "web server"),
                     ("multipart", "file uploads in the web app")]:
        print(f"  {pkg:10s} {'installed' if importlib.util.find_spec(pkg) else 'missing  '}  ({why})")
    for name, p in (("data", paths.data_dir()), ("runs", paths.runs_dir())):
        try:
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".write-test"
            probe.write_text("x")
            probe.unlink()
            print(f"  {name} directory writable: {p}")
        except OSError as exc:
            print(f"  {name} directory NOT writable: {p} ({exc})")
            return 1
    return 0


def cmd_demo(a) -> int:
    """Build the two simulated cohorts and validate them. Everything produced is labelled as simulated."""
    from bioage import runs
    from bioage.data import catalog
    print("Demo on SIMULATED data. It shows that the software works; it says nothing about real people.", file=sys.stderr)
    for src, cfg in (("synthetic_clinical", {"n_repeats": 3, "permutation_runs": 10, "stress": True, "ablation": True,
                                             "outcome": "mortality"}),
                     ("synthetic_methylation", {"n_repeats": 2, "permutation_runs": 5})):
        catalog.build_source(src)
        rid = runs.create_run(src, cfg, label=f"Demo: {catalog.SOURCES[src].title}")
        print(f"Run {rid}", file=sys.stderr)
        rc = _finish(rid, _execute(rid))
        if rc:
            return rc
    return 0


def cmd_serve(a) -> int:
    try:
        import uvicorn
        import starlette  # noqa: F401
    except ImportError:
        return _err("the web app needs starlette and uvicorn: pip install 'bioage-x[web]'")
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.allow_remote:
        return _err("refusing to listen on a non-local address: the app has no login. Use --allow-remote only behind your own authentication.")
    uvicorn.run("bioage.web.app:app", host=a.host, port=a.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bioage", description="BioAge-X: validate biological-age models and apply them honestly.")
    p.add_argument("--version", action="version", version=f"BioAge-X {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("datasets", help="list available and local datasets").set_defaults(fn=cmd_datasets)

    f = sub.add_parser("fetch", help="download (real cohorts) or generate (simulated) a catalogued dataset")
    f.add_argument("source")
    f.add_argument("--refresh", action="store_true")
    f.set_defaults(fn=cmd_fetch)

    i = sub.add_parser("import", help="import your own CSV (one row per sample)")
    i.add_argument("csv")
    i.add_argument("--name", required=True)
    i.add_argument("--age-column", default="age")
    i.add_argument("--id-column", help="sample ids (default: id, sample_id or SEQN if present); never used as a predictor")
    i.add_argument("--sex-column")
    i.add_argument("--group-column")
    i.add_argument("--modality", choices=["clinical", "methylation"])
    i.add_argument("--id")
    i.add_argument("--followup-column", help="time from sampling to death or last contact; needs --event-column")
    i.add_argument("--event-column", help="1/dead or 0/alive at the end of follow-up")
    i.add_argument("--followup-unit", choices=["months", "years"], default="months")
    i.set_defaults(fn=cmd_import)

    o = sub.add_parser("outcomes", help="link NCHS mortality follow-up to a downloaded NHANES dataset")
    o.add_argument("dataset")
    o.add_argument("--refresh", action="store_true")
    o.set_defaults(fn=cmd_outcomes)

    r = sub.add_parser("run", help="validate models on a dataset")
    r.add_argument("dataset")
    r.add_argument("--models", help="comma-separated model ids")
    r.add_argument("--repeats", type=int)
    r.add_argument("--folds", type=int)
    r.add_argument("--seed", type=int)
    r.add_argument("--permutations", type=int)
    r.add_argument("--bootstrap", type=int)
    r.add_argument("--stress", action="store_true")
    r.add_argument("--ablation", action="store_true")
    r.add_argument("--outcome", choices=["mortality"], help="test the age gaps against the dataset's follow-up")
    r.add_argument("--nested", action=argparse.BooleanOptionalAction, default=None,
                   help="choose the model inside every training fold as well (default: on)")
    r.add_argument("--inner-folds", type=int, help="folds of the inner cross-validation used by nested selection (default 3)")
    r.add_argument("--workers", type=int, help="processes for the permutation test (default: up to 8; the result does not depend on it)")
    r.add_argument("--group-column", help="metadata column whose values must never be split across folds (a batch, plate or person)")
    r.add_argument("--config", help="JSON file with a validation configuration")
    r.add_argument("--label")
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("external", help="fit on one dataset, test on another")
    e.add_argument("train")
    e.add_argument("test")
    e.add_argument("--model", default="ridge")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--bootstrap", type=int, default=500)
    e.add_argument("--label")
    e.set_defaults(fn=cmd_external)

    sub.add_parser("runs", help="list runs").set_defaults(fn=cmd_runs)

    s = sub.add_parser("show", help="print a run's results as Markdown")
    s.add_argument("run")
    s.set_defaults(fn=cmd_show)

    pr = sub.add_parser("predict", help="apply a run's final model to a CSV (only use runs you created yourself)")
    pr.add_argument("run")
    pr.add_argument("csv")
    pr.add_argument("--age-column", help="column with chronological age in years (default: age, if the file has one)")
    pr.add_argument("--id-column", help="column that identifies each row, copied to the output (default: id, sample_id or SEQN)")
    pr.add_argument("-o", "--output")
    pr.set_defaults(fn=cmd_predict)

    sub.add_parser("models", help="list models").set_defaults(fn=cmd_models)
    sub.add_parser("clocks", help="status of the reference clocks").set_defaults(fn=cmd_clocks)
    sub.add_parser("doctor", help="check the environment").set_defaults(fn=cmd_doctor)
    sub.add_parser("demo", help="validate the simulated cohorts end to end").set_defaults(fn=cmd_demo)

    sv = sub.add_parser("serve", help="start the web app")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--allow-remote", action="store_true")
    sv.set_defaults(fn=cmd_serve)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - a CLI prints a one-line error instead of a traceback
        if "--debug" in (argv or sys.argv):
            raise
        return _err(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
