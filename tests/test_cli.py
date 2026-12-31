"""The command line: every command runs offline on simulated data and fails with a one-line message, not a traceback."""

from __future__ import annotations

import json

import pandas as pd

from bioage import cli, runs
from bioage.data.synthetic import simulate_clinical


def run_cli(capsys, *argv):
    rc = cli.main(list(argv))
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_listing_commands_work_without_any_data(capsys):
    rc, out, _ = run_cli(capsys, "datasets")
    assert rc == 0 and "nhanes_2017_2018" in out and "not downloaded" in out and "synthetic_clinical" in out
    rc, out, _ = run_cli(capsys, "models")
    assert rc == 0 and "ridge" in out and "elasticnet" in out
    rc, out, _ = run_cli(capsys, "clocks")
    assert rc == 0 and "phenoage" in out and "needs coefficients" not in out.lower() or "needs_coefficients" in out
    rc, out, _ = run_cli(capsys, "runs")
    assert rc == 0 and "No runs yet" in out
    rc, out, _ = run_cli(capsys, "doctor")
    assert rc == 0 and "BioAge-X" in out and "writable" in out


def test_fetch_validate_show_predict_round_trip(capsys, tmp_path):
    rc, out, _ = run_cli(capsys, "fetch", "synthetic_clinical")
    assert rc == 0 and "synthetic" in out and "800 samples" in out
    rc, out, err = run_cli(capsys, "run", "synthetic_clinical", "--models", "ridge", "--repeats", "1", "--folds", "3",
                           "--bootstrap", "0", "--label", "cli test")
    assert rc == 0 and "Report:" in out and "'best_model': 'ridge'" in out and err.startswith("Run ")
    rid = runs.list_runs()[0]["run_id"]
    rc, out, _ = run_cli(capsys, "runs")
    assert rid in out and "completed" in out and "cli test" in out
    rc, out, _ = run_cli(capsys, "show", rid)
    assert rc == 0 and out.startswith("# Validation on") and "simulated" in out.lower()
    X = simulate_clinical(n=10, seed=5)
    df = X.X.copy()
    df["age"] = X.y.to_numpy()
    csv = tmp_path / "new.csv"
    df.to_csv(csv, index=False)
    rc, out, err = run_cli(capsys, "predict", rid, str(csv))
    got = pd.read_csv(pd.io.common.StringIO(out))
    assert rc == 0 and len(got) == 10 and {"predicted_age", "lower", "upper", "acceleration_residual"} <= set(got.columns)
    assert "simulated" in err.lower() or "synthetic" in err.lower()  # the user is told the model was trained on simulated data
    assert got.columns[0] == "row" and got["row"].tolist() == list(range(1, 11))
    # ids from the file come through, as text and safe to open in a spreadsheet; a semicolon file with decimal commas works
    df.insert(0, "SEQN", ["=1+1"] + [f"{i:04d}" for i in range(1, 10)])
    df.to_csv(csv, index=False, sep=";", decimal=",")
    rc, out, err = run_cli(capsys, "predict", rid, str(csv))
    got = pd.read_csv(pd.io.common.StringIO(out), dtype={"SEQN": str})
    assert rc == 0 and got.columns[0] == "SEQN" and got["SEQN"].tolist()[:3] == ["'=1+1", "0001", "0002"]
    assert "note: Numbers were read with a decimal comma" in err
    rc, _, err = run_cli(capsys, "predict", rid, str(csv), "--id-column", "patient")
    assert rc != 0 and "No id column named 'patient'" in err and "Traceback" not in err


def test_import_and_external_validation(capsys, tmp_path):
    a, b = simulate_clinical(n=200, seed=1), simulate_clinical(n=100, seed=2)
    for name, ds in (("a", a), ("b", b)):
        df = ds.X.copy()
        df.insert(0, "Age", ds.y.to_numpy())
        df.to_csv(tmp_path / f"{name}.csv", index=False)
        rc, out, _ = run_cli(capsys, "import", str(tmp_path / f"{name}.csv"), "--name", f"Cohort {name}", "--id", f"cohort-{name}")
        assert rc == 0 and f"cohort-{name}" in out and "kind upload" in out
    rc, out, _ = run_cli(capsys, "external", "cohort-a", "cohort-b", "--bootstrap", "50")
    assert rc == 0 and "'kind': 'external'" in out


def test_errors_are_one_line_and_nonzero(capsys, tmp_path):
    for argv, needle in [(("fetch", "nope"), "unknown source"), (("run", "not-there"), "not available locally"),
                         (("show", "20990101-000000-abcdef"), "No such"), (("predict", "bad", "x.csv"), "Invalid run id")]:
        rc, out, err = run_cli(capsys, *argv)
        assert rc != 0 and "Traceback" not in err and err.count("\n") <= 2, (argv, err)
    (tmp_path / "bad.csv").write_text("age,a\n1,2\n")
    rc, _, err = run_cli(capsys, "import", str(tmp_path / "bad.csv"), "--name", "x")
    assert rc == 2 and "at least 20" in err


def test_serve_refuses_a_public_address_without_an_explicit_flag(capsys):
    rc, _, err = run_cli(capsys, "serve", "--host", "0.0.0.0")
    assert rc == 2 and "no login" in err


def test_demo_runs_both_simulated_cohorts(capsys, monkeypatch):
    # shrink the work: the demo's purpose here is wiring, the protocol itself is tested elsewhere
    real = runs.create_run
    monkeypatch.setattr(runs, "create_run", lambda ds, cfg=None, **k: real(ds, {"n_repeats": 1, "n_splits": 3, "n_bootstrap": 0,
                                                                              "models": ["ridge"], "reference_clocks": False}, **k))
    rc, out, err = run_cli(capsys, "demo")
    assert rc == 0 and "SIMULATED" in err and out.count("Report:") == 2
    assert [r["spec"]["dataset_id"] for r in runs.list_runs()] == ["synthetic_methylation", "synthetic_clinical"]


def test_example_configs_are_valid_and_flags_override_them(capsys):
    from pathlib import Path

    from bioage.evaluation.protocol import ValidationConfig

    folder = Path(__file__).resolve().parents[1] / "configs"
    files = sorted(folder.glob("*.json"))
    assert {f.name for f in files} >= {"quick.json", "standard.json", "thorough.json"}
    for f in files:
        ValidationConfig(**json.loads(f.read_text())).validate()  # unknown keys or out-of-range values would raise
    assert run_cli(capsys, "fetch", "synthetic_clinical")[0] == 0
    rc, out, _ = run_cli(capsys, "run", "synthetic_clinical", "--config", str(folder / "quick.json"), "--models", "ridge",
                         "--permutations", "3", "--bootstrap", "50", "--repeats", "1", "--folds", "3")
    assert rc == 0 and "Report:" in out
    cfg = runs.get_run(runs.list_runs()[0]["run_id"])["spec"]["config"]
    assert cfg["stress"] is True            # taken from the file
    assert cfg["permutation_runs"] == 3     # the flag wins over the file's 20


def test_run_accepts_worker_and_group_flags(capsys):
    assert run_cli(capsys, "fetch", "synthetic_clinical")[0] == 0
    rc, out, _ = run_cli(capsys, "run", "synthetic_clinical", "--models", "ridge", "--permutations", "2", "--bootstrap", "0",
                         "--repeats", "1", "--folds", "3", "--workers", "1")
    assert rc == 0 and "Report:" in out
    cfg = runs.get_run(runs.list_runs()[0]["run_id"])["spec"]["config"]
    assert cfg["permutation_workers"] == 1
    # a group column that does not exist is refused with a message, not a traceback
    rc, _, err = run_cli(capsys, "run", "synthetic_clinical", "--models", "ridge", "--repeats", "1", "--folds", "3",
                         "--group-column", "no_such_column")
    assert rc != 0 and "no_such_column" in err


def test_link_follow_up_and_test_the_gaps_against_it(capsys, tmp_path, monkeypatch):
    from bioage.data import catalog, mortality, nhanes
    from tests.helpers.fixtures import write_lmf, write_nhanes_cycle

    monkeypatch.setenv("BIOAGE_MORTALITY_BASE_URL", "http://127.0.0.1:9")     # offline: the file is placed by hand
    raw = tmp_path / "data" / "raw"
    write_nhanes_cycle(raw, label="2017-2018", suffix="J", folder=2017, n=400)
    ds = nhanes.build_dataset(["2017-2018"], raw)
    catalog.save_dataset(ds)
    rows = [{"seqn": int(s), "mortstat": int(i % 7 == 0), "permth_exm": 6 + i % 30} for i, s in enumerate(ds.meta["seqn"])]
    write_lmf(raw / "mortality" / mortality.CYCLE_FILES["2017-2018"], rows)

    rc, out, err = run_cli(capsys, "run", ds.id, "--outcome", "mortality")
    assert rc == 2 and "no follow-up" in err
    rc, out, _ = run_cli(capsys, "outcomes", ds.id)
    assert rc == 0 and "follow-up linked for" in out and "--outcome mortality" in out
    rc, out, _ = run_cli(capsys, "datasets")
    assert "+ follow-up" in out
    rc, _, _ = run_cli(capsys, "run", ds.id, "--models", "ridge", "--repeats", "1", "--bootstrap", "0", "--no-nested",
                       "--outcome", "mortality")
    assert rc == 0
    rep = runs.load_report(runs.list_runs()[0]["run_id"])
    assert rep["outcomes"]["status"] == "ok" and rep["outcomes"]["outcome"]["type"] == "linked_mortality"


def test_import_with_follow_up_columns(capsys, tmp_path):
    ds = simulate_clinical(n=60, seed=4)
    df = ds.X.copy()
    df.insert(0, "Age", ds.y.to_numpy())
    df["years"] = (ds.outcomes["time_months"] / 12).round(2).to_numpy()
    df["died"] = ds.outcomes["event"].astype(int).to_numpy()
    df.to_csv(tmp_path / "f.csv", index=False)
    rc, out, _ = run_cli(capsys, "import", str(tmp_path / "f.csv"), "--name", "Follow", "--followup-column", "years",
                         "--event-column", "died", "--followup-unit", "years")
    assert rc == 0 and "follow-up: 60 samples" in out
    rc, _, err = run_cli(capsys, "import", str(tmp_path / "f.csv"), "--name", "Follow", "--followup-column", "years")
    assert rc == 2 and "both" in err
