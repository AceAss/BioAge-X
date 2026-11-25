"""CSV uploads: strict, explicit about every problem, and always labelled as uploaded data."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from bioage.data import catalog
from bioage.data.synthetic import simulate_clinical, simulate_methylation
from bioage.data.upload import dataset_from_csv
from bioage.evaluation.leakage import audit_dataset


def _csv(n=120, seed=1, **extra) -> bytes:
    ds = simulate_clinical(n=n, seed=seed)
    df = ds.X.copy()
    df.insert(0, "age", ds.y.to_numpy())
    df.insert(0, "sample", [f"P{i:04d}" for i in range(len(df))])
    for k, v in extra.items():
        df[k] = v
    return df.to_csv(index=False).encode()


def test_clean_upload_round_trips_and_is_labelled_as_upload():
    ds = dataset_from_csv(_csv(), name="My clinic cohort", id_column="sample", filename="clinic.csv")
    assert ds.provenance.kind == "upload" and ds.modality == "clinical" and ds.X.shape == (120, 9)
    assert ds.X.index[0] == "P0000" and ds.id.startswith("upload-my-clinic-cohort-") and catalog.valid_dataset_id(ds.id)
    assert any("cannot verify" in n for n in ds.provenance.notes) and "clinic.csv" in ds.provenance.source
    catalog.save_dataset(ds)
    back = catalog.load_dataset(ds.id)
    assert back.fingerprint() == ds.fingerprint() and back.provenance.kind == "upload"
    assert audit_dataset(ds)["ok"]


def test_columns_are_found_case_insensitively_and_extras_are_reported_not_silently_used():
    raw = _csv(sex=["Male", "female", "F", "x"] * 30, note=["hello"] * 120, empty=[np.nan] * 120).decode().replace("age,", "AGE,", 1)
    ds = dataset_from_csv(raw.encode(), name="t", age_column="age", id_column="sample", sex_column="sex")
    assert "note" not in ds.X.columns and "empty" not in ds.X.columns and "sex" not in ds.X.columns
    assert any("ignored" in n for n in ds.provenance.notes)
    assert list(ds.meta["sex"][:4]) == ["M", "F", "F", "unknown"]


def test_rows_without_age_are_dropped_with_a_note_and_bad_ages_are_rejected():
    df = pd.read_csv(io.BytesIO(_csv()))
    df.loc[:4, "age"] = np.nan
    ds = dataset_from_csv(df.to_csv(index=False).encode(), name="t")
    assert ds.n_samples == 115 and any("5 row(s) without a numeric age" in n for n in ds.provenance.notes)
    df["age"] = df["age"] * 12  # months by mistake
    with pytest.raises(ValueError, match="between 0 and 120"):
        dataset_from_csv(df.to_csv(index=False).encode(), name="t")


def test_every_user_error_names_what_to_fix():
    good = _csv()
    with pytest.raises(ValueError, match="Give the dataset a name"):
        dataset_from_csv(good, name=" ")
    with pytest.raises(ValueError, match="empty"):
        dataset_from_csv(b"  \n", name="t")
    with pytest.raises(ValueError, match="No age column named 'years'.*Did you mean"):
        dataset_from_csv(good, name="t", age_column="years")
    with pytest.raises(ValueError, match="No sample id column"):
        dataset_from_csv(good, name="t", id_column="nope")
    with pytest.raises(ValueError, match="not unique"):
        dataset_from_csv(b"id,age,a,b\n" + b"\n".join(b"x,%d,1,2" % (20 + i) for i in range(30)), name="t", id_column="id")
    with pytest.raises(ValueError, match="Duplicate column"):
        dataset_from_csv(b"age,a,a\n" + b"\n".join(b"%d,1,2" % (20 + i) for i in range(30)), name="t")
    with pytest.raises(ValueError, match="at least 20"):
        dataset_from_csv(b"age,a,b\n30,1,2\n31,2,3\n", name="t")
    with pytest.raises(ValueError, match="Fewer than two numeric"):
        dataset_from_csv(b"age,a\n" + b"\n".join(b"%d,1" % (20 + i) for i in range(30)), name="t")
    with pytest.raises(ValueError, match="larger than"):
        dataset_from_csv(good, name="t", max_bytes=1000)
    with pytest.raises(ValueError, match="modality"):
        dataset_from_csv(good, name="t", modality="proteomics")


def test_semicolon_and_tab_delimiters_and_bom_are_accepted():
    txt = _csv().decode()
    for sep in (";", "\t"):
        ds = dataset_from_csv(("﻿" + txt.replace(",", sep)).encode("utf-8"), name="t")
        assert ds.X.shape == (120, 10) or ds.X.shape == (120, 9)  # the 'sample' column is a feature unless declared an id
        assert ds.provenance.kind == "upload"


def test_methylation_shape_is_inferred_and_a_leaky_upload_is_blocked_by_the_audit():
    m = simulate_methylation(n=60, p=300, n_informative=20, seed=2)
    df = m.X.copy()
    df.insert(0, "age", m.y.to_numpy())
    assert dataset_from_csv(df.to_csv(index=False).encode(), name="arr").modality == "methylation"
    leaky = pd.read_csv(io.BytesIO(_csv()))
    leaky["age_in_days"] = leaky["age"] * 365.25
    audit = audit_dataset(dataset_from_csv(leaky.to_csv(index=False).encode(), name="leaky", id_column="sample"))
    assert not audit["ok"] and any(f["severity"] == "critical" for f in audit["findings"])
