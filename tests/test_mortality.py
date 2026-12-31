"""NCHS Linked Mortality Files: reading the fixed-width layout, linking by respondent number, and follow-up in datasets."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bioage.data import catalog, mortality, nhanes
from bioage.data.fetch import FetchError
from bioage.data.schema import Dataset, Provenance
from bioage.data.synthetic import simulate_clinical
from bioage.data.upload import dataset_from_csv
from tests.helpers.fixtures import linkage_rows, lmf_line, nhanes_dataset, serve_mortality, write_lmf

# Written out column by column so that the test does not depend on the fixture writer: SEQN 1-6, ELIGSTAT 15, MORTSTAT 16,
# UCOD_LEADING 17-19, DIABETES 20, HYPERTEN 21, PERMTH_INT 43-45, PERMTH_EXM 46-48.
LINE = "93703 " + " " * 8 + "1" + "1" + "002" + "0" + "1" + " " * 21 + " 14" + " 13"


class TestParse:
    def test_reads_each_field_from_its_columns(self, tmp_path):
        assert len(LINE) == 48
        f = tmp_path / "x.dat"
        f.write_text(LINE + "\n")
        row = mortality.parse_lmf(f).iloc[0]
        assert (row["seqn"], row["eligstat"], row["mortstat"], row["ucod_leading"]) == (93703, 1, 1, 2)
        assert (row["diabetes"], row["hyperten"], row["permth_int"], row["permth_exm"]) == (0, 1, 14, 13)

    def test_blank_and_dot_mean_missing_and_trailing_blanks_may_be_stripped(self, tmp_path):
        f = tmp_path / "x.dat"
        f.write_text(lmf_line(93704, eligstat=2).rstrip() + "\r\n" + lmf_line(93705, eligstat=1, mortstat=".") + "\n")
        t = mortality.parse_lmf(f).set_index("seqn")
        assert np.isnan(t.loc[93704, "mortstat"]) and np.isnan(t.loc[93704, "permth_exm"])
        assert np.isnan(t.loc[93705, "mortstat"])

    def test_six_digit_respondent_numbers_are_read_whole(self, tmp_path):
        f = write_lmf(tmp_path / "x.dat", [{"seqn": 102956, "mortstat": 0, "permth_int": 25, "permth_exm": 24}])
        assert mortality.parse_lmf(f)["seqn"].iloc[0] == 102956

    @pytest.mark.parametrize("content", ["<!DOCTYPE html>\n<html><body>Not found</body></html>\n", "", "SEQN,MORTSTAT\n93703,1\n"])
    def test_something_else_is_rejected(self, tmp_path, content):
        f = tmp_path / "x.dat"
        f.write_text(content)
        with pytest.raises(ValueError):
            mortality.parse_lmf(f)

    def test_a_respondent_listed_twice_is_rejected(self, tmp_path):
        f = write_lmf(tmp_path / "x.dat", [{"seqn": 1, "mortstat": 0, "permth_exm": 3}] * 2)
        with pytest.raises(ValueError, match="twice"):
            mortality.parse_lmf(f)

    def test_a_few_unreadable_lines_are_tolerated_but_not_many(self, tmp_path):
        good = [lmf_line(1000 + i, mortstat=0, permth_exm=10) for i in range(200)]
        f = tmp_path / "x.dat"
        f.write_text("\n".join(good + ["garbage"]) + "\n")
        assert len(mortality.parse_lmf(f)) == 200
        f.write_text("\n".join(good + ["garbage"] * 3) + "\n")
        with pytest.raises(ValueError, match="does not look like"):
            mortality.parse_lmf(f)


class TestLink:
    def test_follow_up_counts_and_exclusions(self, tmp_path):
        ds = nhanes_dataset(tmp_path)
        rows, seqn = linkage_rows(ds, "2017-2018")
        table = mortality.parse_lmf(write_lmf(tmp_path / "m.dat", rows))
        outcomes, counts = mortality.link(ds.meta, {"2017-2018": table})
        assert list(outcomes.index) == list(ds.X.index)
        by_situation = {i: outcomes.iloc[i::6] for i in range(6)}
        assert (by_situation[0]["event"] == 0).all() and (by_situation[0]["time_months"] == 29).all()
        assert (by_situation[1]["event"] == 1).all() and (by_situation[1]["time_months"] == 11).all()
        assert (by_situation[1]["cause"] == 1).all() and by_situation[0]["cause"].isna().all()
        for i in (2, 3, 4, 5):
            assert by_situation[i][["time_months", "event"]].isna().all().all()
        c = counts["2017-2018"]
        assert c["participants"] == len(seqn) == ds.n_samples
        assert c["deaths"] == int((outcomes["event"] == 1).sum())
        assert c["with_follow_up_from_exam"] == int(outcomes["event"].notna().sum())
        assert c["in_mortality_file"] == sum(1 for i in range(len(seqn)) if i % 6 != 5)

    def test_each_cycle_is_joined_to_its_own_file(self, tmp_path):
        ds = nhanes_dataset(tmp_path, ("2015-2016", "2017-2018"))
        tables = {}
        for cycle, months in (("2015-2016", 50), ("2017-2018", 20)):
            seqn = ds.meta.loc[ds.meta["cycle"] == cycle, "seqn"]
            rows = [{"seqn": int(s), "mortstat": 0, "permth_exm": months} for s in seqn]
            tables[cycle] = mortality.parse_lmf(write_lmf(tmp_path / f"{cycle}.dat", rows))
        outcomes, _ = mortality.link(ds.meta, tables)
        assert set(outcomes.loc[ds.meta["cycle"] == "2015-2016", "time_months"]) == {50.0}
        assert set(outcomes.loc[ds.meta["cycle"] == "2017-2018", "time_months"]) == {20.0}


class TestAttach:
    def test_downloads_caches_saves_and_keeps_the_fingerprint(self, tmp_path, local_http_server, monkeypatch):
        www, url = local_http_server
        monkeypatch.setenv("BIOAGE_MORTALITY_BASE_URL", url)
        ds = nhanes_dataset(tmp_path)
        source = serve_mortality(www, ds)
        linked = mortality.attach_mortality(ds, tmp_path / "data" / "raw")
        assert linked.fingerprint() == ds.fingerprint() and ds.outcomes is None
        s = linked.summary()["outcomes"]
        assert s["type"] == "linked_mortality" and s["n_events"] > 0 and s["n_with_follow_up"] < ds.n_samples
        info = linked.outcome_info
        assert info["follow_up_end"] == "2019-12-31" and info["files"][0]["sha256"] and "path" not in info["files"][0]
        assert (tmp_path / "data" / "raw" / "mortality" / source.name).exists()
        source.unlink()                                             # the second time, the cached copy is used
        again = mortality.attach_mortality(ds, tmp_path / "data" / "raw")
        assert again.outcomes_sha256() == linked.outcomes_sha256()
        catalog.save_dataset(linked)
        reloaded = catalog.load_dataset(linked.id)
        pd.testing.assert_frame_equal(reloaded.outcomes, linked.outcomes)
        assert reloaded.outcomes_sha256() == linked.outcomes_sha256() and reloaded.outcome_info == info
        assert json.dumps(catalog.list_datasets()[0]["outcomes"])

    def test_an_error_page_is_rejected_and_not_kept(self, tmp_path, local_http_server, monkeypatch):
        www, url = local_http_server
        monkeypatch.setenv("BIOAGE_MORTALITY_BASE_URL", url)
        ds = nhanes_dataset(tmp_path)
        (www / mortality.CYCLE_FILES["2017-2018"]).write_text("<html>moved</html>")
        with pytest.raises(FetchError):
            mortality.attach_mortality(ds, tmp_path / "data" / "raw")
        assert not (tmp_path / "data" / "raw" / "mortality" / mortality.CYCLE_FILES["2017-2018"]).exists()

    def test_a_file_placed_by_hand_is_used_without_the_network(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BIOAGE_MORTALITY_BASE_URL", "http://127.0.0.1:9")     # nothing listens here
        ds = nhanes_dataset(tmp_path)
        rows, _ = linkage_rows(ds, "2017-2018")
        write_lmf(tmp_path / "data" / "raw" / "mortality" / mortality.CYCLE_FILES["2017-2018"], rows)
        assert mortality.attach_mortality(ds, tmp_path / "data" / "raw").outcomes is not None

    def test_only_nhanes_data_can_be_linked(self, tmp_path):
        ds = simulate_clinical(n=50)
        with pytest.raises(ValueError, match="NHANES"):
            mortality.attach_mortality(ds, tmp_path)

    def test_a_rebuild_keeps_the_follow_up_of_identical_data(self, tmp_path, monkeypatch):
        ds = nhanes_dataset(tmp_path)
        rows, _ = linkage_rows(ds, "2017-2018")
        outcomes, counts = mortality.link(ds.meta, {"2017-2018": mortality.parse_lmf(write_lmf(tmp_path / "m.dat", rows))})
        catalog.save_dataset(replace(ds, outcomes=outcomes, outcome_info={"type": "linked_mortality"}))
        monkeypatch.setattr(nhanes, "fetch_and_build", lambda cycles, raw, **kw: nhanes_dataset(tmp_path))
        rebuilt = catalog.build_source("nhanes_2017_2018")
        assert rebuilt.outcomes is not None and catalog.load_dataset(rebuilt.id).outcomes is not None
        shutil.rmtree(tmp_path / "data" / "datasets")
        assert catalog.build_source("nhanes_2017_2018").outcomes is None


class TestDatasetFollowUp:
    def _ds(self, **kw):
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=["x", "y", "z"])
        return Dataset(id="d", name="d", X=X, y=pd.Series([30.0, 40.0, 50.0], index=X.index), meta=pd.DataFrame(index=X.index),
                       modality="clinical", provenance=Provenance(kind="upload", source="t"), **kw)

    def test_rows_are_aligned_and_missing_samples_have_none(self):
        o = pd.DataFrame({"time_months": [5, 7], "event": [1, 0]}, index=["z", "x"])
        ds = self._ds(outcomes=o)
        assert ds.outcomes.loc["x", "time_months"] == 7 and ds.outcomes.loc["y"].isna().all()
        assert ds.outcome_summary()["n_with_follow_up"] == 2 and ds.outcome_summary()["n_events"] == 1

    @pytest.mark.parametrize("bad", [
        pd.DataFrame({"time_months": [1.0], "event": [np.nan]}, index=["x"]),
        pd.DataFrame({"time_months": [-1.0], "event": [0.0]}, index=["x"]),
        pd.DataFrame({"time_months": [1.0], "event": [2.0]}, index=["x"]),
        pd.DataFrame({"time_months": [1.0], "event": [0.0]}, index=["nobody"]),
        pd.DataFrame({"time_months": [1.0]}, index=["x"]),
    ])
    def test_inconsistent_follow_up_is_refused(self, bad):
        with pytest.raises(ValueError):
            self._ds(outcomes=bad)

    def test_simulated_follow_up_is_labelled_and_leaves_the_features_alone(self):
        ds = simulate_clinical(n=200)
        assert ds.outcome_info["type"] == "simulated" and "SIMULATED" in ds.outcome_info["description"]
        assert ds.outcomes["event"].sum() > 0 and ds.outcomes["time_months"].between(1, 60).all()


class TestUploadFollowUp:
    CSV = "age,crp,glucose,months,status\n" + "".join(
        f"{30 + i},{1 + i % 3},{5 + i % 4},{10 + i},{'dead' if i % 5 == 0 else 'alive'}\n" for i in range(30))

    def test_follow_up_columns_are_read_and_never_become_features(self):
        ds = dataset_from_csv(self.CSV.encode(), name="t", followup_column="months", event_column="status")
        assert list(ds.X.columns) == ["crp", "glucose"]
        assert ds.outcomes["event"].sum() == 6 and ds.outcomes["time_months"].iloc[0] == 10
        assert ds.outcome_info["type"] == "user_follow_up"

    def test_years_numbers_and_gaps(self):
        csv = "age,a,b,t,e\n" + "".join(f"{30 + i},{i},{i * 2},{'' if i == 3 else 2},{i % 2}.0\n" for i in range(30))
        ds = dataset_from_csv(csv.encode(), name="t", followup_column="t", event_column="e", followup_unit="years")
        assert ds.outcomes["time_months"].dropna().unique().tolist() == [24.0]
        assert ds.outcomes.iloc[3].isna().all() and any("lack follow-up" in n for n in ds.provenance.notes)

    @pytest.mark.parametrize("kw,match", [
        ({"followup_column": "months"}, "both"),
        ({"followup_column": "months", "event_column": "status", "followup_unit": "weeks"}, "months"),
        ({"followup_column": "months", "event_column": "glucose"}, "event column"),
    ])
    def test_wrong_input_is_explained(self, kw, match):
        with pytest.raises(ValueError, match=match):
            dataset_from_csv(self.CSV.encode(), name="t", **kw)


def test_the_audit_warns_when_death_information_is_among_the_features():
    from bioage.evaluation.leakage import audit_dataset

    ds = simulate_clinical(n=60)
    bad = replace(ds, X=ds.X.assign(permth_exm=np.arange(60.0)))
    found = audit_dataset(bad)
    assert found["ok"] and any("permth_exm" in f["message"] and f["severity"] == "warning" for f in found["findings"])
