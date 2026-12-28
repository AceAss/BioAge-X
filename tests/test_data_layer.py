"""Data layer: Dataset container, NHANES and GEO loaders, verified downloads, catalogue, simulators.

Everything runs offline. Downloads are exercised against a local HTTP server that serves files written
in the real formats (SAS transport, gzip series matrix), so the code paths are the production ones.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import socket

import numpy as np
import pandas as pd
import pytest

from bioage import paths
from bioage.data import catalog, geo, nhanes
from bioage.data.fetch import (
    FetchError, Manifest, download_file, fetch_to_raw, sha256_file, url_allowed, validate_gzip, validate_xpt,
)
from bioage.data.schema import KIND_REAL, KIND_SYNTHETIC, Dataset, Provenance
from bioage.data.synthetic import simulate_clinical, simulate_methylation
from tests.helpers.fixtures import nhanes_frames, write_nhanes_cycle, write_series_matrix
from tests.helpers.xport import write_xpt


def _tiny(n=12, p=4, seed=0, **kw) -> Dataset:
    rng = np.random.default_rng(seed)
    ids = [f"s{i}" for i in range(n)]
    X = pd.DataFrame(rng.normal(size=(n, p)), index=ids, columns=[f"f{j}" for j in range(p)])
    args = dict(id="tiny", name="Tiny", X=X, y=pd.Series(rng.uniform(20, 80, n), index=ids),
                meta=pd.DataFrame({"sex": ["F", "M"] * (n // 2)}, index=ids), modality="clinical",
                provenance=Provenance(kind=KIND_SYNTHETIC, source="unit test"))
    args.update(kw)
    return Dataset(**args)


# =============================================================================== Dataset
class TestDataset:
    def test_validates_inputs(self):
        ds = _tiny()
        with pytest.raises(ValueError, match="kind"):
            Provenance(kind="made-up", source="x")
        bad_y = ds.y.copy()
        bad_y.iloc[0] = np.nan
        with pytest.raises(ValueError, match="missing or non-finite"):
            _tiny(y=bad_y)
        with pytest.raises(ValueError, match="plausible"):
            _tiny(y=pd.Series(np.full(12, 150.0), index=ds.X.index))
        with pytest.raises(ValueError, match="plausible"):
            _tiny(y=pd.Series(np.full(12, -1.0), index=ds.X.index))
        X = ds.X.copy()
        X["txt"] = "a"
        with pytest.raises(ValueError, match="numeric"):
            _tiny(X=X)
        dup = ds.X.copy()
        dup.index = ["s0"] * 12
        with pytest.raises(ValueError, match="unique"):
            _tiny(X=dup, y=pd.Series(np.arange(20.0, 32.0), index=dup.index), meta=pd.DataFrame(index=dup.index))

    def test_target_alignment_rules(self):
        ds = _tiny()
        shuffled = ds.y.sample(frac=1.0, random_state=1)  # same ids, different order -> aligned by id
        assert _tiny(y=shuffled).y.equals(ds.y)
        positional = _tiny(y=pd.Series(ds.y.to_numpy()))  # RangeIndex, same length -> positional
        np.testing.assert_allclose(positional.y.to_numpy(), ds.y.to_numpy())
        with pytest.raises(ValueError, match="does not match"):
            _tiny(y=pd.Series(ds.y.to_numpy(), index=[f"other{i}" for i in range(12)]))

    def test_wide_matrices_are_float32_narrow_ones_float64(self):
        wide = pd.DataFrame(np.random.default_rng(0).random((6, 5001)), index=list("abcdef"))
        ds = _tiny(n=6, X=wide, y=pd.Series(np.linspace(20, 70, 6), index=list("abcdef")),
                   meta=pd.DataFrame(index=list("abcdef")))
        assert ds.X.dtypes.unique().tolist() == [np.dtype("float32")]
        assert _tiny().X.dtypes.unique().tolist() == [np.dtype("float64")]

    def test_save_load_round_trip(self, tmp_path):
        ds = simulate_methylation(n=60, p=300, n_informative=20)
        out = ds.save(tmp_path / "store")
        back = Dataset.load(out)
        assert back.fingerprint() == ds.fingerprint()
        assert back.provenance.to_dict() == ds.provenance.to_dict()
        assert list(back.meta.columns) == list(ds.meta.columns)
        pd.testing.assert_frame_equal(back.meta, ds.meta, check_dtype=False)
        assert back.extras["truth"]["informative_features"] == ds.extras["truth"]["informative_features"]
        assert back.feature_groups == ds.feature_groups
        assert np.array_equal(np.isnan(back.X.to_numpy()), np.isnan(ds.X.to_numpy()))

    def test_reference_block_is_kept_apart_saved_and_left_out_of_the_fingerprint(self, tmp_path):
        rng = np.random.default_rng(4)
        base = _tiny()
        ref = pd.DataFrame(rng.normal(size=(12, 3)), index=base.X.index, columns=["f0", "r1", "r2"])   # f0 is already in X
        ds = _tiny(reference_X=ref)
        assert list(ds.reference_X.columns) == ["r1", "r2"] and ds.n_reference_features == 2          # a column of X is not repeated
        assert ds.n_features == 4 and list(ds.X.columns) == list(base.X.columns)
        assert ds.fingerprint() == base.fingerprint()                                                 # a model sees X alone
        assert ds.summary()["n_reference_features"] == 2 and "n_reference_features" not in base.summary()
        json.dumps(ds.summary())
        back = Dataset.load(ds.save(tmp_path / "store"))
        assert list(back.reference_X.columns) == ["r1", "r2"]
        np.testing.assert_array_equal(back.reference_X.to_numpy(), ds.reference_X.to_numpy())
        assert back.fingerprint() == ds.fingerprint()
        assert Dataset.load(base.save(tmp_path / "plain")).reference_X is None                        # stores without a block still load
        with pytest.raises(ValueError, match="exactly the samples"):
            _tiny(reference_X=ref.iloc[:-1])
        with pytest.raises(ValueError, match="numeric"):
            _tiny(reference_X=ref.assign(r1="a"))
        assert _tiny(reference_X=ref[["f0"]]).reference_X is None                                    # nothing is left once X's own column goes

    def test_fingerprint_is_sensitive_to_values_names_order_and_target(self):
        a = _tiny()
        assert a.fingerprint() == _tiny().fingerprint()
        b = _tiny()
        b.X.iloc[0, 0] += 1e-9
        assert a.fingerprint() != b.fingerprint()
        c = _tiny(X=a.X.rename(columns={"f0": "g0"}))
        assert a.fingerprint() != c.fingerprint()
        d = _tiny()
        d.y.iloc[3] += 0.5
        assert a.fingerprint() != d.fingerprint()
        e = _tiny(X=a.X.iloc[::-1], y=a.y.iloc[::-1], meta=a.meta.iloc[::-1])
        assert a.fingerprint() != e.fingerprint()  # order-sensitive by design

    def test_save_is_atomic_and_replaces_existing(self, tmp_path, monkeypatch):
        ds = _tiny()
        ds.save(tmp_path)
        newer = _tiny(seed=1)
        newer.save(tmp_path)
        assert Dataset.load(tmp_path / "tiny").fingerprint() == newer.fingerprint()

        def boom(*a, **k):
            raise OSError("disk full")
        monkeypatch.setattr(np, "savez_compressed", boom)
        with pytest.raises(OSError):
            _tiny(seed=2).save(tmp_path)
        monkeypatch.undo()
        assert Dataset.load(tmp_path / "tiny").fingerprint() == newer.fingerprint()  # old copy untouched
        assert [p.name for p in tmp_path.iterdir()] == ["tiny"]  # no temp directories left behind

    def test_summary_reports_missingness_and_sex(self):
        ds = _tiny()
        ds.X.iloc[0, 0] = np.nan
        ds.X.iloc[1, 1] = np.nan
        s = ds.summary()
        assert s["n_samples"] == 12 and s["n_features"] == 4 and s["kind"] == "synthetic"
        assert s["missingness"]["features_with_missing"] == 2 and s["missingness"]["samples_with_missing"] == 2
        assert s["sex"] == {"F": 6, "M": 6}
        assert sum(s["age"]["histogram"]["counts"]) == 12
        json.dumps(s)  # must be JSON-serialisable as is


# =================================================================================== XPT
class TestXpt:
    def test_zero_is_decoded_as_exactly_zero(self, tmp_path):
        p = tmp_path / "Z.xpt"
        write_xpt(p, pd.DataFrame({"SEQN": [1.0, 2.0, 3.0, 4.0], "X": [0.0, 1.5, np.nan, 0.0]}))
        df = nhanes.read_xpt(p)
        assert df["X"].iloc[0] == 0.0 and df["X"].iloc[3] == 0.0  # pandas alone returns 5.4e-79
        assert df["X"].iloc[1] == 1.5 and np.isnan(df["X"].iloc[2])
        assert df["SEQN"].dtype == np.int64

    def test_requires_seqn(self, tmp_path):
        p = tmp_path / "N.xpt"
        write_xpt(p, pd.DataFrame({"A": [1.0, 2.0]}))
        with pytest.raises(ValueError, match="SEQN"):
            nhanes.read_xpt(p)

    def test_validator_rejects_html_and_accepts_xpt(self, tmp_path):
        good = tmp_path / "g.xpt"
        write_xpt(good, pd.DataFrame({"SEQN": [1.0]}))
        validate_xpt(good)
        bad = tmp_path / "b.xpt"
        bad.write_text("<html><body>Page not found</body></html>")
        with pytest.raises(FetchError, match="not a SAS transport"):
            validate_xpt(bad)


# ================================================================================= NHANES
class TestNhanesHarmonise:
    CYC = nhanes.CYCLES["2017-2018"]

    def _expected_ids(self, frames):
        demo = frames["DEMO"]
        ok = demo[(demo.RIDSTATR == 2) & (demo.RIDAGEYR >= 20) & (demo.RIDAGEYR <= 79)]
        no_result = set(frames["DEMO"].SEQN.iloc[[10, 11, 12, 13]])  # missing CBC (10, 11), hsCRP (12), ALP (13)
        return set(ok.SEQN) - no_result

    def test_exclusions_and_attrition(self):
        frames = nhanes_frames()
        table, counts = nhanes.harmonise_cycle(frames, self.CYC)
        expected = self._expected_ids(frames)
        assert set(table["seqn"]) == expected and len(table) == len(expected)
        assert table["chronological_age"].between(20, 79).all()  # 80 is top-coded -> excluded; infants excluded
        assert counts["participants_in_demo_file"] == 120
        assert counts["after_examined_status"] == 120 - 4
        assert counts["with_all_nine_biomarkers"] == len(expected)
        assert counts["with_all_nine_biomarkers"] + counts["dropped_missing_biomarker"] == counts["after_age_filter"]
        assert table.index[0].startswith("2017-2018:")

    def test_conventional_and_si_variables_give_identical_features(self):
        si, c_si = nhanes.harmonise_cycle(nhanes_frames(si_units=True), self.CYC)
        conv, c_conv = nhanes.harmonise_cycle(nhanes_frames(si_units=False), self.CYC)
        pd.testing.assert_frame_equal(si[nhanes.FEATURES], conv[nhanes.FEATURES], rtol=1e-9)
        assert "LBDSALSI" in c_si["variables_used"]["albumin_g_L"]
        assert "LBXSAL x 10" in c_conv["variables_used"]["albumin_g_L"]

    def test_unit_conversions_are_applied(self):
        frames = nhanes_frames()
        table, _ = nhanes.harmonise_cycle(frames, self.CYC)
        row = table.iloc[0]
        seqn = int(row["seqn"])
        src_crp = float(frames["HSCRP"].set_index("SEQN").loc[seqn, "LBXHSCRP"])
        assert row["crp_mg_dL"] == pytest.approx(src_crp * 0.1)  # mg/L -> mg/dL
        assert 35 < table["albumin_g_L"].median() < 50          # g/L, not g/dL
        assert 40 < table["creatinine_umol_L"].median() < 140   # umol/L, not mg/dL
        assert 3 < table["glucose_mmol_L"].median() < 12        # mmol/L, not mg/dL

    def test_nonpositive_crp_is_dropped_not_log_transformed(self):
        frames = nhanes_frames()
        target = int(frames["DEMO"].loc[(frames["DEMO"].RIDSTATR == 2) & frames["DEMO"].RIDAGEYR.between(20, 79)].SEQN.iloc[20])
        frames["HSCRP"].loc[frames["HSCRP"].SEQN == target, "LBXHSCRP"] = 0.0
        table, _ = nhanes.harmonise_cycle(frames, self.CYC)
        assert target not in set(table["seqn"])
        assert (table["crp_mg_dL"] > 0).all()

    def test_sex_weights_and_metadata_columns(self):
        table, _ = nhanes.harmonise_cycle(nhanes_frames(), self.CYC)
        assert set(table["sex"].unique()) <= {"M", "F"}
        assert table["exam_weight"].notna().all() and (table["cycle"] == "2017-2018").all()

    def test_missing_component_or_variable_is_an_error(self):
        frames = nhanes_frames()
        with pytest.raises(ValueError, match="Missing NHANES components"):
            nhanes.harmonise_cycle({k: v for k, v in frames.items() if k != "CBC"}, self.CYC)
        frames["BIOPRO"] = frames["BIOPRO"].drop(columns=["LBXSAPSI"])
        with pytest.raises(ValueError, match="alp_U_L"):
            nhanes.harmonise_cycle(frames, self.CYC)

    def test_build_dataset_from_local_files(self):
        write_nhanes_cycle(paths.raw_dir(), label="2017-2018", suffix="J")
        ds = nhanes.build_dataset(["2017-2018"], paths.raw_dir())
        assert ds.id == "nhanes_2017_2018" and ds.modality == "clinical" and ds.provenance.kind == KIND_REAL
        assert list(ds.X.columns) == nhanes.FEATURES and ds.y.between(20, 79).all()
        notes = " ".join(ds.provenance.notes)
        assert "unweighted" in notes and "top-coded" in notes and "not restricted to fasting" in notes
        assert ds.extras["attrition"]["2017-2018"]["with_all_nine_biomarkers"] == ds.n_samples
        assert not ds.X.isna().any().any()
        assert "different instrument at a different laboratory" in notes and nhanes.LAB_CHANGE_URL in notes
        assert "single cycle" in notes and "BioAge-X applies no adjustment" in notes

    def test_pooling_two_cycles_keeps_participants_distinct(self):
        write_nhanes_cycle(paths.raw_dir(), label="2015-2016", suffix="I", seed=1)
        write_nhanes_cycle(paths.raw_dir(), label="2017-2018", suffix="J", seed=2)
        ds = nhanes.build_dataset(["2015-2016", "2017-2018"], paths.raw_dir())
        assert ds.id == "nhanes_2015_2018"
        assert ds.X.index.is_unique and set(ds.meta["cycle"]) == {"2015-2016", "2017-2018"}  # SEQN repeats across fixtures
        notes = " ".join(ds.provenance.notes)
        assert "pools both cycles" in notes and "batch effect" in notes and "cycle" in ds.meta.columns

    def test_the_documented_lab_change_is_stated_and_never_adjusted_for(self):
        assert nhanes.lab_setups(["2015-2016"]) != nhanes.lab_setups(["2017-2018"])
        assert len(nhanes.lab_setups(["2015-2016", "2017-2018"])) == 2 and nhanes.lab_setups(["no such cycle"]) == frozenset()
        assert nhanes.lab_change_note(["no such cycle"]) is None
        # a warning exists only where the two cohorts sit on different sides of the change
        assert nhanes.lab_change_warning(["2017-2018"], ["2015-2016"]) and nhanes.lab_change_warning(["2015-2016"], ["2017-2018"])
        assert nhanes.lab_change_warning(["2015-2016", "2017-2018"], ["2017-2018"])      # a pooled table contains both set-ups
        assert nhanes.lab_change_warning(["2017-2018"], ["2017-2018"]) is None
        assert nhanes.lab_change_warning(["2015-2016", "2017-2018"], ["2015-2016", "2017-2018"]) is None
        assert nhanes.lab_change_warning([], ["2017-2018"]) is None
        w = nhanes.lab_change_warning(["2017-2018"], ["2015-2016"])
        assert nhanes.LAB_CHANGE_URL in w and "applies no adjustment" in w and "albumin" in w
        # nothing in the loader rescales an analyte by cycle: the harmonised values are the same function of the raw values in both cycles
        a, _ = nhanes.harmonise_cycle(nhanes_frames(), nhanes.CYCLES["2015-2016"])
        b, _ = nhanes.harmonise_cycle(nhanes_frames(), nhanes.CYCLES["2017-2018"])
        pd.testing.assert_frame_equal(a[nhanes.FEATURES].reset_index(drop=True), b[nhanes.FEATURES].reset_index(drop=True))

    def test_external_validation_across_the_lab_change_says_so(self):
        from bioage.evaluation.external import external_validation
        write_nhanes_cycle(paths.raw_dir(), label="2015-2016", suffix="I", seed=1)
        write_nhanes_cycle(paths.raw_dir(), label="2017-2018", suffix="J", seed=2)
        old = nhanes.build_dataset(["2015-2016"], paths.raw_dir())
        new = nhanes.build_dataset(["2017-2018"], paths.raw_dir())
        across = external_validation(new, old, "ridge", n_bootstrap=0)
        assert any("changed the instrument and laboratory" in w and nhanes.LAB_CHANGE_URL in w for w in across["warnings"])
        within = external_validation(new, new, "ridge", n_bootstrap=0)
        assert not any("changed the instrument" in w for w in within["warnings"])
        # a data set that merely claims another source is never treated as NHANES
        other = Dataset(id="x", name="x", X=old.X, y=old.y, meta=old.meta, modality="clinical",
                        provenance=Provenance(kind=KIND_REAL, source="Somewhere else"), extras=old.extras)
        assert not any("changed the instrument" in w for w in external_validation(new, other, "ridge", n_bootstrap=0)["warnings"])
        # a 2.0 data set (no lab note, only the attrition table) still gets the warning
        legacy = Dataset(id=new.id, name=new.name, X=new.X, y=new.y, meta=new.meta, modality="clinical",
                         provenance=Provenance.from_dict({**new.provenance.to_dict(), "notes": ["unweighted"]}), extras=new.extras)
        assert any("changed the instrument" in w for w in external_validation(legacy, old, "ridge", n_bootstrap=0)["warnings"])

    def test_unknown_cycle_and_missing_files(self):
        with pytest.raises(ValueError, match="Unsupported"):
            nhanes.build_dataset(["1999-2000"], paths.raw_dir())
        with pytest.raises(FileNotFoundError, match="download"):
            nhanes.build_dataset(["2017-2018"], paths.raw_dir())
        with pytest.raises(ValueError):
            nhanes.build_dataset([], paths.raw_dir())


class TestNhanesDownload:
    def test_end_to_end_with_manifest_and_offline_cache(self, local_http_server, monkeypatch):
        www, url = local_http_server
        write_nhanes_cycle(www, layout="www")
        monkeypatch.setenv("BIOAGE_NHANES_BASE_URL", url)

        ds = catalog.build_source("nhanes_2017_2018")
        assert ds.id == "nhanes_2017_2018" and ds.provenance.kind == KIND_REAL
        files = ds.provenance.files
        assert sorted(f["name"] for f in files) == ["BIOPRO_J.xpt", "CBC_J.xpt", "DEMO_J.xpt", "HSCRP_J.xpt"]
        assert all(len(f["sha256"]) == 64 and f["bytes"] > 0 and not f["cached"] for f in files)

        manifest = json.loads((paths.raw_dir() / "manifest.json").read_text())["files"]
        assert set(manifest) == {f"nhanes/2017-2018/{n}" for n in ("DEMO_J.xpt", "BIOPRO_J.xpt", "CBC_J.xpt", "HSCRP_J.xpt")}
        for rel, entry in manifest.items():
            assert entry["sha256"] == sha256_file(paths.raw_dir() / rel)

        assert catalog.load_dataset("nhanes_2017_2018").fingerprint() == ds.fingerprint()

        # the server goes away: a verified local copy is reused and the dataset is rebuilt identically
        import shutil
        shutil.rmtree(www / "Nchs")
        again = catalog.build_source("nhanes_2017_2018")
        assert all(f["cached"] for f in again.provenance.files)
        assert again.fingerprint() == ds.fingerprint()

    def test_html_error_page_is_rejected_and_not_kept(self, local_http_server, monkeypatch):
        www, url = local_http_server
        write_nhanes_cycle(www, layout="www")
        (www / "Nchs/Data/Nhanes/Public/2017/DataFiles/HSCRP_J.xpt").write_text("<html>Access denied</html>")
        monkeypatch.setenv("BIOAGE_NHANES_BASE_URL", url)
        with pytest.raises(FetchError, match="not a SAS transport"):
            catalog.build_source("nhanes_2017_2018")
        raw = paths.raw_dir() / "nhanes/2017-2018"
        assert not (raw / "HSCRP_J.xpt").exists() and not list(raw.glob("*.part"))

    def test_missing_remote_file_is_a_clear_error(self, local_http_server, monkeypatch):
        _, url = local_http_server
        monkeypatch.setenv("BIOAGE_NHANES_BASE_URL", url)
        with pytest.raises(FetchError, match="HTTP 404"):
            catalog.build_source("nhanes_2017_2018")


# ===================================================================================== GEO
def _methylation_fixture(n=30, seed=0):
    rng = np.random.default_rng(seed)

    def f(a):
        return [f"{v:.5f}" for v in a]

    probes = {
        "cgLOW": f(rng.normal(0.5, 0.001, n)),
        "cgHIGH1": f(rng.normal(0.5, 0.20, n)),
        "cgMID": f(rng.normal(0.5, 0.05, n)),
        "cgHIGH2": f(rng.normal(0.5, 0.25, n)),
        "cgMISSING": ["null" if i % 2 == 0 else "0.5" for i in range(n)],  # 50% missing
        "cgOTHER": f(rng.normal(0.5, 0.02, n)),
    }
    ages = list(np.round(rng.uniform(19, 101, n)).astype(int))
    return ages, probes


class TestGeoParser:
    def test_full_parse_reads_header_samples_and_values(self, tmp_path):
        ages, probes = _methylation_fixture()
        p = write_series_matrix(tmp_path / "m.txt.gz", ages, probes, sexes=["female", "male"] * 15)
        sm = geo.parse_series_matrix(p)
        assert sm.matrix.shape == (30, 6) and list(sm.matrix.index[:2]) == ["GSM1000", "GSM1001"]
        assert sm.info["series_accession"] == "GSE40279" and sm.info["platform_ids"] == ["GPL13534"]
        assert sm.info["n_probes_in_file"] == 6 and sm.info["prefilter"] == "none"
        np.testing.assert_allclose(sm.matrix["cgHIGH1"].to_numpy(), np.array(probes["cgHIGH1"], dtype=float), atol=1e-5)
        assert sm.matrix["cgMISSING"].isna().sum() == 15  # 'null' tokens become NaN
        assert "age (y)" in sm.samples.columns and "gender" in sm.samples.columns

    def test_gzip_and_plain_text_give_the_same_result(self, tmp_path):
        ages, probes = _methylation_fixture()
        gz = geo.parse_series_matrix(write_series_matrix(tmp_path / "a.txt.gz", ages, probes))
        plain = geo.parse_series_matrix(write_series_matrix(tmp_path / "a.txt", ages, probes, gz=False))
        pd.testing.assert_frame_equal(gz.matrix, plain.matrix)
        pd.testing.assert_frame_equal(gz.samples, plain.samples)

    @pytest.mark.parametrize("ending", [b"\n", b"\r\n", b"\r", b"\r\r\n"], ids=["lf", "crlf", "cr", "double-cr"])
    def test_any_line_ending_gives_the_same_result(self, tmp_path, ending):
        """Files saved or converted on Windows can end lines with CRLF, or with CR CR LF when a CRLF file is written in text
        mode again. The result must not depend on the platform that wrote the file."""
        ages, probes = _methylation_fixture()
        reference = geo.parse_series_matrix(write_series_matrix(tmp_path / "ref.txt", ages, probes, gz=False))
        raw = (tmp_path / "ref.txt").read_bytes()
        assert b"\r" not in raw  # the fixture itself is platform independent
        converted = tmp_path / "converted.txt"
        converted.write_bytes(raw.replace(b"\n", ending))
        got = geo.parse_series_matrix(converted)
        pd.testing.assert_frame_equal(reference.matrix, got.matrix)
        pd.testing.assert_frame_equal(reference.samples, got.samples)
        assert got.info["n_probes_in_file"] == reference.info["n_probes_in_file"]

    def test_blank_lines_in_the_header_and_the_table_are_ignored(self, tmp_path):
        ages, probes = _methylation_fixture()
        reference = geo.parse_series_matrix(write_series_matrix(tmp_path / "ref.txt", ages, probes, gz=False))
        lines = (tmp_path / "ref.txt").read_bytes().split(b"\n")
        spaced = tmp_path / "spaced.txt"
        spaced.write_bytes(b"\n\n".join(lines))                    # a blank line after every line, including inside the table
        got = geo.parse_series_matrix(spaced)
        pd.testing.assert_frame_equal(reference.matrix, got.matrix)
        assert got.info["n_probes_in_file"] == reference.info["n_probes_in_file"]

    def test_probe_whitelist(self, tmp_path):
        ages, probes = _methylation_fixture()
        p = write_series_matrix(tmp_path / "m.txt.gz", ages, probes)
        sm = geo.parse_series_matrix(p, probes=["cgMID", "cgOTHER", "cgNOT_IN_FILE"])
        assert list(sm.matrix.columns) == ["cgMID", "cgOTHER"] and sm.info["prefilter"] == "probe whitelist"

    def test_top_variance_is_label_free_and_skips_probes_that_are_mostly_missing(self, tmp_path):
        ages, probes = _methylation_fixture()
        a = geo.parse_series_matrix(write_series_matrix(tmp_path / "a.txt.gz", ages, probes), top_variance=2)
        assert list(a.matrix.columns) == ["cgHIGH1", "cgHIGH2"]  # file order preserved
        assert a.info["n_probes_in_file"] == 6 and a.info["n_probes_kept"] == 2
        assert "labels not used" in a.info["prefilter"]
        # shuffling or changing the ages cannot change which probes are kept
        shuffled = list(np.random.default_rng(1).permutation(ages))
        b = geo.parse_series_matrix(write_series_matrix(tmp_path / "b.txt.gz", shuffled, probes), top_variance=2)
        assert list(b.matrix.columns) == list(a.matrix.columns)
        # cgMISSING has 50 % NaN: excluded by the 10 % rule even if it were the most variable
        big = geo.parse_series_matrix(write_series_matrix(tmp_path / "c.txt.gz", ages, probes), top_variance=10)
        assert "cgMISSING" not in big.matrix.columns and big.matrix.shape[1] == 5

    def test_reference_probes_come_back_apart_and_leave_the_model_matrix_untouched(self, tmp_path):
        ages, probes = _methylation_fixture()
        path = write_series_matrix(tmp_path / "a.txt.gz", ages, probes)
        plain = geo.parse_series_matrix(path, top_variance=2)
        assert plain.reference is None
        assert "cgOTHER" not in plain.matrix.columns and "cgMISSING" not in plain.matrix.columns   # low variance / half missing
        got = geo.parse_series_matrix(path, top_variance=2, reference_probes=["cgOTHER", "cgMISSING", "cgNOT_IN_FILE"])
        pd.testing.assert_frame_equal(plain.matrix, got.matrix)                                # identical with or without the list
        assert list(got.reference.columns) == ["cgMISSING", "cgOTHER"]                         # file order; the 50%-missing probe too
        assert got.reference.index.equals(got.matrix.index) and got.reference["cgMISSING"].isna().sum() == 15
        assert not {"cgOTHER", "cgMISSING"} & set(got.matrix.columns)
        info = got.info
        assert (info["n_reference_probes_requested"], info["n_reference_probes_found"], info["n_reference_probes_apart"]) == (3, 2, 2)
        assert "labels not used" in info["prefilter"] and "2 further reference probes" in info["prefilter"]

    def test_a_reference_probe_that_the_variance_filter_keeps_anyway_stays_in_the_matrix_only(self, tmp_path):
        ages, probes = _methylation_fixture()
        path = write_series_matrix(tmp_path / "a.txt.gz", ages, probes)
        plain = geo.parse_series_matrix(path, top_variance=2)
        got = geo.parse_series_matrix(path, top_variance=2, reference_probes=["cgHIGH1", "cgOTHER"])
        pd.testing.assert_frame_equal(plain.matrix, got.matrix)
        assert list(got.reference.columns) == ["cgOTHER"]
        assert got.info["n_reference_probes_found"] == 2 and got.info["n_reference_probes_apart"] == 1

    def test_reference_probes_do_not_depend_on_the_ages(self, tmp_path):
        ages, probes = _methylation_fixture()
        rng = np.random.default_rng(3)
        shuffled = list(rng.permutation(ages))
        a = geo.parse_series_matrix(write_series_matrix(tmp_path / "a.txt.gz", ages, probes), top_variance=2, reference_probes=["cgOTHER"])
        b = geo.parse_series_matrix(write_series_matrix(tmp_path / "b.txt.gz", shuffled, probes), top_variance=2, reference_probes=["cgOTHER"])
        assert list(a.matrix.columns) == list(b.matrix.columns) and list(a.reference.columns) == list(b.reference.columns)

    def test_reference_probes_need_top_variance_and_skip_probes_with_no_values(self, tmp_path):
        ages, probes = _methylation_fixture()
        probes = {**probes, "cgEMPTY": ["null"] * len(ages)}
        path = write_series_matrix(tmp_path / "a.txt.gz", ages, probes)
        with pytest.raises(ValueError, match="top_variance"):
            geo.parse_series_matrix(path, reference_probes=["cgOTHER"])
        sm = geo.parse_series_matrix(path, top_variance=2, reference_probes=["cgEMPTY", "cgOTHER"])
        assert list(sm.reference.columns) == ["cgOTHER"] and sm.info["n_reference_probes_found"] == 1
        assert "cgEMPTY" not in sm.matrix.columns
        none = geo.parse_series_matrix(path, top_variance=2, reference_probes=["cgNOT_IN_FILE"])
        assert none.reference.shape == (len(ages), 0)

    @pytest.mark.parametrize("gz", [True, False], ids=["gzip", "plain"])
    def test_progress_is_reported_while_parsing_and_never_exceeds_one(self, tmp_path, gz):
        rng = np.random.default_rng(1)
        n = 8
        probes = {f"cg{i:07d}": list(np.round(rng.uniform(0, 1, n), 4)) for i in range(4500)}
        ages = list(range(30, 30 + n))
        path = write_series_matrix(tmp_path / ("p.txt.gz" if gz else "p.txt"), ages, probes, gz=gz)
        seen = []
        sm = geo.parse_series_matrix(path, top_variance=100, progress=seen.append)
        assert sm.matrix.shape == (n, 100)
        assert len(seen) == 2 and all(0.0 <= f < 1.0 for f in seen)       # 4500 probes -> reports after 2000 and 4000
        assert seen == sorted(seen) and seen[0] > 0.0

    def test_top_variance_and_whitelist_are_mutually_exclusive(self, tmp_path):
        ages, probes = _methylation_fixture()
        p = write_series_matrix(tmp_path / "m.txt.gz", ages, probes)
        with pytest.raises(ValueError, match="either"):
            geo.parse_series_matrix(p, probes=["cgMID"], top_variance=3)

    def test_malformed_files_raise_clear_errors(self, tmp_path):
        ages, probes = _methylation_fixture()
        trunc = write_series_matrix(tmp_path / "t.txt.gz", ages, probes, truncate=True)
        with pytest.raises(geo.GeoParseError, match="truncated"):
            geo.parse_series_matrix(trunc)
        (tmp_path / "none.txt").write_text('!Series_title\t"x"\n')
        with pytest.raises(geo.GeoParseError, match="No data table"):
            geo.parse_series_matrix(tmp_path / "none.txt")
        short = dict(probes, cgMID=probes["cgMID"][:-3])
        with pytest.raises(geo.GeoParseError, match="declares 30 samples"):
            geo.parse_series_matrix(write_series_matrix(tmp_path / "s.txt.gz", ages, short))

    def test_tolerates_unparseable_tokens(self, tmp_path):
        ages, probes = _methylation_fixture()
        probes["cgMID"][4] = "NA"
        probes["cgMID"][5] = "n/a"
        probes["cgMID"][6] = "abc"
        sm = geo.parse_series_matrix(write_series_matrix(tmp_path / "m.txt.gz", ages, probes))
        assert sm.matrix["cgMID"].isna().sum() == 3


class TestGeoMetadata:
    def _samples(self, key, values):
        return pd.DataFrame({key: values}, index=[f"GSM{i}" for i in range(len(values))])

    def test_age_in_years_and_other_units(self):
        age, key = geo.extract_age(self._samples("age (y)", ["67", "24", "31.5"]))
        assert key == "age (y)" and age.tolist() == [67.0, 24.0, 31.5]
        months, _ = geo.extract_age(self._samples("age (months)", ["18", "36", "60"]))
        np.testing.assert_allclose(months.to_numpy(), [1.5, 3.0, 5.0])
        weeks, _ = geo.extract_age(self._samples("age (weeks)", ["26", "52.18", "39"]))
        assert weeks.iloc[1] == pytest.approx(1.0, abs=1e-6)

    def test_gestational_age_is_never_mistaken_for_donor_age(self):
        with pytest.raises(geo.GeoParseError, match="No usable age"):
            geo.extract_age(self._samples("gestational age (weeks)", ["26", "30", "39"]))

    def test_prefers_plain_age_over_other_age_like_fields(self):
        s = pd.DataFrame({"age at diagnosis": ["50", "60", "70"], "age": ["30", "40", "50"]},
                         index=["a", "b", "c"])
        age, key = geo.extract_age(s)
        assert key == "age" and age.tolist() == [30.0, 40.0, 50.0]

    def test_unusable_age_raises_with_available_characteristics(self):
        with pytest.raises(geo.GeoParseError, match="tissue"):
            geo.extract_age(pd.DataFrame({"tissue": ["blood"] * 4}))
        with pytest.raises(geo.GeoParseError):  # fewer than half parse
            geo.extract_age(self._samples("age", ["n/a", "unknown", "NA", "40"]))

    def test_sex_mapping(self):
        s = pd.DataFrame({"Sex": ["Female", "male", "F", "M", "unknown"]})
        assert geo.extract_sex(s).tolist()[:4] == ["F", "M", "F", "M"] and np.isnan(geo.extract_sex(s).iloc[4])
        assert geo.extract_sex(pd.DataFrame({"x": [1]})) is None

    def test_to_dataset_frames_drops_samples_without_age(self, tmp_path):
        ages, probes = _methylation_fixture()
        ages = list(ages)
        ages[0], ages[7] = "n/a", "unknown"
        sm = geo.parse_series_matrix(write_series_matrix(tmp_path / "m.txt.gz", ages, probes, sexes=["female", "male"] * 15))
        X, y, meta, key = geo.to_dataset_frames(sm)
        assert X.shape[0] == 28 and "GSM1000" not in X.index and key == "age (y)"
        assert y.index.equals(X.index) and "age (y)" not in meta.columns and set(meta["sex"]) == {"F", "M"}


class TestGeoDownload:
    def _serve(self, www, ages, probes, **kw):
        d = www / "geo/series/GSE40nnn/GSE40279/matrix"
        d.mkdir(parents=True)
        return write_series_matrix(d / "GSE40279_series_matrix.txt.gz", ages, probes, **kw)

    def test_end_to_end(self, local_http_server, monkeypatch):
        www, url = local_http_server
        ages, probes = _methylation_fixture()
        self._serve(www, ages, probes, sexes=["female", "male"] * 15)
        monkeypatch.setenv("BIOAGE_GEO_BASE_URL", url)
        ds = catalog.build_source("geo_gse40279")
        assert ds.id == "geo_gse40279" and ds.modality == "methylation" and ds.provenance.kind == KIND_REAL
        assert ds.n_samples == 30 and ds.n_features == 5  # cgMISSING excluded by the missingness rule
        assert ds.y.tolist() == [float(a) for a in ages]
        assert ds.provenance.files[0]["sha256"] == sha256_file(paths.raw_dir() / "geo/GSE40279/GSE40279_series_matrix.txt.gz")
        assert any("in-sample" in n for n in ds.provenance.notes)  # Hannum trained on this series
        assert any("label-free" in n for n in ds.provenance.notes)
        assert any("No official clock coefficient table" in n for n in ds.provenance.notes)   # nothing in data/reference/
        assert catalog.load_dataset("geo_gse40279").fingerprint() == ds.fingerprint()

    def test_official_clock_probes_are_read_into_a_block_the_models_never_see(self, local_http_server, monkeypatch, tmp_path):
        """Audit finding: the variance filter kept 7 of Horvath's 353 CpGs and 4 of Hannum's 71, so neither clock could run.
        Version 2.1.0 answered by adding those CpGs to the model matrix. That let information about age into the models'
        candidate features, because the clocks chose their CpGs with age labels (Hannum's from this very series). Since 2.1.1
        they are stored in a separate block that only the clocks read, and the model matrix does not depend on them."""
        from bioage.benchmarks.clocks import CLOCKS, clock_status
        www, url = local_http_server
        rng = np.random.default_rng(5)
        n = 30
        ages = [int(a) for a in rng.integers(19, 90, n)]
        clock_ids = [f"cg{100000 + i:08d}" for i in range(71)]
        probes = {cid: list(np.round(rng.normal(0.5, 0.001, n), 5)) for cid in clock_ids}          # almost no variance
        probes.update({f"cg{900000 + i:08d}": list(np.round(rng.normal(0.5, 0.2, n), 5)) for i in range(60)})
        self._serve(www, ages, probes)
        monkeypatch.setenv("BIOAGE_GEO_BASE_URL", url)
        raw_root = paths.raw_dir()

        thinned = catalog.build_geo_dataset("GSE40279", raw_root, top_variance=20)
        assert thinned.n_features == 20 and not set(clock_ids) & set(thinned.X.columns)
        assert thinned.reference_X is None and thinned.n_reference_features == 0
        assert any("No official clock coefficient table" in n for n in thinned.provenance.notes)

        # A table whose probes are the ones above (test weights: random numbers, never shipped as data).
        paths.reference_dir().mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"CpGmarker": ["(Intercept)", *clock_ids], "CoefficientTraining": [30.0, *rng.normal(0, 1, 71)]}).to_csv(
            paths.reference_dir() / CLOCKS["hannum2013"].coefficient_file, index=False)
        seen = []
        kept = catalog.build_geo_dataset("GSE40279", raw_root, top_variance=20, progress=lambda m, f: seen.append((m, f)))
        pd.testing.assert_frame_equal(kept.X, thinned.X)                                          # the model matrix ignores the tables
        assert kept.fingerprint() == thinned.fingerprint() and kept.n_features == 20
        assert not set(clock_ids) & set(kept.X.columns)                                           # no model can see a clock CpG
        assert set(kept.reference_X.columns) == set(clock_ids) and kept.n_reference_features == 71
        assert kept.reference_X.index.equals(kept.X.index)
        assert any("separate block" in n and "No model ever sees them" in n for n in kept.provenance.notes)
        ref = kept.extras["reference_probes"]
        assert ref["n_found"] == 71 and ref["n_reference_only"] == 71
        assert [t["clock"] for t in ref["tables"]] == ["hannum2013"] and len(ref["tables"][0]["sha256"]) == 64
        assert thinned.extras["reference_probes"] == {"tables": [], "n_found": 0, "n_reference_only": 0}
        import json
        assert json.loads(json.dumps(kept.extras))["reference_probes"]["n_found"] == 71               # what dataset.json will store
        assert {r["id"]: r["state"] for r in clock_status(thinned)}["hannum2013"] == "no_overlap"
        state = {r["id"]: r for r in clock_status(kept)}["hannum2013"]
        assert state["state"] == "ready", state                                                  # all 71 probes are present
        back = Dataset.load(kept.save(tmp_path / "store"))                                        # and they survive the dataset store
        assert back.n_reference_features == 71 and back.fingerprint() == kept.fingerprint()
        assert {r["id"]: r["state"] for r in clock_status(back)}["hannum2013"] == "ready"
        assert [m for m, _ in seen if m.startswith("Parsing")]                                    # the parse reports that it is running
        assert all(0.0 <= f <= 1.0 for _, f in seen)

    def test_non_gzip_response_is_rejected(self, local_http_server, monkeypatch):
        www, url = local_http_server
        d = www / "geo/series/GSE40nnn/GSE40279/matrix"
        d.mkdir(parents=True)
        (d / "GSE40279_series_matrix.txt.gz").write_text("<html>maintenance</html>")
        monkeypatch.setenv("BIOAGE_GEO_BASE_URL", url)
        with pytest.raises(FetchError, match="not a gzip"):
            catalog.build_source("geo_gse40279")

    def test_ftp_style_url_layout(self):
        assert catalog.geo_stub("GSE40279") == "GSE40nnn"
        assert catalog.geo_stub("gse1234") == "GSE1nnn"
        assert catalog.geo_stub("GSE123") == "GSEnnn"
        assert catalog.geo_matrix_url("GSE40279").endswith("/geo/series/GSE40nnn/GSE40279/matrix/GSE40279_series_matrix.txt.gz")
        with pytest.raises(ValueError):
            catalog.geo_stub("GPL13534")


# ================================================================================== fetch
class TestFetch:
    def test_url_policy(self):
        assert url_allowed("https://wwwn.cdc.gov/x.xpt")
        assert url_allowed("http://127.0.0.1:8000/x") and url_allowed("http://localhost/x")
        assert not url_allowed("http://example.com/x")
        assert not url_allowed("ftp://ftp.ncbi.nlm.nih.gov/x") and not url_allowed("file:///etc/passwd")
        assert not url_allowed("https://")

    def test_refuses_plain_http_to_remote_hosts(self, tmp_path):
        with pytest.raises(FetchError, match="HTTPS"):
            download_file("http://example.com/data.xpt", tmp_path / "x")
        assert not (tmp_path / "x").exists()

    def test_size_limit_empty_file_and_cleanup(self, local_http_server, tmp_path):
        www, url = local_http_server
        (www / "big.bin").write_bytes(b"x" * 2048)
        (www / "empty.bin").write_bytes(b"")
        with pytest.raises(FetchError, match="limit"):
            download_file(f"{url}/big.bin", tmp_path / "out" / "big.bin", max_bytes=100)
        with pytest.raises(FetchError, match="empty"):
            download_file(f"{url}/empty.bin", tmp_path / "out" / "empty.bin")
        assert list((tmp_path / "out").iterdir()) == []  # no .part leftovers

    def test_unreachable_server_is_reported_after_retries(self, tmp_path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with pytest.raises(FetchError, match="after 1 attempts"):
            download_file(f"http://127.0.0.1:{port}/x", tmp_path / "x", retries=1, timeout=2)

    def test_checksum_is_recorded_and_matches_file_contents(self, local_http_server, tmp_path):
        www, url = local_http_server
        payload = bytes(range(256)) * 40
        (www / "a.bin").write_bytes(payload)
        rec = download_file(f"{url}/a.bin", tmp_path / "a.bin")
        assert rec.sha256 == hashlib.sha256(payload).hexdigest() and rec.bytes == len(payload) and not rec.cached

    def test_cache_reuse_tamper_detection_and_upstream_change(self, local_http_server, tmp_path):
        www, url = local_http_server
        (www / "f.gz").write_bytes(gzip.compress(b"version one"))
        root = tmp_path / "raw"
        r1 = fetch_to_raw(f"{url}/f.gz", "d/f.gz", root, validator=validate_gzip)
        assert not r1.cached
        r2 = fetch_to_raw(f"{url}/f.gz", "d/f.gz", root, validator=validate_gzip)
        assert r2.cached and r2.sha256 == r1.sha256 and r2.retrieved_at == r1.retrieved_at

        (root / "d" / "f.gz").write_bytes(gzip.compress(b"tampered locally"))      # local corruption: detected, repaired
        r3 = fetch_to_raw(f"{url}/f.gz", "d/f.gz", root, validator=validate_gzip)
        assert not r3.cached and r3.sha256 == r1.sha256
        assert gzip.decompress((root / "d" / "f.gz").read_bytes()) == b"version one"

        (www / "f.gz").write_bytes(gzip.compress(b"version two"))                  # upstream changed: reported, not silent
        r4 = fetch_to_raw(f"{url}/f.gz", "d/f.gz", root, validator=validate_gzip, refresh=True)
        assert r4.sha256 != r1.sha256
        assert Manifest(root).files["d/f.gz"]["previous_sha256"] == r1.sha256

    def test_cached_file_that_fails_validation_is_not_trusted(self, local_http_server, tmp_path):
        www, url = local_http_server
        root = tmp_path / "raw"
        (root / "d").mkdir(parents=True)
        (root / "d" / "f.gz").write_text("not gzip")
        with pytest.raises(FetchError, match="not a gzip"):
            fetch_to_raw(f"{url}/f.gz", "d/f.gz", root, validator=validate_gzip)

    def test_unreadable_manifest_does_not_crash(self, tmp_path):
        (tmp_path / "manifest.json").write_text("{not json")
        assert Manifest(tmp_path).files == {}


# ================================================================================ catalogue
class TestCatalog:
    def test_source_status_follows_the_local_store(self):
        before = {r["id"]: r["status"] for r in catalog.list_sources()}
        assert before["nhanes_2017_2018"] == "not_downloaded" and before["synthetic_clinical"] == "not_generated"
        catalog.build_source("synthetic_clinical")
        after = {r["id"]: r["status"] for r in catalog.list_sources()}
        assert after["synthetic_clinical"] == "ready" and after["nhanes_2017_2018"] == "not_downloaded"
        kinds = {r["id"]: r["kind"] for r in catalog.list_sources()}
        assert kinds["synthetic_clinical"] == "synthetic" and kinds["geo_gse40279"] == "real"

    def test_save_load_list_delete(self):
        ds = simulate_clinical(n=50)
        catalog.save_dataset(ds)
        rows = catalog.list_datasets()
        assert [r["id"] for r in rows] == ["synthetic_clinical"] and rows[0]["kind"] == "synthetic"
        assert rows[0]["n_samples"] == 50 and rows[0]["age"]["min"] >= 20
        assert catalog.load_dataset("synthetic_clinical").fingerprint() == ds.fingerprint()
        assert catalog.delete_dataset("synthetic_clinical") is True and catalog.delete_dataset("synthetic_clinical") is False
        assert catalog.list_datasets() == []
        with pytest.raises(FileNotFoundError):
            catalog.load_dataset("synthetic_clinical")

    @pytest.mark.parametrize("bad", ["../evil", "a/b", "A B", "", "x" * 80, "-lead", "UPPER"])
    def test_dataset_ids_cannot_escape_the_store(self, bad):
        assert not catalog.valid_dataset_id(bad)
        with pytest.raises(ValueError, match="Invalid dataset id"):
            catalog.load_dataset(bad)
        with pytest.raises(ValueError):
            catalog.delete_dataset(bad)

    def test_listing_skips_temporary_and_corrupt_directories(self):
        catalog.save_dataset(simulate_clinical(n=30))
        root = paths.datasets_dir()
        (root / ".tmp-partial").mkdir()
        (root / "broken").mkdir()
        (root / "broken" / "dataset.json").write_text("{oops")
        assert [r["id"] for r in catalog.list_datasets()] == ["synthetic_clinical"]

    def test_unknown_source(self):
        with pytest.raises(KeyError, match="Unknown source"):
            catalog.build_source("nope")


# =============================================================================== simulators
class TestSimulators:
    def test_deterministic_and_seed_sensitive(self):
        assert simulate_clinical(n=100, seed=1).fingerprint() == simulate_clinical(n=100, seed=1).fingerprint()
        assert simulate_clinical(n=100, seed=1).fingerprint() != simulate_clinical(n=100, seed=2).fingerprint()
        a, b = simulate_methylation(n=60, p=200, n_informative=10, seed=3), simulate_methylation(n=60, p=200, n_informative=10, seed=3)
        assert a.fingerprint() == b.fingerprint()

    def test_simulated_data_can_never_be_mistaken_for_real(self):
        for ds in (simulate_clinical(n=60), simulate_methylation(n=60, p=200, n_informative=10)):
            assert ds.provenance.kind == KIND_SYNTHETIC
            assert any("SIMULATED DATA" in n for n in ds.provenance.notes)
            assert ds.id.startswith("synthetic_") and ds.extras["truth"]
        m = simulate_methylation(n=60, p=200, n_informative=10)
        assert all(c.startswith("cgSIM") for c in m.X.columns)

    def test_methylation_plant_is_real_and_not_positional(self):
        m = simulate_methylation(n=400, p=600, n_informative=40, seed=4)
        inf = m.extras["truth"]["informative_features"]
        assert len(inf) == 40 and inf != list(m.X.columns[:40])
        corr = m.X.apply(lambda col: abs(col.corr(m.y)))
        assert corr[inf].mean() > 3 * corr.drop(inf).mean()
        assert m.X.isna().to_numpy().mean() == pytest.approx(0.005, abs=0.002)
        observed = m.X.to_numpy()
        observed = observed[~np.isnan(observed)]
        assert observed.min() >= 0.0 and observed.max() <= 1.0  # beta values live in [0, 1]
        with pytest.raises(ValueError):
            simulate_methylation(n=10, p=5, n_informative=6)

    def test_clinical_plant_is_consistent_with_phenoage(self):
        from bioage.benchmarks import phenoage
        ds = simulate_clinical(n=800)
        res = phenoage(ds.X.assign(chronological_age=ds.y))
        assert res["phenoage_acceleration"].corr(ds.meta["true_age_acceleration"]) > 0.3
        assert ds.X.notna().all().all() and ds.y.between(20, 79).all()
        assert list(ds.X.columns) == nhanes.FEATURES
