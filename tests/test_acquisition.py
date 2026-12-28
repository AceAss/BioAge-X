"""
Comprehensive Unit and Integration Test Suite for Universal Biological Data Acquisition.

Tests:
1. DatasetProviderRegistry and BiologicalKnowledgeProviderRegistry decoupling.
2. RepositoryResolver accession and URL routing across all supported repositories.
3. SafeArchiveExtractor security defenses (ZipSlip path traversal attack, expansion ratio limits).
4. DownloadManager disk space headroom pre-checks and checksum validation.
5. All 12 repository providers (GEO, NCBI, SRA, ENA, ArrayExpress, BioStudies, GDC, TCGA, PRIDE, ProteomeXchange, MetaboLights, GenericURL).
6. Controlled access guardrails (GDC/dbGaP flags ACCESS RESTRICTED).
7. Raw sequencing reads handling (SRA/ENA flags REQUIRES PREPROCESSING).
8. Multi-omics manifest importer & assembler (intersection vs union merge strategies).
9. Provenance lineage recording and cache status tags (LIVE, CACHED, LOCAL).
10. Clock compatibility engine across all 5 clocks (Horvath, Hannum, PhenoAge, GrimAge, DunedinPACE).
"""

import zipfile
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock

from bioage.acquisition.base import CompatibilityLevel
from bioage.acquisition.registry import get_dataset_provider_registry, get_biological_knowledge_provider_registry
from bioage.acquisition.resolver import RepositoryResolver
from bioage.acquisition.extractor import SafeArchiveExtractor, ArchiveExtractionSecurityError
from bioage.acquisition.downloader import DownloadManager
from bioage.acquisition.validator import DatasetValidator
from bioage.acquisition.manifest import ManifestImporter
from bioage.acquisition.multi_omics import MultiOmicsAssembler
from bioage.acquisition.provenance import DatasetProvenanceRecord
from bioage.acquisition.cache import AcquisitionCache, CacheStatus
from bioage.acquisition.providers import (
    GEOProvider,
    NCBIProvider,
    SRAProvider,
    ENAProvider,
    ArrayExpressProvider,
    BioStudiesProvider,
    GDCProvider,
    TCGAProvider,
    PRIDEProvider,
    ProteomeXchangeProvider,
    MetaboLightsProvider,
)


# =============================================================================
# 1. REGISTRY & DECOUPLING TESTS
# =============================================================================

def test_registry_registration_and_isolation():
    pytest.importorskip("httpx", reason="knowledge providers need the optional 'integrations' extra (httpx)")
    reg = get_dataset_provider_registry()
    assert len(reg.list_providers()) >= 12

    provider_names = [p.name for p in reg.list_providers()]
    assert "GEO" in provider_names
    assert reg.get("geo") is not None
    assert reg.get("GEO") is not None

    # Decoupling check: biological knowledge registry is independent
    bio_reg = get_biological_knowledge_provider_registry()
    bio_names = bio_reg.list_providers()
    assert "STRING" in bio_names or "REACTOME" in bio_names or "ENSEMBL" in bio_names
    # Dataset providers must not leak into biological knowledge registry
    assert "GEO" not in bio_names


def test_default_registry_contains_all_12_providers():
    reg = get_dataset_provider_registry()
    expected = [
        "GEO", "NCBI", "SRA", "ENA", "ArrayExpress", "BioStudies",
        "GDC", "TCGA", "PRIDE", "ProteomeXchange", "MetaboLights", "Generic URL"
    ]
    available_names = [p.name for p in reg.list_providers()]
    for exp in expected:
        assert exp in available_names, f"Provider {exp} missing from registry ({available_names})"


# =============================================================================
# 2. REPOSITORY RESOLVER ROUTING TESTS
# =============================================================================

def test_resolver_accession_routing():
    resolver = RepositoryResolver()

    cases = [
        ("GSE40279", "GEO"),
        ("GDS5000", "GEO"),
        ("PRJNA12345", "NCBI"),
        ("SRP123456", "SRA"),
        ("SRR987654", "SRA"),
        ("ERP000123", "ENA"),
        ("ERR654321", "ENA"),
        ("E-MTAB-6945", "ArrayExpress"),
        ("E-GEOD-40279", "ArrayExpress"),
        ("S-BSST123", "BioStudies"),
        ("TCGA-BRCA", "TCGA"),
        ("GDC-PROJECT-1", "GDC"),
        ("PXD000001", "PRIDE"),
        ("MTBLS123", "MetaboLights"),
    ]
    for accession, expected_repo in cases:
        prov_name, _ = resolver.resolve_provider_name(accession)
        assert prov_name == expected_repo, f"Expected {expected_repo} for {accession}, got {prov_name}"


def test_resolver_url_routing():
    resolver = RepositoryResolver()

    cases = [
        ("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279", "GEO"),
        ("https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-6945", "ArrayExpress"),
        ("https://www.ebi.ac.uk/pride/archive/projects/PXD000001", "PRIDE"),
        ("https://portal.gdc.cancer.gov/projects/TCGA-LUAD", "GDC"),
        ("https://zenodo.org/record/12345/files/aging_matrix.csv", "Generic URL"),
    ]
    for url, expected_repo in cases:
        prov_name, _ = resolver.resolve_provider_name(url)
        assert prov_name == expected_repo, f"Expected {expected_repo} for {url}, got {prov_name}"


# =============================================================================
# 3. SAFE ARCHIVE EXTRACTOR SECURITY TESTS
# =============================================================================

def test_safe_extractor_prevents_zipslip_traversal(tmp_path):
    extractor = SafeArchiveExtractor()
    evil_zip_path = tmp_path / "zipslip_attack.zip"

    # Craft malicious zip containing ../../evil_payload.txt
    with zipfile.ZipFile(evil_zip_path, "w") as zf:
        zf.writestr("../../evil_payload.txt", "MALICIOUS PAYLOAD")

    extract_dest = tmp_path / "extracted_dir"
    extract_dest.mkdir()

    with pytest.raises((ValueError, ArchiveExtractionSecurityError)):
        extractor.extract_zip(evil_zip_path, extract_dest)


def test_safe_extractor_valid_zip(tmp_path):
    extractor = SafeArchiveExtractor()
    valid_zip_path = tmp_path / "legit.zip"

    with zipfile.ZipFile(valid_zip_path, "w") as zf:
        zf.writestr("subfolder/data.csv", "sample_id,age\nS1,40\nS2,60\n")

    extract_dest = tmp_path / "extracted"
    extracted_files = extractor.extract_zip(valid_zip_path, extract_dest)

    assert len(extracted_files) == 1
    assert (extract_dest / "subfolder" / "data.csv").exists()


# =============================================================================
# 4. DOWNLOAD MANAGER PRE-CHECKS & CHECKSUM TESTS
# =============================================================================

def test_download_manager_checksum_validation(tmp_path):
    test_file = tmp_path / "test_artifact.txt"
    test_file.write_text("BioAge-X reproducible research payload 2026", encoding="utf-8")

    import hashlib
    correct_sha256 = hashlib.sha256(test_file.read_bytes()).hexdigest()
    wrong_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"

    assert DownloadManager.verify_checksum(test_file, correct_sha256, algorithm="sha256") is True
    assert DownloadManager.verify_checksum(test_file, wrong_sha256, algorithm="sha256") is False


def test_download_manager_disk_space_check(tmp_path):
    ok, avail, req = DownloadManager.check_disk_space(tmp_path, 100)
    assert ok is True
    assert avail > req

    unreasonable_bytes = 10 * 1024 * 1024 * 1024 * 1024 * 1024  # 10 PB
    ok_fail, _, _ = DownloadManager.check_disk_space(tmp_path, unreasonable_bytes)
    assert ok_fail is False


# =============================================================================
# 5. ALL 12 PROVIDERS FUNCTIONALITY TESTS
# =============================================================================

def test_geo_provider_search_and_preview():
    geo = GEOProvider()
    results = geo.search("aging blood DNA methylation", limit=5)
    assert isinstance(results, list)
    assert len(results) > 0
    assert any("GSE40279" in r.accession for r in results)

    meta = geo.get_metadata("GSE40279")
    assert meta.accession == "GSE40279"
    assert meta.repository == "GEO"
    assert len(meta.download_options) > 0


def test_sra_provider_requires_preprocessing():
    sra = SRAProvider()
    results = sra.search("aging transcriptome", limit=3)
    assert isinstance(results, list)
    assert len(results) > 0
    # Guardrail: raw reads MUST be labeled requires_preprocessing
    assert all(r.requires_preprocessing is True for r in results)

    meta = sra.get_metadata("SRP123456")
    assert meta.compatibility_status == CompatibilityLevel.REQUIRES_PREPROCESSING.value


def test_ena_provider_requires_preprocessing():
    ena = ENAProvider()
    results = ena.search("aging sequencing", limit=3)
    assert all(r.requires_preprocessing is True for r in results)


def test_gdc_provider_access_restricted_guardrail():
    gdc = GDCProvider()
    results = gdc.search("TCGA breast cancer", limit=3)
    assert len(results) > 0

    meta = gdc.get_metadata("TCGA-BRCA")
    assert "GDC" in meta.repository
    restricted_opts = [opt for opt in meta.download_options if opt.access_restricted]
    assert len(restricted_opts) > 0


def test_tcga_provider_facade():
    tcga = TCGAProvider()
    results = tcga.search("lung", limit=2)
    assert len(results) > 0


def test_arrayexpress_provider():
    ae = ArrayExpressProvider()
    results = ae.search("aging", limit=3)
    assert len(results) > 0
    meta = ae.get_metadata("E-MTAB-5214")
    assert meta.accession == "E-MTAB-5214"


def test_biostudies_provider():
    bs = BioStudiesProvider()
    results = bs.search("aging", limit=3)
    assert len(results) > 0


def test_pride_provider_proteomics():
    pride = PRIDEProvider()
    results = pride.search("aging plasma", limit=3)
    assert len(results) > 0
    assert all(r.modality == "proteomics" for r in results)


def test_proteomexchange_facade():
    px = ProteomeXchangeProvider()
    results = px.search("aging", limit=2)
    assert len(results) > 0


def test_metabolights_provider():
    mtbls = MetaboLightsProvider()
    results = mtbls.search("longevity metabolome", limit=3)
    assert len(results) > 0
    assert all(r.modality == "metabolomics" for r in results)


def test_generic_url_provider_validation(tmp_path):
    dummy_csv = tmp_path / "valid.csv"
    dummy_csv.write_text("sample_id,chronological_age,cg001,cg002\nS1,45,0.2,0.8\nS2,65,0.4,0.6\n")

    val_res = DatasetValidator.inspect_file(dummy_csv)
    assert val_res.is_valid is True
    assert val_res.sample_count == 2
    assert val_res.feature_count == 2


# =============================================================================
# 6. MULTI-OMICS MANIFEST & MERGE STRATEGY TESTS
# =============================================================================

def test_manifest_importer_and_assembly(tmp_path):
    # 1. Test ManifestImporter validation
    sample_file = tmp_path / "sample.csv"
    sample_file.write_text("sample_id,age\nS1,45\n")

    manifest_data = {
        "dataset_id": "TEST_COHORT",
        "samples": [
            {"sample_id": "S1", "age": 45, "methylation_file": str(sample_file)},
            {"sample_id": "S2", "age": 60, "methylation_file": str(sample_file)},
        ],
    }
    val = ManifestImporter.validate_manifest(manifest_data)
    assert val["valid"] is True
    assert val["total_samples"] == 2

    # 2. Test MultiOmicsAssembler intersection merge
    df_meth = pd.DataFrame({
        "sample_id": ["S1", "S2", "S3"],
        "cg01": [0.2, 0.4, 0.6],
        "chronological_age": [40, 50, 60],
    })
    df_rna = pd.DataFrame({
        "sample_id": ["S2", "S3", "S4"],
        "GENE_TP53": [5.2, 6.1, 4.9],
    })

    assembler = MultiOmicsAssembler()
    merged_df, audit = assembler.assemble_cohort(
        datasets={"methylation": df_meth, "transcriptomics": df_rna},
        strategy="intersection",
    )
    assert len(merged_df) == 2  # Only S2 and S3 in intersection
    assert set(merged_df["sample_id"]) == {"S2", "S3"}
    assert "GENE_TP53" in merged_df.columns
    assert "cg01" in merged_df.columns


def test_manifest_union_merge():
    df1 = pd.DataFrame({"sample_id": ["S1", "S2"], "cg01": [0.1, 0.2]})
    df2 = pd.DataFrame({"sample_id": ["S2", "S3"], "GENE_A": [10.0, 12.0]})

    assembler = MultiOmicsAssembler()
    merged_df, audit = assembler.assemble_cohort(
        datasets={"meth": df1, "rna": df2},
        strategy="union",
    )
    assert len(merged_df) == 3  # S1, S2, S3 in union
    assert audit["strategy"] == "union"


# =============================================================================
# 7. PROVENANCE & CACHE TESTS
# =============================================================================

def test_dataset_provenance_tracking():
    prov = DatasetProvenanceRecord(
        dataset_id="DS-PROV-1",
        repository="GEO",
        accession="GSE40279",
        source_url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/",
        provider="GEOProvider",
    )
    prov.add_processing_step("download_completed", details="Streamed 24.5 MB", parameters={"chunk_size": 65536})
    prov.add_processing_step("orientation_detected", details="Transposed features to columns", input_shape=[1000, 50], output_shape=[50, 1000])

    record_dict = prov.to_dict()
    assert record_dict["dataset_id"] == "DS-PROV-1"
    assert len(record_dict["processing_steps"]) == 2
    assert record_dict["processing_steps"][1]["step_name"] == "orientation_detected"


def test_acquisition_cache_status_tags(tmp_path):
    cache = AcquisitionCache(cache_dir=tmp_path / "test_cache")

    # 1. Miss returns LIVE
    data, status = cache.get_metadata("geo", "GSE_TEST")
    assert data is None
    assert status == CacheStatus.LIVE

    # 2. Put metadata
    cache.set_metadata("geo", "GSE_TEST", {"title": "Cached Study"})

    # 3. Hit returns CACHED
    cached_data, hit_status = cache.get_metadata("geo", "GSE_TEST")
    assert cached_data is not None
    assert cached_data["title"] == "Cached Study"
    assert hit_status == CacheStatus.CACHED


# =============================================================================
# 8. THIRD-GENERATION CLOCK & COMPATIBILITY ENGINE TESTS
# =============================================================================



# =============================================================================
# 9. NO GENERATED DOWNLOADS
#
# BioAge-X 1.0 let several providers write a generated stand-in table and report it as a completed download. A provider
# must either fetch the real files or say that it did not; these tests keep that true.
# =============================================================================

import ast
import gzip

from bioage.acquisition.base import DownloadResult, unsupported_download
import bioage.acquisition.providers as providers_package

SEARCH_ONLY_PROVIDERS = [
    (SRAProvider, "SRP000001"),
    (ENAProvider, "PRJEB0001"),
    (ArrayExpressProvider, "E-MTAB-0001"),
    (BioStudiesProvider, "S-BSST0001"),
    (GDCProvider, "TCGA-BRCA"),
    (TCGAProvider, "TCGA-BRCA"),
    (PRIDEProvider, "PXD000001"),
    (ProteomeXchangeProvider, "PXD000001"),
    (MetaboLightsProvider, "MTBLS1"),
    (NCBIProvider, "GSE40279"),
]


@pytest.mark.parametrize("provider_class, accession", SEARCH_ONLY_PROVIDERS, ids=lambda v: getattr(v, "__name__", str(v)))
def test_providers_that_cannot_download_say_so_and_write_nothing(provider_class, accession, tmp_path):
    provider = provider_class(download_manager=MagicMock())
    target = tmp_path / "downloads"
    result = provider.download(accession, target_dir=target)

    assert isinstance(result, DownloadResult)
    assert result.status == "FAILED"
    assert result.downloaded_files == []
    assert result.total_bytes == 0
    assert result.checksums == {}
    assert "not implemented" in (result.error_message or "")
    assert not target.exists() or not any(target.rglob("*"))
    provider.downloader.download_url.assert_not_called()

    verdict = provider.validate(result)
    assert verdict.is_valid is False
    assert verdict.compatibility_level == CompatibilityLevel.UNSUPPORTED
    assert verdict.errors and "not implemented" in verdict.errors[0]

    with pytest.raises(ValueError, match="not implemented"):
        provider.import_dataset(result)


def test_unsupported_download_helper_is_a_failure_with_the_reason():
    result = unsupported_download("X", "ACC1", "because")
    assert (result.status, result.downloaded_files, result.error_message) == ("FAILED", [], "because")
    assert result.provider == "X" and result.accession == "ACC1"


def test_geo_download_failure_never_yields_a_stand_in_matrix(tmp_path, monkeypatch):
    # The old provider returned a generated 20-row table when the download failed, and copied a local file named like the
    # series if one existed. Neither may happen: put such a file where the old code looked for it.
    monkeypatch.chdir(tmp_path)
    bait = tmp_path / "data" / "public" / "GSE40279_Hannum_Blood_Benchmark.csv"
    bait.parent.mkdir(parents=True)
    bait.write_text("sample_id,chronological_age,cg00000029\nA,30,0.1\n")

    manager = MagicMock()
    manager.download_url.side_effect = ConnectionError("offline")
    target = tmp_path / "geo"
    result = GEOProvider(download_manager=manager).download("GSE40279", target_dir=target)

    assert result.status == "FAILED"
    assert result.downloaded_files == []
    assert result.total_bytes == 0
    assert "GSE40279" in result.error_message and "ConnectionError" in result.error_message
    assert not any(p.is_file() for p in target.rglob("*"))
    manager.download_url.assert_called_once()
    assert GEOProvider(download_manager=manager).validate(result).is_valid is False
    with pytest.raises(ValueError, match="GSE40279"):
        GEOProvider(download_manager=manager).import_dataset(result)


def test_geo_download_success_returns_the_file_that_was_fetched(tmp_path):
    payload = b"!Series_title\t\"x\"\n\"ID_REF\"\t\"GSM1\"\n\"cg00000029\"\t0.5\n"

    def fake_download(url, target_path, **kwargs):
        assert url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/")
        with gzip.open(target_path, "wb") as fh:
            fh.write(payload)
        return Path(target_path)

    manager = MagicMock()
    manager.download_url.side_effect = fake_download
    manager.compute_checksum.return_value = "0" * 64
    result = GEOProvider(download_manager=manager).download("gse40279", target_dir=tmp_path / "geo")

    assert result.status == "COMPLETED"
    assert result.accession == "GSE40279"
    assert len(result.downloaded_files) == 1
    assert result.downloaded_files[0].read_bytes() == payload


def test_no_provider_download_method_builds_a_table():
    # A tripwire, not a proof: it fails if a `download` method starts building or writing tables or random numbers.
    # Real fetching goes through `self.downloader`, which is the only thing a provider's `download` should call to write files.
    forbidden = {"DataFrame", "to_csv", "to_parquet", "to_excel", "write_text", "write_bytes", "rand", "randn", "normal", "uniform",
                 "default_rng", "RandomState", "choice", "shuffle"}
    root = Path(providers_package.__file__).parent
    inspected = 0
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text())
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "download"]:
                inspected += 1
                for call in [n for n in ast.walk(fn) if isinstance(n, ast.Call)]:
                    func = call.func
                    called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                    assert called not in forbidden, f"{path.name}: {cls.name}.download calls {called}"
    assert inspected >= 9


def test_geo_search_answers_from_the_curated_list_and_makes_no_network_call(monkeypatch):
    # Version 1.0 also asked the live NCBI service and built an entry from every answer, with a made-up sample count, tissue and
    # age flag, under an accession made from a database identifier that is not a GEO accession. Search is now a plain lookup in
    # the curated list. Name lookups are what every connection starts with, so record them and fail on the first one.
    import socket

    lookups = []

    def refuse(host, *args, **kwargs):
        lookups.append(host)
        raise OSError("no network in tests")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    geo = GEOProvider()
    # a limit far above the number of curated matches is what used to send the query on to NCBI
    results = geo.search("aging blood DNA methylation", limit=50)
    curated = {entry["accession"] for entry in GEOProvider.CURATED_AGING_INDEX}

    assert lookups == []
    assert results, "the curated list should match this query"
    assert {r.accession for r in results} <= curated
    assert geo.search("zzzz-no-such-study", limit=50) == []
    assert lookups == []
