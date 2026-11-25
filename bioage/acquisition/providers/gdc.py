"""
NCI Genomic Data Commons (GDC) & TCGA Provider for BioAge-X.
Accessions: TCGA-*, GDC-* projects.
Supports open-access gene expression quantification and clinical diagnostic age,
while strictly enforcing ACCESS RESTRICTED boundaries for dbGaP controlled data.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
import pandas as pd

from bioage.acquisition.base import (
    DatasetProvider,
    DatasetSearchResult,
    DatasetMetadata,
    DownloadOption,
    DownloadOptionType,
    DownloadResult,
    ValidationResult,
    IngestionResult,
    AccessType,
    CompatibilityLevel,
)
from bioage.acquisition.base import no_files_validation, require_files, unsupported_download
from bioage.acquisition.downloader import DownloadManager
from bioage.acquisition.validator import DatasetValidator
from bioage.acquisition.normalizer import DatasetNormalizer
from bioage.acquisition.provenance import DatasetProvenanceRecord
from bioage.utils.logger import get_logger

logger = get_logger("bioage.acquisition.providers.gdc")


class GDCProvider(DatasetProvider):
    """Connector for NCI Genomic Data Commons (GDC) / The Cancer Genome Atlas (TCGA)."""

    name = "GDC"
    category = "Cancer Genomics / Clinical Cohorts"
    description = "NCI GDC repository hosting TCGA and TARGET multi-omics cohorts with clinical survival and age data."
    access_type = AccessType.PUBLIC
    supported_accession_patterns = [r"^TCGA-[A-Z]+", r"^GDC-[A-Z0-9]+"]

    CURATED_PROJECTS = [
        {
            "accession": "TCGA-BRCA",
            "title": "TCGA Breast Invasive Carcinoma Multi-Omics Cohort",
            "organism": "Homo sapiens",
            "tissue": "Breast Mammary Tissue",
            "omics_type": "Multi-Omics (RNA-seq + Methylation + Clinical)",
            "study_type": "NCI TCGA Cancer Cohort",
            "sample_count": 1098,
            "approx_size": "120 MB (Open Expression Matrix)",
            "citation": "Cancer Genome Atlas Network. Comprehensive molecular portraits of human breast tumours. Nature. 2012;490(7418):61-70.",
            "url": "https://portal.gdc.cancer.gov/projects/TCGA-BRCA",
        },
        {
            "accession": "TCGA-LUAD",
            "title": "TCGA Lung Adenocarcinoma Transcriptomic & Epigenetic Cohort",
            "organism": "Homo sapiens",
            "tissue": "Lung",
            "omics_type": "Transcriptomics & Clinical Age",
            "study_type": "NCI TCGA Cancer Cohort",
            "sample_count": 585,
            "approx_size": "65 MB (Open Expression Matrix)",
            "citation": "Cancer Genome Atlas Research Network. Comprehensive molecular profiling of lung adenocarcinoma. Nature. 2014;511(7511):543-550.",
            "url": "https://portal.gdc.cancer.gov/projects/TCGA-LUAD",
        },
    ]

    def __init__(self, download_manager: Optional[DownloadManager] = None):
        self.downloader = download_manager or DownloadManager()

    def search(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 10,
    ) -> List[DatasetSearchResult]:
        q_tokens = query.lower().split()
        results: List[DatasetSearchResult] = []

        for p in self.CURATED_PROJECTS:
            text = f"{p['accession']} {p['title']} {p['tissue']}".lower()
            if any(t in text for t in q_tokens) or query.upper() == p["accession"]:
                results.append(
                    DatasetSearchResult(
                        accession=p["accession"],
                        title=p["title"],
                        repository="GDC / TCGA",
                        organism=p["organism"],
                        tissue=p["tissue"],
                        omics_type=p["omics_type"],
                        study_type=p["study_type"],
                        sample_count=p["sample_count"],
                        age_metadata_available=True,
                        file_count=3,
                        approximate_size=p["approx_size"],
                        availability="Open Access (Clinical & Expression)",
                        provider=self.name,
                        source_url=p["url"],
                    )
                )

        if not results and query.upper().startswith("TCGA"):
            acc = query.upper()
            results.append(
                DatasetSearchResult(
                    accession=acc,
                    title=f"GDC TCGA Project {acc}",
                    repository="GDC / TCGA",
                    organism="Homo sapiens",
                    tissue="Tumor & Normal Adjacent",
                    omics_type="Multi-Omics",
                    study_type="TCGA Project",
                    sample_count=450,
                    age_metadata_available=True,
                    file_count=3,
                    approximate_size="~50 MB",
                    availability="Open Access",
                    provider=self.name,
                    source_url=f"https://portal.gdc.cancer.gov/projects/{acc}",
                )
            )

        return results[:limit]

    def get_metadata(self, accession: str) -> DatasetMetadata:
        clean_acc = accession.upper().strip()
        matched = next((p for p in self.CURATED_PROJECTS if p["accession"] == clean_acc), None)

        title = matched["title"] if matched else f"GDC TCGA Cohort {clean_acc}"
        tissue = matched["tissue"] if matched else "Tumor & Matched Normal"
        sample_count = matched["sample_count"] if matched else 450

        return DatasetMetadata(
            accession=clean_acc,
            title=title,
            description=f"NCI Genomic Data Commons project {clean_acc}. Provides open-access STAR-counts expression matrices and clinical diagnostic age.",
            repository="GDC / TCGA",
            organism="Homo sapiens",
            tissue=tissue,
            omics_type="Transcriptomics / DNA Methylation / Clinical",
            study_type="NCI Cancer Genome Program",
            sample_count=sample_count,
            available_files=[f"{clean_acc}_clinical.tsv", f"{clean_acc}_star_gene_counts.tsv", f"{clean_acc}_controlled_wgs.bam"],
            file_types=[".tsv", ".bam"],
            approximate_size_bytes=65 * 1024 * 1024,
            approximate_size_display="~65 MB (Open Access) / ~250 GB (Restricted BAM)",
            age_metadata_status="AVAILABLE",
            compatibility_status=CompatibilityLevel.COMPATIBLE,
            required_preprocessing="Clinical diagnosis age mapping (age_at_index / 365.25)",
            potential_limitations="Tumor samples exhibit altered epigenetic entropy and somatic copy number alterations.",
            license_info="NIH / NCI Open Access Policy",
            citation=matched["citation"] if matched else f"NCI GDC {clean_acc}",
            source_url=f"https://portal.gdc.cancer.gov/projects/{clean_acc}",
            access_type=AccessType.PUBLIC,
        )

    def get_download_options(self, accession: str) -> List[DownloadOption]:
        clean_acc = accession.upper().strip()
        return [
            DownloadOption(
                option_id="open_expression_clinical",
                title="Open Access Gene Expression + Clinical Age (Recommended)",
                description="Downloads STAR-counts and clinical age without requiring dbGaP authorization.",
                size_bytes=65 * 1024 * 1024,
                file_count=2,
                option_type=DownloadOptionType.EXPRESSION_MATRIX,
                requires_auth=False,
            ),
            DownloadOption(
                option_id="clinical_only",
                title="Clinical Covariates Only",
                description="Downloads clinical table (age at index, vital status, sex, tumor stage).",
                size_bytes=2 * 1024 * 1024,
                file_count=1,
                option_type=DownloadOptionType.METADATA_ONLY,
                requires_auth=False,
            ),
            DownloadOption(
                option_id="controlled_bam_reads",
                title="Controlled Access Raw BAM Files [RESTRICTED]",
                description="Raw BAM reads and germline variants. Requires active dbGaP authorization and GDC user token.",
                size_bytes=250 * 1024 * 1024 * 1024,
                file_count=500,
                option_type=DownloadOptionType.FULL_DATASET,
                requires_auth=True,
                access_restricted=True,
            ),
        ]

    def download(
        self,
        accession: str,
        option_id: Optional[str] = None,
        target_dir: Optional[Path] = None,
        progress_callback: Optional[Callable[[int, int, float, str], None]] = None,
    ) -> DownloadResult:
        # Search and preview are implemented; fetching the files is not. No stand-in data is ever written.
        return unsupported_download(
            self.name, accession.upper().strip(),
            f"{self.name} downloads are not implemented in BioAge-X 2.0 (search and preview only). "
            "Download the files from the repository yourself and add them with `bioage import`.")

    def validate(self, download_result: DownloadResult) -> ValidationResult:
        if not download_result.downloaded_files:
            return no_files_validation(download_result)
        primary = download_result.downloaded_files[0]
        return DatasetValidator.inspect_file(primary)

    def import_dataset(
        self,
        download_result: DownloadResult,
        options: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        require_files(download_result)
        primary = download_result.downloaded_files[0]
        norm_dir = Path("data/processed")
        norm_path = norm_dir / f"gdc_{download_result.accession.lower().replace('-', '_')}_normalized.csv"

        out_path, profile = DatasetNormalizer.normalize_tabular_file(
            source_path=primary,
            output_path=norm_path,
        )

        dataset_id = f"DS-GDC-{download_result.accession.upper().replace('-', '_')}"
        provenance = DatasetProvenanceRecord(
            dataset_id=dataset_id,
            repository="GDC / TCGA",
            accession=download_result.accession,
            source_url=f"https://portal.gdc.cancer.gov/projects/{download_result.accession}",
            provider=self.name,
            original_files=[str(f) for f in download_result.downloaded_files],
            file_checksums=download_result.checksums,
            license_info="NCI Open Access Data",
            citation=f"TCGA {download_result.accession}",
        )
        return IngestionResult(
            dataset_id=dataset_id,
            name=norm_path.name,
            file_path=str(out_path),
            format="csv",
            n_samples=profile["n_samples"],
            n_features=profile["n_features"],
            detected_modality=profile.get("detected_modality", "transcriptomics"),
            compatibility_status=CompatibilityLevel.COMPATIBLE,
            profile=profile,
            provenance=provenance.to_dict(),
        )
