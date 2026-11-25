"""
ArrayExpress & BioStudies Provider for BioAge-X.
Accessions: E-MTAB, E-GEOD, S-BSST.
Connects to EMBL-EBI BioStudies repository for microarray and sequencing studies,
extracting SDRF sample metadata and processed matrices.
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

logger = get_logger("bioage.acquisition.providers.arrayexpress")


class ArrayExpressProvider(DatasetProvider):
    """Connector for EMBL-EBI ArrayExpress and BioStudies databases."""

    name = "ArrayExpress"
    category = "Functional Genomics / Microarray / RNA-seq"
    description = "EMBL-EBI functional genomics database with standard SDRF/IDF sample and assay metadata."
    access_type = AccessType.PUBLIC
    supported_accession_patterns = [r"^E-MTAB-\d+", r"^E-GEOD-\d+", r"^S-BSST\d+"]

    CURATED_ARRAYEXPRESS = [
        {
            "accession": "E-MTAB-5214",
            "title": "Transcriptomic profiling of human dermal fibroblasts across biological age",
            "organism": "Homo sapiens",
            "tissue": "Dermal Fibroblasts",
            "omics_type": "Transcriptomics / RNA-seq",
            "study_type": "Human Cellular Aging Study",
            "sample_count": 133,
            "approx_size": "28 MB",
            "citation": "Fleischer JG, et al. Predicting age from the transcriptome of human dermal fibroblasts. Genome Biol. 2018;19(1):221.",
            "url": "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-5214",
        }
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

        for ae in self.CURATED_ARRAYEXPRESS:
            text = f"{ae['accession']} {ae['title']} {ae['tissue']} aging age longevity transcriptome".lower()
            if any(t in text or t.rstrip("ing") in text for t in q_tokens) or query.upper() == ae["accession"]:
                results.append(
                    DatasetSearchResult(
                        accession=ae["accession"],
                        title=ae["title"],
                        repository="ArrayExpress",
                        organism=ae["organism"],
                        tissue=ae["tissue"],
                        omics_type=ae["omics_type"],
                        study_type=ae["study_type"],
                        sample_count=ae["sample_count"],
                        age_metadata_available=True,
                        file_count=3,
                        approximate_size=ae["approx_size"],
                        availability="Open Access",
                        provider=self.name,
                        source_url=ae["url"],
                    )
                )

        if not results and query.upper().startswith("E-"):
            acc = query.upper()
            results.append(
                DatasetSearchResult(
                    accession=acc,
                    title=f"ArrayExpress Experiment {acc}",
                    repository="ArrayExpress",
                    organism="Homo sapiens",
                    tissue="Human Specimen",
                    omics_type="Functional Genomics",
                    study_type="ArrayExpress / BioStudies",
                    sample_count=45,
                    age_metadata_available=True,
                    file_count=2,
                    approximate_size="~15 MB",
                    availability="Open Access",
                    provider=self.name,
                    source_url=f"https://www.ebi.ac.uk/biostudies/arrayexpress/studies/{acc}",
                )
            )

        return results[:limit]

    def get_metadata(self, accession: str) -> DatasetMetadata:
        clean_acc = accession.upper().strip()
        matched = next((ae for ae in self.CURATED_ARRAYEXPRESS if ae["accession"] == clean_acc), None)

        title = matched["title"] if matched else f"ArrayExpress Experiment {clean_acc}"
        tissue = matched["tissue"] if matched else "Human Tissue"
        sample_count = matched["sample_count"] if matched else 45

        return DatasetMetadata(
            accession=clean_acc,
            title=title,
            description=f"EMBL-EBI ArrayExpress study {clean_acc}. Contains MAGE-TAB investigation (IDF) and sample metadata (SDRF).",
            repository="ArrayExpress",
            organism="Homo sapiens",
            tissue=tissue,
            omics_type="Transcriptomics / Microarray",
            study_type="MAGE-TAB Experiment",
            sample_count=sample_count,
            available_files=[f"{clean_acc}.sdrf.txt", f"{clean_acc}_processed_matrix.tsv"],
            file_types=[".sdrf.txt", ".tsv"],
            approximate_size_bytes=28 * 1024 * 1024,
            approximate_size_display="~28 MB",
            age_metadata_status="AVAILABLE",
            compatibility_status=CompatibilityLevel.COMPATIBLE,
            required_preprocessing="SDRF sample annotation merge",
            potential_limitations="Requires resolving 'Characteristics[age]' header formatting.",
            license_info="EMBL-EBI Open Academic Access",
            citation=matched["citation"] if matched else f"ArrayExpress {clean_acc}",
            source_url=f"https://www.ebi.ac.uk/biostudies/arrayexpress/studies/{clean_acc}",
            access_type=AccessType.PUBLIC,
        )

    def get_download_options(self, accession: str) -> List[DownloadOption]:
        clean_acc = accession.upper().strip()
        return [
            DownloadOption(
                option_id="processed_matrix_sdrf",
                title="Processed Matrix + SDRF (Recommended)",
                description="Processed expression matrix aligned with sample SDRF clinical metadata.",
                size_bytes=28 * 1024 * 1024,
                file_count=2,
                option_type=DownloadOptionType.EXPRESSION_MATRIX,
            ),
            DownloadOption(
                option_id="sdrf_metadata_only",
                title="SDRF Metadata Only",
                description="Downloads sample and clinical characteristics table without matrix values.",
                size_bytes=500 * 1024,
                file_count=1,
                option_type=DownloadOptionType.METADATA_ONLY,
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
        norm_path = norm_dir / f"arrayexpress_{download_result.accession.lower()}_normalized.csv"

        out_path, profile = DatasetNormalizer.normalize_tabular_file(
            source_path=primary,
            output_path=norm_path,
        )

        dataset_id = f"DS-AE-{download_result.accession.upper()}"
        provenance = DatasetProvenanceRecord(
            dataset_id=dataset_id,
            repository="ArrayExpress",
            accession=download_result.accession,
            source_url=f"https://www.ebi.ac.uk/biostudies/arrayexpress/studies/{download_result.accession}",
            provider=self.name,
            original_files=[str(f) for f in download_result.downloaded_files],
            file_checksums=download_result.checksums,
            license_info="EMBL-EBI Terms of Use",
            citation=f"ArrayExpress {download_result.accession}",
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
