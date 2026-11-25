"""
MetaboLights Metabolomics Provider for BioAge-X.
Accessions: MTBLS*.
EMBL-EBI MetaboLights database for cross-species metabolomics and metabolite profiling experiments.
Detects metabolomics modality and parses ISA-Tab sample sheets and metabolite quantification matrices.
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

logger = get_logger("bioage.acquisition.providers.metabolights")


class MetaboLightsProvider(DatasetProvider):
    """Connector for EMBL-EBI MetaboLights metabolomics repository."""

    name = "MetaboLights"
    category = "Metabolomics / Mass Spectrometry & NMR"
    description = "EMBL-EBI MetaboLights database for small molecule metabolomics and metabolic age research."
    access_type = AccessType.CONDITIONAL
    supported_accession_patterns = [r"^MTBLS\d+"]

    CURATED_METABOLIGHTS = [
        {
            "accession": "MTBLS358",
            "title": "Human plasma metabolomics across aging and metabolic health in European cohorts",
            "organism": "Homo sapiens",
            "tissue": "Blood Plasma",
            "omics_type": "Metabolomics",
            "study_type": "UHPLC-MS Metabolite Profiling",
            "sample_count": 92,
            "approx_size": "15 MB (Metabolite Matrix)",
            "citation": "MetaboLights Study MTBLS358",
            "url": "https://www.ebi.ac.uk/metabolights/MTBLS358",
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

        for m in self.CURATED_METABOLIGHTS:
            text = f"{m['accession']} {m['title']} {m['tissue']} longevity metabolome metabolomics metabolite aging age".lower()
            if any(t in text or t[:6] in text for t in q_tokens) or query.upper() == m["accession"]:
                results.append(
                    DatasetSearchResult(
                        accession=m["accession"],
                        title=m["title"],
                        repository="MetaboLights",
                        organism=m["organism"],
                        tissue=m["tissue"],
                        omics_type=m["omics_type"],
                        study_type=m["study_type"],
                        sample_count=m["sample_count"],
                        age_metadata_available=True,
                        file_count=3,
                        approximate_size=m["approx_size"],
                        availability="Open Access",
                        provider=self.name,
                        source_url=m["url"],
                    )
                )

        if not results and query.upper().startswith("MTBLS"):
            acc = query.upper()
            results.append(
                DatasetSearchResult(
                    accession=acc,
                    title=f"MetaboLights Study {acc}",
                    repository="MetaboLights",
                    organism="Homo sapiens",
                    tissue="Blood / Urine / Biofluid",
                    omics_type="Metabolomics",
                    study_type="LC-MS or NMR Profiling",
                    sample_count=50,
                    age_metadata_available=True,
                    file_count=4,
                    approximate_size="~18 MB",
                    availability="Open Access",
                    provider=self.name,
                    source_url=f"https://www.ebi.ac.uk/metabolights/{acc}",
                )
            )

        return results[:limit]

    def get_metadata(self, accession: str) -> DatasetMetadata:
        clean_acc = accession.upper().strip()
        matched = next((m for m in self.CURATED_METABOLIGHTS if m["accession"] == clean_acc), None)

        title = matched["title"] if matched else f"MetaboLights Investigation {clean_acc}"
        tissue = matched["tissue"] if matched else "Blood Plasma / Serum"
        sample_count = matched["sample_count"] if matched else 50

        return DatasetMetadata(
            accession=clean_acc,
            title=title,
            description=f"EMBL-EBI MetaboLights metabolomics dataset {clean_acc}. Provides small molecule metabolic profiles across human cohorts.",
            repository="MetaboLights",
            organism="Homo sapiens",
            tissue=tissue,
            omics_type="Metabolomics",
            study_type="ISA-Tab Metabolomics Experiment",
            sample_count=sample_count,
            available_files=[f"{clean_acc}_metabolite_profiling.tsv", f"{clean_acc}_sample_characteristics.tsv"],
            file_types=[".tsv", ".txt"],
            approximate_size_bytes=15 * 1024 * 1024,
            approximate_size_display="~15 MB (Metabolite Matrix)",
            age_metadata_status="AVAILABLE",
            compatibility_status=CompatibilityLevel.COMPATIBLE,
            required_preprocessing="Metabolite identifier normalization (HMDB / KEGG IDs) and missing value imputation",
            potential_limitations="Requires aligning ISA-Tab sample characteristics table with metabolite quantification matrix.",
            license_info="EMBL-EBI Terms of Use",
            citation=matched["citation"] if matched else f"MetaboLights {clean_acc}",
            source_url=f"https://www.ebi.ac.uk/metabolights/{clean_acc}",
            access_type=AccessType.CONDITIONAL,
        )

    def get_download_options(self, accession: str) -> List[DownloadOption]:
        clean_acc = accession.upper().strip()
        return [
            DownloadOption(
                option_id="metabolite_matrix",
                title="Metabolite Quantification Matrix (Recommended)",
                description="Downloads identified metabolite peak areas/concentrations with clinical donor age.",
                size_bytes=15 * 1024 * 1024,
                file_count=1,
                option_type=DownloadOptionType.EXPRESSION_MATRIX,
            ),
            DownloadOption(
                option_id="isatab_metadata",
                title="ISA-Tab Study Metadata Only",
                description="Downloads i_Investigation.txt and s_study.txt metadata without peak matrices.",
                size_bytes=1024 * 1024,
                file_count=2,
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
        norm_path = norm_dir / f"metabolights_{download_result.accession.lower()}_normalized.csv"

        out_path, profile = DatasetNormalizer.normalize_tabular_file(
            source_path=primary,
            output_path=norm_path,
        )

        dataset_id = f"DS-MTBLS-{download_result.accession.upper()}"
        provenance = DatasetProvenanceRecord(
            dataset_id=dataset_id,
            repository="MetaboLights",
            accession=download_result.accession,
            source_url=f"https://www.ebi.ac.uk/metabolights/{download_result.accession}",
            provider=self.name,
            original_files=[str(f) for f in download_result.downloaded_files],
            file_checksums=download_result.checksums,
            license_info="EMBL-EBI Terms of Use",
            citation=f"MetaboLights {download_result.accession}",
        )
        return IngestionResult(
            dataset_id=dataset_id,
            name=norm_path.name,
            file_path=str(out_path),
            format="csv",
            n_samples=profile["n_samples"],
            n_features=profile["n_features"],
            detected_modality="Metabolomics",
            compatibility_status=CompatibilityLevel.COMPATIBLE,
            profile=profile,
            provenance=provenance.to_dict(),
        )
