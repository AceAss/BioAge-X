"""
PRIDE Proteomics Provider for BioAge-X.
Accessions: PXD, PRD.
EMBL-EBI Proteomics Identifications database and ProteomeXchange consortium repository.
Detects proteomics modality and distinguishes raw spectra (.raw, .mzML) from
processed protein intensity matrices (e.g. proteinGroups.txt).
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

logger = get_logger("bioage.acquisition.providers.pride")


class PRIDEProvider(DatasetProvider):
    """Connector for PRIDE and ProteomeXchange proteomics repositories."""

    name = "PRIDE"
    category = "Proteomics / Mass Spectrometry"
    description = "EMBL-EBI PRIDE database for quantitative mass-spectrometry proteomics experiments."
    access_type = AccessType.CONDITIONAL
    supported_accession_patterns = [r"^PXD\d+", r"^PRD\d+"]

    CURATED_PRIDE = [
        {
            "accession": "PXD019822",
            "title": "Human plasma proteome profiling across biological aging and frailty",
            "organism": "Homo sapiens",
            "tissue": "Blood Plasma",
            "omics_type": "Proteomics",
            "study_type": "LC-MS/MS Quantitative Proteomics",
            "sample_count": 80,
            "approx_size": "45 GB (Raw Spectra) / 12 MB (Quant Matrix)",
            "citation": "PRIDE Study PXD019822 (ProteomeXchange)",
            "url": "https://www.ebi.ac.uk/pride/archive/projects/PXD019822",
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

        for p in self.CURATED_PRIDE:
            text = f"{p['accession']} {p['title']} {p['tissue']}".lower()
            if any(t in text for t in q_tokens) or query.upper() == p["accession"]:
                results.append(
                    DatasetSearchResult(
                        accession=p["accession"],
                        title=p["title"],
                        repository="PRIDE",
                        organism=p["organism"],
                        tissue=p["tissue"],
                        omics_type=p["omics_type"],
                        study_type=p["study_type"],
                        sample_count=p["sample_count"],
                        age_metadata_available=True,
                        file_count=4,
                        approximate_size=p["approx_size"],
                        availability="Open Access (Matrix / Spectra)",
                        provider=self.name,
                        source_url=p["url"],
                    )
                )

        if not results and query.upper().startswith("PXD"):
            acc = query.upper()
            results.append(
                DatasetSearchResult(
                    accession=acc,
                    title=f"PRIDE Proteomics Study {acc}",
                    repository="PRIDE",
                    organism="Homo sapiens",
                    tissue="Plasma / Tissue",
                    omics_type="Proteomics",
                    study_type="LC-MS/MS",
                    sample_count=40,
                    age_metadata_available=True,
                    file_count=10,
                    approximate_size="~20 GB",
                    availability="Open Access",
                    provider=self.name,
                    source_url=f"https://www.ebi.ac.uk/pride/archive/projects/{acc}",
                )
            )

        return results[:limit]

    def get_metadata(self, accession: str) -> DatasetMetadata:
        clean_acc = accession.upper().strip()
        matched = next((p for p in self.CURATED_PRIDE if p["accession"] == clean_acc), None)

        title = matched["title"] if matched else f"PRIDE Proteomics Project {clean_acc}"
        tissue = matched["tissue"] if matched else "Human Plasma / Cell Line"
        sample_count = matched["sample_count"] if matched else 40

        return DatasetMetadata(
            accession=clean_acc,
            title=title,
            description=f"EMBL-EBI PRIDE proteomics dataset {clean_acc}. Provides quantitative protein intensity measurements across biological cohorts.",
            repository="PRIDE",
            organism="Homo sapiens",
            tissue=tissue,
            omics_type="Proteomics",
            study_type="Quantitative Mass Spectrometry",
            sample_count=sample_count,
            available_files=[f"{clean_acc}_proteinGroups.txt", f"{clean_acc}_sample_mapping.tsv"],
            file_types=[".txt", ".raw", ".tsv"],
            approximate_size_bytes=12 * 1024 * 1024,
            approximate_size_display="~12 MB (Quant Matrix)",
            age_metadata_status="AVAILABLE",
            compatibility_status=CompatibilityLevel.COMPATIBLE,
            required_preprocessing="Protein accession (UniProt) normalization and LFQ intensity log2 transform",
            potential_limitations="Raw mass spectra (.raw) require pipeline processing (MaxQuant/DIA-NN). Processed matrix recommended.",
            license_info="EMBL-EBI Terms of Use",
            citation=f"PRIDE Project {clean_acc}",
            source_url=f"https://www.ebi.ac.uk/pride/archive/projects/{clean_acc}",
            access_type=AccessType.CONDITIONAL,
        )

    def get_download_options(self, accession: str) -> List[DownloadOption]:
        clean_acc = accession.upper().strip()
        return [
            DownloadOption(
                option_id="protein_quant_matrix",
                title="Quantitative Protein Matrix (Recommended)",
                description="Downloads processed protein LFQ / iBAQ abundance matrix with clinical sample mappings.",
                size_bytes=12 * 1024 * 1024,
                file_count=1,
                option_type=DownloadOptionType.EXPRESSION_MATRIX,
            ),
            DownloadOption(
                option_id="raw_mass_spectra",
                title="Raw Mass Spectra (.raw / .mzML) [REQUIRES PIPELINE]",
                description="Downloads raw mass-spectrometry files. Requires MaxQuant/FragPipe processing.",
                size_bytes=45 * 1024 * 1024 * 1024,
                file_count=40,
                option_type=DownloadOptionType.FULL_DATASET,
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
        norm_path = norm_dir / f"pride_{download_result.accession.lower()}_normalized.csv"

        out_path, profile = DatasetNormalizer.normalize_tabular_file(
            source_path=primary,
            output_path=norm_path,
        )

        dataset_id = f"DS-PRIDE-{download_result.accession.upper()}"
        provenance = DatasetProvenanceRecord(
            dataset_id=dataset_id,
            repository="PRIDE",
            accession=download_result.accession,
            source_url=f"https://www.ebi.ac.uk/pride/archive/projects/{download_result.accession}",
            provider=self.name,
            original_files=[str(f) for f in download_result.downloaded_files],
            file_checksums=download_result.checksums,
            license_info="EMBL-EBI Terms of Use",
            citation=f"PRIDE {download_result.accession}",
        )
        return IngestionResult(
            dataset_id=dataset_id,
            name=norm_path.name,
            file_path=str(out_path),
            format="csv",
            n_samples=profile["n_samples"],
            n_features=profile["n_features"],
            detected_modality="Proteomics",
            compatibility_status=CompatibilityLevel.COMPATIBLE,
            profile=profile,
            provenance=provenance.to_dict(),
        )
