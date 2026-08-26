from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


DEFAULTS = {
    "ReferenceGridFile": "data/reference_grid/dtm_slope_merit.dem_m_250m_s0..0cm_2018_v1.0.tif",
    "LPIDirectory": "data/lpi",
    "GroundwaterTableDepthDirectory": "data/groundwater_table_depth",
    "GlobalLC100File": "data/landcover/PROBAV_LC100_global_v3.0.1_2019-nrt_Discrete-Classification-map_EPSG-4326.tif",
    "SeasonalityDirectory": "data/seasonality",
    "ModelFile": "model/quakeliq_hbm_20260707.rds",
    "ResultsDirectory": "results",
    "RscriptExe": "Rscript",
    "RLibrary": ".r-library",
    "PGAThreshold": "0.1",
    "DomainMode": "threshold",
    "N_DRAWS": "200",
    "BatchSize": "30000",
    "Seed": "42",
    "Dist2WaterSearchDistance": "100.0",
    "PermanentWaterMinMonths": "10",
}


def read_input_file(path: str | Path) -> dict[str, str]:
    """Read QuakeLiq ``Input.txt`` setting/value pairs."""
    input_path = Path(path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input configuration file not found: {input_path}")

    lines = input_path.read_text(encoding="utf-8-sig").splitlines()
    values = DEFAULTS.copy()
    for index, line in enumerate(lines[:-1]):
        stripped = line.strip()
        if not stripped.startswith("#") or "(" not in stripped or ")" not in stripped:
            continue
        key = stripped.split("(", 1)[1].split(")", 1)[0].strip()
        if key in DEFAULTS:
            value = lines[index + 1].strip()
            if value and not value.startswith("#") and not value.startswith("="):
                values[key] = value
    return values


@dataclass(frozen=True)
class QuakeLiqConfig:
    root: Path
    reference_grid: Path
    lpi_dir: Path
    gwtd_dir: Path
    lc100_raster: Path
    seasonality_dir: Path
    model_rds: Path
    results_dir: Path
    rscript_exe: Path
    r_library: Path
    pga_threshold_g: float
    domain_mode: str
    n_draws: int
    batch_size: int
    seed: int
    dist2water_search_km: float
    permanent_water_min_months: int

    @classmethod
    def load(cls, path: str | Path | None = None) -> "QuakeLiqConfig":
        input_path = Path(path) if path else Path(__file__).resolve().parents[1] / "Input.txt"
        input_path = input_path.resolve()
        values = read_input_file(input_path)
        root = input_path.parent

        def resolve(value: str) -> Path:
            candidate = Path(value)
            return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()

        executable = values["RscriptExe"]
        candidate = Path(executable)
        if candidate.is_absolute() or candidate.parent != Path("."):
            rscript_exe = resolve(executable)
        else:
            discovered = shutil.which(executable)
            rscript_exe = Path(discovered).resolve() if discovered else candidate

        return cls(
            root=root,
            reference_grid=resolve(values["ReferenceGridFile"]),
            lpi_dir=resolve(values["LPIDirectory"]),
            gwtd_dir=resolve(values["GroundwaterTableDepthDirectory"]),
            lc100_raster=resolve(values["GlobalLC100File"]),
            seasonality_dir=resolve(values["SeasonalityDirectory"]),
            model_rds=resolve(values["ModelFile"]),
            results_dir=resolve(values["ResultsDirectory"]),
            rscript_exe=rscript_exe,
            r_library=resolve(values["RLibrary"]),
            pga_threshold_g=float(values["PGAThreshold"]),
            domain_mode=values["DomainMode"].strip().lower(),
            n_draws=int(values["N_DRAWS"]),
            batch_size=int(values["BatchSize"]),
            seed=int(values["Seed"]),
            dist2water_search_km=float(values["Dist2WaterSearchDistance"]),
            permanent_water_min_months=int(values["PermanentWaterMinMonths"]),
        )

    def required_data_files(self) -> list[Path]:
        regions = ("Africa", "Asia", "Australia", "Europe", "North-America", "Oceania", "South-America")
        lpi_files = [
            self.lpi_dir / region / f"LPI_{coefficient}_{region}.tif"
            for region in regions
            for coefficient in ("A", "B")
        ]
        groundwater_files = [
            self.gwtd_dir / name
            for name in (
                "AFRICA_WTD_annualmean.tif",
                "EURASIA_WTD_annualmean.tif",
                "NAMERICA_WTD_annualmean.tif",
                "OCEANIA_WTD_annualmean.tif",
                "SAMERICA_WTD_annualmean.tif",
            )
        ]
        return [self.reference_grid, self.lc100_raster, *lpi_files, *groundwater_files]

    def validate(self) -> None:
        if self.domain_mode not in {"rectangle", "threshold"}:
            raise ValueError("DomainMode must be 'rectangle' or 'threshold'.")
        if self.pga_threshold_g <= 0:
            raise ValueError("PGAThreshold must be positive.")
        if self.n_draws <= 0:
            raise ValueError("N_DRAWS must be positive.")
        if self.batch_size <= 0:
            raise ValueError("BatchSize must be positive.")
        if self.dist2water_search_km <= 0:
            raise ValueError("Dist2WaterSearchDistance must be positive.")
        if not 1 <= self.permanent_water_min_months <= 12:
            raise ValueError("PermanentWaterMinMonths must be between 1 and 12.")

        problems = []
        missing_data = [str(path) for path in self.required_data_files() if not path.is_file()]
        if missing_data:
            problems.append(
                "Required QuakeLiq data files are missing:\n"
                + "\n".join(missing_data)
                + f"\nSee {self.root / 'data' / 'README.md'} for sources and filenames."
            )
        if not self.model_rds.is_file():
            problems.append(f"QuakeLiq model is missing: {self.model_rds}")
        if not self.rscript_exe.is_file():
            problems.append(
                f"Rscript was not found: {self.rscript_exe}. Set RscriptExe in Input.txt "
                "to an absolute path or add Rscript to PATH."
            )
        if problems:
            raise FileNotFoundError("\n\n".join(problems))
