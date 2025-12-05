# ==============================================
# Stephan Mabry
# Project: MIMIC-IV ICU Cohort Builder
#
# Build a first-24h ICU cohort for mortality prediction:
#   1. Load patients, admissions, icustays.
#   2. Build adult ICU cohort with in-hospital mortality label.
#   3. Aggregate first-24h vitals (chartevents, keyed by stay_id).
#   4. Aggregate first-24h labs (labevents, keyed by hadm_id).
#   5. Create clean features and write mimic_iv_icustay_first24h.csv.
# ==============================================

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

# ==============================================
# Configuration
# ==============================================

# Root that contains hosp\ and icu\
MIMIC_ROOT_DIR: str = r"D:\School\CSCI 544 Soft Computing\Paper2\mimic-iv-3.1"

OUTPUT_COHORT_CSV: str = "mimic_iv_icustay_first24h.csv"


# ==============================================
# Path helpers
# ==============================================


@dataclass
class MIMICRawPaths:
    root_dir: str

    @property
    def hosp_dir(self) -> str:
        return os.path.join(self.root_dir, "hosp")

    @property
    def icu_dir(self) -> str:
        return os.path.join(self.root_dir, "icu")

    def _resolve_csv(self, base_dir: str, stem: str) -> str:
        nested = os.path.join(base_dir, f"{stem}.csv", f"{stem}.csv")
        flat = os.path.join(base_dir, f"{stem}.csv")

        if os.path.exists(nested):
            return nested
        if os.path.exists(flat):
            return flat

        raise FileNotFoundError(
            f"Could not find CSV for '{stem}'. Tried:\n"
            f"  {nested}\n"
            f"  {flat}"
        )

    @property
    def patients_csv(self) -> str:
        return self._resolve_csv(self.hosp_dir, "patients")

    @property
    def admissions_csv(self) -> str:
        return self._resolve_csv(self.hosp_dir, "admissions")

    @property
    def labevents_csv(self) -> str:
        # labevents lives in hosp in your layout
        return self._resolve_csv(self.hosp_dir, "labevents")

    @property
    def icustays_csv(self) -> str:
        return self._resolve_csv(self.icu_dir, "icustays")

    @property
    def chartevents_csv(self) -> str:
        return self._resolve_csv(self.icu_dir, "chartevents")


# ==============================================
# Feature config
# ==============================================


@dataclass
class CohortFeatureConfig:
    first_hours: int
    vital_itemids: Dict[str, List[int]]
    lab_itemids: Dict[str, List[int]]


def build_simple_feature_config() -> CohortFeatureConfig:
    vital_itemids: Dict[str, List[int]] = {
        "heart_rate": [220045, 211],
        "mean_arterial_pressure": [220052, 456],
        "resp_rate": [220210, 618],
        "spo2": [220277, 646],
        "temperature": [223762, 223761, 676],
    }

    lab_itemids: Dict[str, List[int]] = {
        "lactate": [50813],
        "creatinine": [50912],
        "wbc": [51301],
        "hemoglobin": [51221, 51222],
    }

    return CohortFeatureConfig(
        first_hours=24,
        vital_itemids=vital_itemids,
        lab_itemids=lab_itemids,
    )


# ==============================================
# Core cohort building
# ==============================================


def _load_core_cohort(paths: MIMICRawPaths) -> pd.DataFrame:
    print("Loading patients, admissions, icustays...")

    patients = pd.read_csv(paths.patients_csv)
    admissions = pd.read_csv(paths.admissions_csv)
    icustays = pd.read_csv(paths.icustays_csv)

    merged = (
        icustays.merge(admissions, on=["subject_id", "hadm_id"], how="inner")
        .merge(patients, on="subject_id", how="inner")
    )

    if "anchor_age" in merged.columns:
        merged = merged[merged["anchor_age"] >= 18.0]

    if "hospital_expire_flag" not in merged.columns:
        raise ValueError("Expected 'hospital_expire_flag' in admissions data.")

    merged["mortality"] = merged["hospital_expire_flag"].astype(int)

    merged["intime"] = pd.to_datetime(merged["intime"])
    merged["outtime"] = pd.to_datetime(merged["outtime"])

    merged = merged.sort_values(["subject_id", "intime"])
    merged = merged.groupby("subject_id", as_index=False).first()

    print(f"Base ICU cohort size: {len(merged)} stays")
    return merged


def _build_intime_map(icu_cohort: pd.DataFrame, key_col: str) -> Dict[int, pd.Timestamp]:
    intime_map: Dict[int, pd.Timestamp] = {}
    for key, intime in icu_cohort[[key_col, "intime"]].itertuples(index=False, name=None):
        intime_map[int(key)] = pd.to_datetime(intime)
    return intime_map


# ==============================================
# Time-series aggregation
# ==============================================


def _aggregate_timeseries_events(
    csv_path: str,
    stay_ids,
    item_map: Dict[str, List[int]],
    intime_map: Dict[int, pd.Timestamp],
    first_hours: int,
    time_column: str,
    stay_column: str,
    itemid_column: str,
    value_column: str,
    parse_date_columns: List[str],
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    print(f"Aggregating events from {csv_path}...")

    stay_id_list = np.asarray(stay_ids).tolist()
    stay_id_set = set(int(s) for s in stay_id_list)

    itemid_to_feature: Dict[int, str] = {}
    for feature_name, itemids in item_map.items():
        for iid in itemids:
            itemid_to_feature[int(iid)] = feature_name
    itemid_set = set(itemid_to_feature.keys())

    agg_frames: List[pd.DataFrame] = []

    reader = pd.read_csv(
        csv_path,
        chunksize=chunksize,
        parse_dates=parse_date_columns,
        usecols=[stay_column, itemid_column, time_column, value_column],
    )

    for chunk_idx, chunk in enumerate(reader):
        print(f"  Processing chunk {chunk_idx + 1}...")

        # Coerce key column to numeric, drop rows where it is missing,
        # then cast to int64. This fixes NaNs in labevents.hadm_id.
        chunk[stay_column] = pd.to_numeric(chunk[stay_column], errors="coerce")
        chunk = chunk.dropna(subset=[stay_column])
        chunk[stay_column] = chunk[stay_column].astype("int64")

        chunk[itemid_column] = pd.to_numeric(chunk[itemid_column], errors="coerce")
        chunk = chunk.dropna(subset=[itemid_column])
        chunk[itemid_column] = chunk[itemid_column].astype("int64")

        mask_stay = chunk[stay_column].isin(stay_id_set)
        mask_item = chunk[itemid_column].isin(itemid_set)
        filtered = chunk[mask_stay & mask_item].copy()
        if filtered.empty:
            continue

        filtered["feature"] = filtered[itemid_column].map(itemid_to_feature)
        filtered["intime"] = filtered[stay_column].map(intime_map)

        filtered["hours_from_intime"] = (
            filtered[time_column] - filtered["intime"]
        ).dt.total_seconds() / 3600.0

        time_mask = (filtered["hours_from_intime"] >= 0.0) & (
            filtered["hours_from_intime"] <= float(first_hours)
        )
        filtered = filtered[time_mask]
        if filtered.empty:
            continue

        filtered = filtered.sort_values([stay_column, "feature", time_column])

        group_cols = [stay_column, "feature"]
        g = filtered.groupby(group_cols)

        df_chunk = g.agg(
            value_sum=(value_column, "sum"),
            value_count=(value_column, "count"),
            value_min=(value_column, "min"),
            value_max=(value_column, "max"),
            last_value=(value_column, "last"),
            last_time=(time_column, "last"),
        ).reset_index()

        agg_frames.append(df_chunk)

    if len(agg_frames) == 0:
        print("  No matching events found.")
        return pd.DataFrame()

    all_agg = pd.concat(agg_frames, axis=0, ignore_index=True)

    all_agg = all_agg.sort_values([stay_column, "feature", "last_time"])

    group_cols_final = [stay_column, "feature"]
    grouped = all_agg.groupby(group_cols_final, as_index=False)

    combined = grouped.agg(
        value_sum=("value_sum", "sum"),
        value_count=("value_count", "sum"),
        value_min=("value_min", "min"),
        value_max=("value_max", "max"),
        last_value=("last_value", "last"),
    )

    combined["value_mean"] = combined["value_sum"] / combined["value_count"].clip(lower=1)

    return combined


def _pivot_feature_table(
    combined: pd.DataFrame,
    stay_column: str,
    feature_column: str,
    prefix: str,
) -> pd.DataFrame:
    if combined.empty:
        return pd.DataFrame()

    melted = combined[
        [stay_column, feature_column, "value_mean", "value_min", "value_max", "last_value"]
    ].copy()

    melted = melted.melt(
        id_vars=[stay_column, feature_column],
        value_vars=["value_mean", "value_min", "value_max", "last_value"],
        var_name="metric",
        value_name="value",
    )

    metric_suffix_map: Dict[str, str] = {
        "value_mean": "mean_24h",
        "value_min": "min_24h",
        "value_max": "max_24h",
        "last_value": "last_24h",
    }
    melted["metric_suffix"] = melted["metric"].map(metric_suffix_map)

    melted["feature_col"] = (
        melted[feature_column].astype(str)
        + "_"
        + prefix
        + "_"
        + melted["metric_suffix"]
    )

    wide = melted.pivot_table(
        index=stay_column,
        columns="feature_col",
        values="value",
        aggfunc="mean",
    )

    wide = wide.reset_index()
    wide.columns = [stay_column] + [str(c) for c in wide.columns[1:]]

    return wide


# ==============================================
# Orchestration
# ==============================================


def build_mimic_iv_cohort() -> None:
    if os.path.exists(OUTPUT_COHORT_CSV):
        print(
            f"Output cohort already exists at '{OUTPUT_COHORT_CSV}'. "
            f"Delete it if you want to rebuild."
        )
        return

    paths = MIMICRawPaths(root_dir=MIMIC_ROOT_DIR)
    feat_cfg = build_simple_feature_config()

    icu_cohort = _load_core_cohort(paths)

    stay_ids = icu_cohort["stay_id"].values.astype("int64")
    hadm_ids = icu_cohort["hadm_id"].dropna().values.astype("int64")

    intime_map_stay = _build_intime_map(icu_cohort, "stay_id")
    intime_map_hadm = _build_intime_map(icu_cohort, "hadm_id")

    # Vitals: chartevents, keyed by stay_id
    vitals_long = _aggregate_timeseries_events(
        csv_path=paths.chartevents_csv,
        stay_ids=stay_ids,
        item_map=feat_cfg.vital_itemids,
        intime_map=intime_map_stay,
        first_hours=feat_cfg.first_hours,
        time_column="charttime",
        stay_column="stay_id",
        itemid_column="itemid",
        value_column="valuenum",
        parse_date_columns=["charttime"],
    )
    vitals_wide = _pivot_feature_table(
        vitals_long,
        stay_column="stay_id",
        feature_column="feature",
        prefix="vital",
    )

    # Labs: labevents, keyed by hadm_id
    labs_long = _aggregate_timeseries_events(
        csv_path=paths.labevents_csv,
        stay_ids=hadm_ids,
        item_map=feat_cfg.lab_itemids,
        intime_map=intime_map_hadm,
        first_hours=feat_cfg.first_hours,
        time_column="charttime",
        stay_column="hadm_id",
        itemid_column="itemid",
        value_column="valuenum",
        parse_date_columns=["charttime"],
    )
    labs_wide = _pivot_feature_table(
        labs_long,
        stay_column="hadm_id",
        feature_column="feature",
        prefix="lab",
    )

    cohort = icu_cohort.copy()
    cohort = cohort.merge(vitals_wide, on="stay_id", how="left")
    cohort = cohort.merge(labs_wide, on="hadm_id", how="left")

    if "anchor_age" in cohort.columns:
        cohort["age"] = cohort["anchor_age"].astype(float)

    if "mean_arterial_pressure_vital_mean_24h" in cohort.columns:
        cohort["mean_arterial_pressure"] = cohort["mean_arterial_pressure_vital_mean_24h"]

    if "spo2_vital_min_24h" in cohort.columns:
        cohort["spo2"] = cohort["spo2_vital_min_24h"]

    if "lactate_lab_max_24h" in cohort.columns:
        cohort["lactate"] = cohort["lactate_lab_max_24h"]

    if "creatinine_lab_max_24h" in cohort.columns:
        cohort["creatinine"] = cohort["creatinine_lab_max_24h"]

    cohort = cohort.dropna(subset=["mortality"])

    print(f"Final cohort size (after dropping missing mortality): {len(cohort)} stays")
    cohort.to_csv(OUTPUT_COHORT_CSV, index=False)
    print(f"Flattened cohort written to '{OUTPUT_COHORT_CSV}'.")


if __name__ == "__main__":
    build_mimic_iv_cohort()
