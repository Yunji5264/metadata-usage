# ============================================================
# Metadata-driven usage process for the proposed metadata model
# ============================================================
# This module contains pure functions and stable configuration only.
# Runtime state such as the S3 client, catalog, datasets, intermediate
# results and timings should be kept in the notebook, for example in a
# `state` dictionary. Functions receive these objects explicitly.

from __future__ import annotations

import io
import os
import re
import json
import time
import zipfile
import tempfile
import unicodedata
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

try:
    import boto3
    from botocore.client import Config
except Exception:  # pragma: no cover
    boto3 = None
    Config = None

try:
    import geopandas as gpd
except Exception:  # pragma: no cover
    gpd = None


# ============================================================
# 0. Stable configuration
# ============================================================

DEFAULT_BUCKET_NAME = "openlake"
DEFAULT_MINIO_ENDPOINT = "http://10.105.110.131:80"
DEFAULT_MINIO_ACCESS_KEY = "minio"
DEFAULT_MINIO_SECRET_KEY = "minio123"

bucket_name = DEFAULT_BUCKET_NAME
catalog_path = "well-being-and-age-friendliness/governance/catalog.json"
REF_SPATIAL_COMPLET_PATH = (
    "well-being-and-age-friendliness/"
    "governance/ref/ref_spatial/ref_spatial_complet.csv"
)
metadata_raw_dir = (
    "well-being-and-age-friendliness/"
    "governance/metadata/raw/"
)
raw_dataset_dir = (
    "well-being-and-age-friendliness/"
    "raw/"
)


# Lightweight runtime caches used by Step 2. They live only in the Python
# process and can be cleared from a notebook with clear_metadata_usage_caches().
_RAW_DATAFRAME_CACHE: Dict[Tuple[Any, ...], pd.DataFrame] = {}
_NEED_ALLOWED_VALUES_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def clear_metadata_usage_caches() -> None:
    """Clear in-memory caches used for raw dataset reads and spatial filters."""
    _RAW_DATAFRAME_CACHE.clear()
    _NEED_ALLOWED_VALUES_CACHE.clear()


def _iter_with_progress(items, *, desc: str):
    """Yield items with a notebook-friendly progress bar when tqdm is available."""
    if tqdm is None:
        return items
    return tqdm(items, desc=desc, unit="dataset", leave=True)


# ============================================================
# 1. MinIO and object loading
# ============================================================

def connect_minio(
    endpoint_url: str = DEFAULT_MINIO_ENDPOINT,
    access_key: str = DEFAULT_MINIO_ACCESS_KEY,
    secret_key: str = DEFAULT_MINIO_SECRET_KEY,
    region_name: str = "us-east-1",
):
    """Create and return a MinIO/S3 client."""
    if boto3 is None or Config is None:
        raise ImportError("boto3 and botocore are required to connect to MinIO.")
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4"),
        region_name=region_name,
    )


def minio_bytes(
    s3_client,
    object_key: str,
    bucket_name: str = DEFAULT_BUCKET_NAME,
    allow_empty: bool = False,
) -> bytes:
    """Read one MinIO/S3 object and return raw bytes."""
    if s3_client is None:
        raise RuntimeError("s3_client is required.")

    obj = s3_client.get_object(Bucket=bucket_name, Key=object_key)
    data = obj["Body"].read()

    if not allow_empty and (data is None or len(data) == 0):
        raise ValueError(f"MinIO object is empty: bucket={bucket_name}, key={object_key}")

    return data


def load_catalog(
    s3_client,
    path: str = catalog_path,
    bucket: str = DEFAULT_BUCKET_NAME,
) -> Dict[str, Any]:
    """Load the catalog JSON from MinIO/S3 and return it."""
    raw = minio_bytes(s3_client, path, bucket_name=bucket)
    return json.loads(raw.decode("utf-8"))


def load_ref_spatial_complet(
    s3_client,
    path: str = REF_SPATIAL_COMPLET_PATH,
    bucket: str = DEFAULT_BUCKET_NAME,
) -> bytes:
    """Load the complete spatial reference CSV from MinIO/S3 and return bytes."""
    return minio_bytes(s3_client, path, bucket_name=bucket)


def validate_ref_spatial_bytes(data: Optional[bytes]) -> Dict[str, Any]:
    """Return a lightweight validation report for spatial reference bytes."""
    report = {
        "loaded": data is not None,
        "size_bytes": len(data) if data is not None else 0,
        "empty": data is None or len(data) == 0,
        "columns": [],
    }
    if report["empty"]:
        return report
    try:
        report["columns"] = pd.read_csv(io.BytesIO(data), nrows=0).columns.tolist()
    except Exception as exc:
        report["error"] = str(exc)
    return report


def ensure_ref_spatial_loaded(ref_spatial_complet_bytes: Optional[bytes]) -> Dict[str, Any]:
    """Validate the reference table bytes and raise an explicit error if empty."""
    report = validate_ref_spatial_bytes(ref_spatial_complet_bytes)
    if report["empty"]:
        raise ValueError(
            "ref_spatial_complet_bytes is empty. Load it in the notebook with "
            "load_ref_spatial_complet(s3_client=state['s3']) and pass it explicitly."
        )
    return report


def inspect_ref_spatial_object(
    s3_client,
    prefix: Optional[str] = None,
    bucket: str = DEFAULT_BUCKET_NAME,
) -> pd.DataFrame:
    """List spatial reference objects under the reference prefix with sizes."""
    if s3_client is None:
        raise RuntimeError("s3_client is required.")
    if prefix is None:
        prefix = "/".join(REF_SPATIAL_COMPLET_PATH.split("/")[:-1]) + "/"

    rows = []
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rows.append({"key": obj.get("Key"), "size_bytes": obj.get("Size")})
    return pd.DataFrame(rows).sort_values("key") if rows else pd.DataFrame(columns=["key", "size_bytes"])


# ============================================================
# 2. Hierarchies and need/view definitions
# ============================================================

HIER = {
    "spatial": [
        [
            "country", "region", "academie", "departement",
            "arrondissement_departemental", "canton", "commune",
            "arrondissement_communal", "iris", ("geometry", "wkt_geojson"),
            "latlon_pair", "address",
        ],
        [
            "country", "epci", "commune", "arrondissement_communal", "iris",
            ("geometry", "wkt_geojson"), "latlon_pair", "address",
        ],
    ],
    "temporal": [
        ["year", "quarter", "month", "date"],
        ["year", "week", "date"],
    ],
}

LEVELS = {
    "region": {"code": "Code Officiel Région", "nom": "Nom Officiel Région"},
    "academie": {"code": "Code Officiel Académie", "nom": "Nom Officiel Académie"},
    "departement": {"code": "Code Officiel Département", "nom": "Nom Officiel Département"},
    "arrondissement_departemental": {
        "code": "Code Officiel Arrondissement départemental",
        "nom": "Nom Officiel Arrondissement départemental",
    },
    "zone_emploi_2020": {"code": "Code Officiel Zone emploi 2020", "nom": "Nom Officiel Zone emploi 2020"},
    "bassin_vie_2022": {"code": "Code Officiel Bassin vie 2022", "nom": "Nom Officiel Bassin vie 2022"},
    "epci": {"code": "Code Officiel EPCI", "nom": "Nom Officiel EPCI"},
    "ept": {"code": "Code Officiel EPT", "nom": "Nom Officiel EPT"},
    "commune": {"code": "Code Officiel Commune", "nom": "Nom Officiel Commune"},
    "commune_arrondissement_municipal": {
        "code": "Code Officiel Commune / Arrondissement Municipal",
        "nom": "Nom Officiel Commune / Arrondissement Municipal",
    },
    "iris": {"code": "Code Officiel IRIS", "nom": "Nom Officiel IRIS"},
    "grand_quartier": {"code": "Code Grand Quartier", "nom": "Libellé Grand Quartier"},
    "zone_emploi_2010": {"code": "Code Officiel Zone emploi 2010", "nom": "Nom Officiel Zone emploi 2010"},
    "canton": {"code": "Code Officiel Canton", "nom": "Nom Officiel Canton"},
}

hier_level_to_ref_level = {
    "region": "region",
    "academie": "academie",
    "departement": "departement",
    "arrondissement_departemental": "arrondissement_departemental",
    "canton": "canton",
    "epci": "epci",
    "commune": "commune",
    "arrondissement_communal": "commune_arrondissement_municipal",
    "iris": "iris",
}

level_aliases = {
    "country": "country", "france": "country",
    "region": "region", "reg": "region", "rÃ©gion": "region",
    "departement": "departement", "department": "departement",
    "dÃ©partement": "departement", "dep": "departement", "dept": "departement",
    "arr_dep": "arrondissement_departemental",
    "arrondissement_departemental": "arrondissement_departemental",
    "epci": "epci", "academie": "academie", "acadÃ©mie": "academie",
    "canton": "canton", "commune": "commune", "com": "commune",
    "municipality": "commune", "city": "commune",
    "arrondissement_communal": "arrondissement_communal",
    "commune_arrondissement_municipal": "arrondissement_communal",
    "com_arr": "arrondissement_communal",
    "iris": "iris", "geometry": "geometry", "wkt_geojson": "wkt_geojson",
    "latlon_pair": "latlon_pair", "address": "address", "mixed": "mixed",
}

NEEDS = {
    "N1": {
        "themes": ["Educational outcomes", "Household income"],
        "theme_mode": "any",
        "spatial": {"level": "country", "values": ["France"]},
        "temporal": {"level": "year", "periods": [("2023", "2026")]},
    },
    "N2": {
        "themes": ["Housing affordability", "Wage level"],
        "theme_mode": "any",
        "spatial": {"level": "region", "values": ["11", "ÃŽle-de-France", "Île-de-France", "Ile-de-France"]},
        "temporal": {"level": "year", "periods": [("2018", "2020"), ("2022", "2024")]},
    },
}

VIEWS = {
    "V1": {"target_spatial_granularity": "departement", "target_temporal_granularity": "year"},
    "V2": {"target_spatial_granularity": "region", "target_temporal_granularity": "year"},
    "V3": {"target_spatial_granularity": "departement", "target_temporal_granularity": "month"},
}


# ============================================================
# 3. Normalization and hierarchy helpers
# ============================================================

def safe_to_text(value: Any) -> str:
    """Convert arbitrary values to text without failing on bytes."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        for enc in ("utf-8", "cp1252", "latin1"):
            try:
                return value.decode(enc)
            except UnicodeDecodeError:
                continue
        return value.decode("latin1", errors="replace")
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    try:
        return str(value)
    except UnicodeDecodeError:
        return repr(value)


def safe_series_to_text(series: pd.Series) -> pd.Series:
    return series.map(safe_to_text)


def normalize_level(level: Any) -> Optional[str]:
    if level is None:
        return None
    level = str(level).strip().lower()
    return level_aliases.get(level, level)


def normalize_text(value: Any) -> str:
    value = safe_to_text(value).strip().lower()
    replacements = {
        "Ã©": "é",
        "Ã¨": "è",
        "Ãª": "ê",
        "Ã«": "ë",
        "Ã ": "à",
        "Ã¢": "â",
        "Ã®": "î",
        "Ã¯": "ï",
        "ÃŽ": "î",
        "ãž": "î",
        "Ã´": "ô",
        "Ã¶": "ö",
        "Ã¹": "ù",
        "Ã»": "û",
        "Ã¼": "ü",
        "Ã§": "ç",
        "Å“": "oe",
        "œ": "oe",
    }
    for bad, good in replacements.items():
        value = value.replace(bad.lower(), good)
    try:
        value = value.encode("latin1").decode("utf-8")
    except Exception:
        pass
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"[^a-z0-9]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def normalize_col_name(value: Any) -> str:
    """
    Normalize column names for robust matching between metadata and raw files.

    This is intentionally lighter than normalize_text for values: it preserves
    alphanumeric tokens, removes accents/mojibake noise, and treats spaces,
    hyphens and punctuation as underscores.
    """
    text = normalize_text(value)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def normalize_spatial_code(value: Any, level: Any = None) -> Optional[str]:
    """
    Normalize French spatial codes while preserving meaningful leading zeros.

    Examples:
        departement 1  -> 01
        commune 1234   -> 01234
        75.0           -> 75
    """
    value = safe_to_text(value).strip()

    if not value:
        return None

    if value.lower() in {"nan", "none", "null"}:
        return None

    if re.match(r"^\d+\.0$", value):
        value = value[:-2]

    value = re.sub(r"[^0-9A-Za-z]", "", value).upper()

    if not value:
        return None

    level = normalize_level(level) if level is not None else None

    if level in {"commune", "arrondissement_communal", "commune_arrondissement_municipal"}:
        if value.isdigit() and len(value) < 5:
            value = value.zfill(5)

    if level == "departement":
        if value.isdigit() and len(value) == 1:
            value = value.zfill(2)

    return value


def normalize_temporal_level(level: Any) -> Optional[str]:
    if level is None:
        return None
    level = str(level).strip().lower()
    aliases = {
        "annee": "year", "annÃ©e": "year", "yr": "year",
        "mois": "month", "mensuel": "month",
        "jour": "date", "day": "date", "daily": "date",
    }
    return aliases.get(level, level)


def normalize_temporal_cell(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value).strip()
    if isinstance(value, int):
        return str(value)
    text = safe_to_text(value).strip()
    if not text or text.lower() in {"nan", "none", "nat"}:
        return None
    if re.match(r"^\d+\.0$", text):
        return text[:-2]
    return text


def parse_time_value(value: Any, end: bool = False) -> Optional[int]:
    """Convert a temporal value to an integer YYYYMMDD."""
    value = normalize_temporal_cell(value)
    if value is None:
        return None
    text = str(value).strip()

    m = re.match(r"^(\d{4})$", text)
    if m:
        y = int(m.group(1))
        return y * 10000 + (1231 if end else 101)

    m = re.match(r"^(\d{4})(\d{2})$", text)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return y * 10000 + mo * 100 + (31 if end else 1)

    m = re.match(r"^(\d{4})[-/](\d{1,2})$", text)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return y * 10000 + mo * 100 + (31 if end else 1)

    m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return y * 10000 + mo * 100 + d

    m = re.match(r"^(\d{4})(\d{2})(\d{2})$", text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return y * 10000 + mo * 100 + d

    m = re.match(r"^(\d{4})(\d{2})(\d{2})(\d{6})$", text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return y * 10000 + mo * 100 + d

    m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})[ T]\d{1,2}:\d{2}", text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return y * 10000 + mo * 100 + d

    # DD/MM/YYYY or DD-MM-YYYY, common in French data.
    m = re.match(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$", text)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return y * 10000 + mo * 100 + d

    try:
        dt = pd.to_datetime(text, errors="coerce", dayfirst=True)
        if pd.isna(dt):
            return None
        return int(dt.year) * 10000 + int(dt.month) * 100 + int(dt.day)
    except Exception:
        return None


def flatten_hier_level(level: Any) -> List[str]:
    return list(level) if isinstance(level, tuple) else [level]


def temporal_level_relation(source_level: Any, target_level: Any) -> Dict[str, Any]:
    source_level = normalize_temporal_level(source_level)
    target_level = normalize_temporal_level(target_level)
    for path in HIER["temporal"]:
        if source_level in path and target_level in path:
            s, t = path.index(source_level), path.index(target_level)
            if s == t:
                return {"relation": "equal", "distance": 0}
            if s > t:
                return {"relation": "finer", "distance": s - t}
            return {"relation": "coarser", "distance": t - s}
    return {"relation": "unknown", "distance": 999}


def spatial_level_candidates(source_level: Any, target_level: Any) -> List[Dict[str, Any]]:
    source_level = normalize_level(source_level)
    target_level = normalize_level(target_level)
    candidates = []
    for path in HIER["spatial"]:
        source_idx = target_idx = None
        for i, level in enumerate(path):
            values = flatten_hier_level(level)
            if source_level in values:
                source_idx = i
            if target_level in values:
                target_idx = i
        if source_idx is None or target_idx is None:
            continue
        if source_idx == target_idx:
            relation = "equal"
        elif source_idx > target_idx:
            relation = "finer"
        else:
            relation = "coarser"
        candidates.append({
            "source_level": source_level,
            "target_level": target_level,
            "relation": relation,
            "distance": abs(source_idx - target_idx),
        })
    return candidates


def best_spatial_relation(source_level: Any, target_level: Any) -> Dict[str, Any]:
    candidates = spatial_level_candidates(source_level, target_level)
    if not candidates:
        return {"relation": "unknown", "distance": 999}
    priority = {"equal": 0, "finer": 1, "coarser": 2, "unknown": 9}
    return sorted(candidates, key=lambda x: (priority[x["relation"]], x["distance"]))[0]


def spatial_level_relation(source_level: Any, target_level: Any) -> Dict[str, Any]:
    return best_spatial_relation(source_level, target_level)


def ref_level_info(hier_level: Any) -> Optional[Dict[str, str]]:
    ref_level = hier_level_to_ref_level.get(normalize_level(hier_level))
    return LEVELS.get(ref_level)


def ref_usecols() -> List[str]:
    cols = []
    for info in LEVELS.values():
        cols.append(info["code"])
        cols.append(info["nom"])
    return sorted(set(cols))


def _ref_usecols_predicate(expected_cols: List[str]):
    expected_raw = set(expected_cols)
    expected_norm = {normalize_text(c) for c in expected_cols}

    def keep(col: Any) -> bool:
        return col in expected_raw or normalize_text(col) in expected_norm

    return keep


def _resolve_ref_col(columns, expected: Optional[str]) -> Optional[str]:
    if expected is None:
        return None
    if expected in columns:
        return expected
    expected_norm = normalize_text(expected)
    for col in columns:
        if normalize_text(col) == expected_norm:
            return col
    return None


def s3_join(*parts: Any) -> str:
    return "/".join(str(p).strip("/") for p in parts if p)


# ============================================================
# 4. Step 1: dataset-level filtering
# ============================================================

def match_theme(dataset: Dict[str, Any], required_themes: List[str], mode: str = "any") -> bool:
    dataset_themes = dataset.get("themes") or []
    dataset_theme_text = " | ".join(map(str, dataset_themes)).lower()
    checks = [str(required_theme).lower() in dataset_theme_text for required_theme in required_themes]
    return all(checks) if mode == "all" else any(checks)


def temporal_periods(dataset: Dict[str, Any]) -> List[Tuple[int, int]]:
    periods = []
    for scope in dataset.get("temporalScope") or []:
        for period in scope.get("timePeriods") or []:
            start = parse_time_value(period.get("startTime"), end=False)
            end = parse_time_value(period.get("endTime"), end=True)
            if start is not None and end is not None:
                periods.append((start, end))
    return periods


def periods_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start <= b_end and b_start <= a_end


def match_temporal_scope(dataset: Dict[str, Any], required_periods: List[Tuple[str, str]]) -> bool:
    dataset_periods = temporal_periods(dataset)
    if not dataset_periods:
        return False
    for required_start_raw, required_end_raw in required_periods:
        required_start = parse_time_value(required_start_raw, end=False)
        required_end = parse_time_value(required_end_raw, end=True)
        if required_start is None or required_end is None:
            continue
        for dataset_start, dataset_end in dataset_periods:
            if periods_overlap(dataset_start, dataset_end, required_start, required_end):
                return True
    return False


def get_need_covered_codes_from_ref(
    need: Dict[str, Any],
    ref_spatial_complet_bytes: bytes,
    chunksize: int = 200_000,
) -> Dict[str, Any]:
    spatial = need.get("spatial")
    if isinstance(spatial, dict):
        need_level = normalize_level(spatial.get("level"))
        need_values = spatial.get("values") or []
    else:
        need_level = None
        need_values = spatial or []

    empty_covered = {"country_all": False, **{level: set() for level in LEVELS.keys()}}

    if need_level == "country" or any(normalize_text(v) in {"france", "fr"} for v in need_values):
        return {"country_all": True, **{level: set() for level in LEVELS.keys()}}

    if need_level not in LEVELS:
        return empty_covered

    ensure_ref_spatial_loaded(ref_spatial_complet_bytes)

    need_code_col = LEVELS[need_level]["code"]
    need_nom_col = LEVELS[need_level]["nom"]
    need_codes = {normalize_spatial_code(v) for v in need_values if normalize_spatial_code(v)}
    need_names = {normalize_text(v) for v in need_values if normalize_text(v)}

    covered = {"country_all": False, **{level: set() for level in LEVELS.keys()}}
    usecols = ref_usecols()

    for chunk in pd.read_csv(
        io.BytesIO(ref_spatial_complet_bytes),
        dtype=str,
        usecols=_ref_usecols_predicate(usecols),
        chunksize=chunksize,
        low_memory=False,
    ):
        need_code_actual = _resolve_ref_col(chunk.columns, need_code_col)
        need_nom_actual = _resolve_ref_col(chunk.columns, need_nom_col)

        for level, info in LEVELS.items():
            code_col = _resolve_ref_col(chunk.columns, info["code"])
            nom_col = _resolve_ref_col(chunk.columns, info["nom"])
            if code_col in chunk.columns:
                chunk[code_col] = chunk[code_col].map(normalize_spatial_code)
            if nom_col in chunk.columns:
                chunk[f"{nom_col}__norm"] = chunk[nom_col].map(normalize_text)

        mask_code = (
            chunk[need_code_actual].isin(need_codes)
            if need_code_actual in chunk.columns
            else pd.Series(False, index=chunk.index)
        )
        mask_name = (
            chunk[f"{need_nom_actual}__norm"].isin(need_names)
            if need_nom_actual and f"{need_nom_actual}__norm" in chunk.columns
            else pd.Series(False, index=chunk.index)
        )
        matched = chunk[mask_code | mask_name]
        if matched.empty:
            continue
        for level, info in LEVELS.items():
            code_col = _resolve_ref_col(matched.columns, info["code"])
            nom_col = _resolve_ref_col(matched.columns, info["nom"])
            if code_col in matched.columns:
                covered[level].update(matched[code_col].dropna().unique())
            norm_nom_col = f"{nom_col}__norm"
            if nom_col and norm_nom_col in matched.columns:
                covered[level].update(matched[norm_nom_col].dropna().unique())

    return covered


def dataset_scope_code_level_pairs(dataset: Dict[str, Any]) -> List[Tuple[str, str]]:
    pairs = []
    for item in dataset.get("spatialScope") or []:
        level = normalize_level(item.get("spatialScopeLevel"))
        values = item.get("spatialScope") or []
        for value in values:
            code = normalize_spatial_code(value)
            name_norm = normalize_text(value)
            if code:
                pairs.append((level, code))
            if name_norm:
                pairs.append((level, name_norm))
    return pairs


def match_spatial_scope_by_ref_codes(dataset: Dict[str, Any], covered_codes: Dict[str, Any]) -> bool:
    if covered_codes.get("country_all"):
        return bool(dataset.get("spatialScope"))
    for level, value in dataset_scope_code_level_pairs(dataset):
        if level in covered_codes and value in covered_codes[level]:
            return True
    return False


def get_spatial_scope_levels(dataset: Dict[str, Any]) -> List[str]:
    return sorted({item.get("spatialScopeLevel") for item in dataset.get("spatialScope") or [] if item.get("spatialScopeLevel")})


def get_temporal_scope_levels(dataset: Dict[str, Any]) -> List[str]:
    return sorted({item.get("temporalScopeLevel") for item in dataset.get("temporalScope") or [] if item.get("temporalScopeLevel")})


def matched_dataset_themes(dataset: Dict[str, Any], need: Dict[str, Any]) -> List[str]:
    return [theme for theme in dataset.get("themes") or [] if any(required.lower() in theme.lower() for required in need["themes"])]


def spatial_granularity_compatible(dataset: Dict[str, Any], need: Dict[str, Any]) -> bool:
    dataset_level = normalize_level(dataset.get("spatialGranularity"))
    need_level = normalize_level(need.get("spatial", {}).get("level"))
    return best_spatial_relation(dataset_level, need_level)["relation"] in {"equal", "finer"}


def temporal_granularity_compatible(dataset: Dict[str, Any], need: Dict[str, Any]) -> bool:
    dataset_level = normalize_temporal_level(dataset.get("temporalGranularity"))
    need_level = normalize_temporal_level(need.get("temporal", {}).get("level"))
    return temporal_level_relation(dataset_level, need_level)["relation"] in {"equal", "finer"}


def temporal_scope_level_matches(dataset: Dict[str, Any], need: Dict[str, Any]) -> bool:
    need_level = normalize_temporal_level(need.get("temporal", {}).get("level"))
    dataset_levels = {
        normalize_temporal_level(scope.get("temporalScopeLevel"))
        for scope in dataset.get("temporalScope") or []
        if scope.get("temporalScopeLevel")
    }
    if not dataset_levels:
        return False
    for dataset_level in dataset_levels:
        if temporal_level_relation(dataset_level, need_level)["relation"] in {"equal", "finer"}:
            return True
    return False


def match_temporal_need(dataset: Dict[str, Any], need: Dict[str, Any]) -> bool:
    return temporal_scope_level_matches(dataset, need) and match_temporal_scope(dataset, need["temporal"]["periods"])


def progressive_filter_datasets_ref_spatial(
    need: Dict[str, Any],
    datasets: List[Dict[str, Any]],
    ref_spatial_complet_bytes: bytes,
) -> Dict[str, List[Dict[str, Any]]]:
    initial_datasets = datasets
    after_theme = [d for d in initial_datasets if match_theme(d, need["themes"], need.get("theme_mode", "any"))]
    after_granularity = [d for d in after_theme if spatial_granularity_compatible(d, need) and temporal_granularity_compatible(d, need)]
    after_temporal = [d for d in after_granularity if match_temporal_need(d, need)]
    covered_codes = get_need_covered_codes_from_ref(need, ref_spatial_complet_bytes)
    after_spatial = [d for d in after_temporal if match_spatial_scope_by_ref_codes(d, covered_codes)]
    return {
        "Initial": initial_datasets,
        "after_theme": after_theme,
        "after_granularity": after_granularity,
        "after_temporal": after_temporal,
        "after_ref_spatial": after_spatial,
    }


def run_step1_filtering(
    datasets: List[Dict[str, Any]],
    needs: Dict[str, Dict[str, Any]] = NEEDS,
    ref_spatial_complet_bytes: Optional[bytes] = None,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], pd.DataFrame, float]:
    """Run Step 1 without reading or mutating module-level state."""
    if ref_spatial_complet_bytes is None:
        raise ValueError("ref_spatial_complet_bytes is required.")

    t0 = time.perf_counter()
    progressive_results_ref_spatial = {}
    timing_by_need = {}

    for need_id, need in needs.items():
        need_t0 = time.perf_counter()
        progressive_results_ref_spatial[need_id] = progressive_filter_datasets_ref_spatial(
            need,
            datasets,
            ref_spatial_complet_bytes,
        )
        timing_by_need[need_id] = time.perf_counter() - need_t0

    filtering_counts_ref_spatial = pd.DataFrame([
        {
            "need_id": need_id,
            "Initial": len(result["Initial"]),
            "after theme filtering": len(result["after_theme"]),
            "after granularity filtering": len(result["after_granularity"]),
            "after temporal filtering": len(result["after_temporal"]),
            "after ref spatial filtering": len(result["after_ref_spatial"]),
            "step1_filtering_time_sec": timing_by_need.get(need_id),
            "step1_filtering_time_min": (
                timing_by_need.get(need_id) / 60
                if timing_by_need.get(need_id) is not None
                else None
            ),
        }
        for need_id, result in progressive_results_ref_spatial.items()
    ])
    elapsed = time.perf_counter() - t0
    return progressive_results_ref_spatial, filtering_counts_ref_spatial, elapsed


# ============================================================
# 5. Step 2: subset extraction
# ============================================================

def minio_object_exists(s3_client, object_key: str, bucket_name: str = DEFAULT_BUCKET_NAME) -> bool:
    try:
        s3_client.head_object(Bucket=bucket_name, Key=object_key)
        return True
    except Exception as e:
        code = getattr(e, "response", {}).get("Error", {}).get("Code")
        return False if code in ("404", "NoSuchKey", "NotFound") else False


def metadata_path_for_dataset(
    dataset: Dict[str, Any],
    s3_client,
    metadata_dir: str = metadata_raw_dir,
    bucket_name: str = DEFAULT_BUCKET_NAME,
) -> Optional[str]:
    metadata_name = PurePosixPath(dataset.get("metadataPath", "")).name
    if metadata_name:
        candidate = s3_join(metadata_dir, metadata_name)
        if minio_object_exists(s3_client, candidate, bucket_name):
            return candidate
    title = dataset.get("title")
    if title:
        candidate = s3_join(metadata_dir, f"{title}.metadata.json")
        if minio_object_exists(s3_client, candidate, bucket_name):
            return candidate
    return None


def find_object_by_filename(
    s3_client,
    prefix: str,
    filename: str,
    bucket_name: str = DEFAULT_BUCKET_NAME,
) -> Optional[str]:
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix.rstrip("/") + "/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.rstrip("/").split("/")[-1] == filename:
                return key
    return None


def raw_path_for_dataset(
    dataset: Dict[str, Any],
    s3_client,
    raw_dir: str = raw_dataset_dir,
    bucket_name: str = DEFAULT_BUCKET_NAME,
) -> Optional[str]:
    title = dataset.get("title")
    if not title:
        return None
    direct = s3_join(raw_dir, title)
    if minio_object_exists(s3_client, direct, bucket_name):
        return direct
    return find_object_by_filename(s3_client, raw_dir, title, bucket_name)


def load_metadata(
    dataset: Dict[str, Any],
    s3_client,
    metadata_dir: str = metadata_raw_dir,
    bucket_name: str = DEFAULT_BUCKET_NAME,
) -> Optional[Dict[str, Any]]:
    metadata_key = metadata_path_for_dataset(dataset, s3_client, metadata_dir, bucket_name)
    if metadata_key is None:
        return None
    return json.loads(minio_bytes(s3_client, metadata_key, bucket_name=bucket_name).decode("utf-8"))


def _extension(path: str) -> str:
    name = str(path).split("?")[0].lower()
    return PurePosixPath(name).suffix.lower().lstrip(".")


def read_raw_dataset(
    s3_client,
    path: str,
    bucket_name: str = DEFAULT_BUCKET_NAME,
    nrows: Optional[int] = None,
    usecols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Read a raw dataset from MinIO/S3 without relying on external notebook globals."""
    raw = minio_bytes(s3_client, path, bucket_name=bucket_name, allow_empty=True)
    ext = _extension(path)
    usecols_arg = (lambda c: c in usecols) if usecols is not None else None

    if ext in {"csv", "txt"}:
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
            for sep in (",", ";", "\t", "|"):
                try:
                    return pd.read_csv(io.BytesIO(raw), sep=sep, encoding=enc, dtype=str, nrows=nrows, usecols=usecols_arg, low_memory=False)
                except Exception:
                    continue
        return pd.read_csv(io.BytesIO(raw), dtype=str, nrows=nrows, usecols=usecols_arg, low_memory=False, encoding_errors="replace")

    if ext in {"xlsx", "xls"}:
        return pd.read_excel(io.BytesIO(raw), nrows=nrows, usecols=usecols)

    if ext == "json":
        try:
            df = pd.read_json(io.BytesIO(raw))
        except Exception:
            data = json.loads(raw.decode("utf-8", errors="replace"))
            df = pd.json_normalize(data)
        if nrows is not None:
            df = df.head(nrows)
        if usecols is not None:
            df = df[[c for c in usecols if c in df.columns]]
        return df

    if ext == "geojson":
        if gpd is not None:
            df = pd.DataFrame(gpd.read_file(io.BytesIO(raw)))
        else:
            data = json.loads(raw.decode("utf-8", errors="replace"))
            df = pd.json_normalize(data.get("features", data))
        if nrows is not None:
            df = df.head(nrows)
        if usecols is not None:
            df = df[[c for c in usecols if c in df.columns]]
        return df

    if ext == "parquet":
        df = pd.read_parquet(io.BytesIO(raw), columns=usecols)
        if nrows is not None:
            df = df.head(nrows)
        return df

    if ext == "zip":
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "archive.zip"
            zip_path.write_bytes(raw)
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
                for name in names:
                    if name.lower().endswith((".csv", ".txt")):
                        with zf.open(name) as f:
                            file_bytes = f.read()
                        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
                            for sep in (",", ";", "\t", "|"):
                                try:
                                    return pd.read_csv(io.BytesIO(file_bytes), sep=sep, encoding=enc, dtype=str, nrows=nrows, usecols=usecols_arg, low_memory=False)
                                except Exception:
                                    continue
                shp_files = [n for n in names if n.lower().endswith(".shp")]
                if shp_files and gpd is not None:
                    zf.extractall(tmpdir)
                    df = pd.DataFrame(gpd.read_file(Path(tmpdir) / shp_files[0]))
                    if nrows is not None:
                        df = df.head(nrows)
                    if usecols is not None:
                        df = df[[c for c in usecols if c in df.columns]]
                    return df
        return pd.DataFrame()

    try:
        return pd.read_csv(io.BytesIO(raw), dtype=str, nrows=nrows, usecols=usecols_arg, low_memory=False)
    except Exception:
        return pd.DataFrame()


def clean_minio_object_key(path: str, bucket_name: str = DEFAULT_BUCKET_NAME) -> str:
    """
    Convert different stored path formats into a MinIO object key.
    """
    if path is None:
        return None

    key = str(path).strip()

    if key.startswith("s3://"):
        key = key.replace("s3://", "", 1)
        parts = key.split("/", 1)
        if len(parts) == 2:
            maybe_bucket, rest = parts
            key = rest

    key = key.lstrip("/")

    prefix = bucket_name.strip("/") + "/"
    if key.startswith(prefix):
        key = key[len(prefix):]

    return key


def _extension_from_path(path: str) -> str:
    if path is None:
        return ""

    path = str(path).split("?")[0].split("#")[0]
    return os.path.splitext(path)[1].lower().lstrip(".")


def _read_minio_object_bytes(
    s3_client,
    path: str,
    bucket_name: str = DEFAULT_BUCKET_NAME,
) -> bytes:
    object_key = clean_minio_object_key(path, bucket_name=bucket_name)

    obj = s3_client.get_object(
        Bucket=bucket_name,
        Key=object_key,
    )

    return obj["Body"].read()


def _resolve_required_columns_against_header(
    actual_cols: List[str],
    required_cols: Optional[List[str]],
) -> Optional[List[str]]:
    """
    Resolve required columns against actual raw-file columns.

    Uses exact matching first, then normalized matching.
    """
    if required_cols is None:
        return None

    required_cols = [c for c in required_cols if c is not None]

    if not required_cols:
        return None

    actual_cols = list(actual_cols)
    actual_set = set(actual_cols)

    resolved = []

    for c in required_cols:
        if c in actual_set:
            resolved.append(c)

    missing_after_exact = [
        c for c in required_cols
        if c not in resolved
    ]

    if missing_after_exact:
        actual_by_norm = {
            normalize_col_name(c): c
            for c in actual_cols
        }

        for c in missing_after_exact:
            norm = normalize_col_name(c)
            if norm in actual_by_norm:
                resolved.append(actual_by_norm[norm])

    resolved = list(dict.fromkeys(resolved))

    if not resolved:
        return []

    return resolved


def read_raw_dataset_for_columns(
    s3_client,
    path: str,
    required_cols: List[str],
    nrows: Optional[int] = None,
    bucket_name: str = DEFAULT_BUCKET_NAME,
) -> pd.DataFrame:
    """
    Read a raw dataset from MinIO/S3 and keep only the required columns
    that actually exist in the raw file.

    Important:
    - Missing requested columns do not make the whole dataset fail.
    - This is necessary because some metadata parameters, such as "country",
      may be conceptual or derived levels and may not physically exist as
      columns in every raw file.
    """
    object_key = clean_minio_object_key(path, bucket_name=bucket_name)
    ext = _extension_from_path(object_key)

    try:
        raw = _read_minio_object_bytes(
            s3_client=s3_client,
            path=object_key,
            bucket_name=bucket_name,
        )
    except Exception as exc:
        print(
            "[Warning] Could not read raw dataset from MinIO.\n"
            f"Bucket: {bucket_name}\n"
            f"Key: {object_key}\n"
            f"Error: {exc}"
        )
        return pd.DataFrame()

    if not raw:
        print(
            "[Warning] Empty raw object from MinIO.\n"
            f"Bucket: {bucket_name}\n"
            f"Key: {object_key}"
        )
        return pd.DataFrame()

    required_cols = [
        c for c in (required_cols or [])
        if c is not None
    ]

    def resolve_existing_columns(actual_cols, required_cols):
        """
        Resolve requested columns against actual columns.
        Exact match first, then normalized match.
        """
        if not required_cols:
            return None, []

        actual_cols = list(actual_cols)
        actual_set = set(actual_cols)

        resolved = []
        missing = []

        actual_by_norm = {
            normalize_col_name(c): c
            for c in actual_cols
        }

        for c in required_cols:
            if c in actual_set:
                resolved.append(c)
            else:
                norm = normalize_col_name(c)
                if norm in actual_by_norm:
                    resolved.append(actual_by_norm[norm])
                else:
                    missing.append(c)

        resolved = list(dict.fromkeys(resolved))
        missing = list(dict.fromkeys(missing))

        return resolved, missing

    if ext in {"csv", "txt"}:
        parse_attempt_errors = []

        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
            for sep in (";", ",", "\t", "|"):
                try:
                    df_head = pd.read_csv(
                        io.BytesIO(raw),
                        sep=sep,
                        encoding=enc,
                        dtype=str,
                        nrows=0,
                        low_memory=False,
                    )

                    actual_cols = list(df_head.columns)

                    # Avoid accepting a wrong separator that creates one giant column.
                    if len(actual_cols) <= 1 and required_cols:
                        continue

                    existing_cols, missing_cols = resolve_existing_columns(
                        actual_cols=actual_cols,
                        required_cols=required_cols,
                    )

                    # If required_cols was provided but none exists, this separator
                    # is probably wrong, so try another parser configuration.
                    if required_cols and not existing_cols:
                        parse_attempt_errors.append(
                            f"enc={enc}, sep={repr(sep)}: no requested columns matched"
                        )
                        continue

                    df = pd.read_csv(
                        io.BytesIO(raw),
                        sep=sep,
                        encoding=enc,
                        dtype=str,
                        nrows=nrows,
                        usecols=existing_cols if existing_cols else None,
                        low_memory=False,
                    )

                    if missing_cols:
                        print(
                            "[Warning] Some required columns are not present in raw dataset.\n"
                            f"Path: {path}\n"
                            f"Missing columns: {missing_cols}\n"
                            f"Available columns sample: {actual_cols[:30]}"
                        )

                    return df

                except Exception as exc:
                    parse_attempt_errors.append(
                        f"enc={enc}, sep={repr(sep)}: {exc}"
                    )
                    continue

        print(
            "[Warning] Could not parse raw CSV/TXT dataset.\n"
            f"Path: {path}\n"
            f"Object key: {object_key}\n"
            f"Required columns: {required_cols}\n"
            f"Last parse attempts: {parse_attempt_errors[-5:]}"
        )
        return pd.DataFrame()

    if ext in {"xlsx", "xls"}:
        try:
            df_head = pd.read_excel(
                io.BytesIO(raw),
                dtype=str,
                nrows=0,
            )

            actual_cols = list(df_head.columns)

            existing_cols, missing_cols = resolve_existing_columns(
                actual_cols=actual_cols,
                required_cols=required_cols,
            )

            if required_cols and not existing_cols:
                print(
                    "[Warning] No required columns found in Excel dataset.\n"
                    f"Path: {path}\n"
                    f"Required columns: {required_cols}\n"
                    f"Available columns sample: {actual_cols[:30]}"
                )
                return pd.DataFrame()

            df = pd.read_excel(
                io.BytesIO(raw),
                dtype=str,
                nrows=nrows,
                usecols=existing_cols if existing_cols else None,
            )

            if missing_cols:
                print(
                    "[Warning] Some required columns are not present in Excel dataset.\n"
                    f"Path: {path}\n"
                    f"Missing columns: {missing_cols}"
                )

            return df

        except Exception as exc:
            print(
                "[Warning] Could not parse Excel dataset.\n"
                f"Path: {path}\n"
                f"Error: {exc}"
            )
            return pd.DataFrame()

    if ext == "parquet":
        try:
            df = pd.read_parquet(io.BytesIO(raw))

            existing_cols, missing_cols = resolve_existing_columns(
                actual_cols=list(df.columns),
                required_cols=required_cols,
            )

            if required_cols and not existing_cols:
                print(
                    "[Warning] No required columns found in Parquet dataset.\n"
                    f"Path: {path}\n"
                    f"Required columns: {required_cols}\n"
                    f"Available columns sample: {list(df.columns)[:30]}"
                )
                return pd.DataFrame()

            if existing_cols:
                df = df[existing_cols]

            if nrows is not None:
                df = df.head(nrows)

            if missing_cols:
                print(
                    "[Warning] Some required columns are not present in Parquet dataset.\n"
                    f"Path: {path}\n"
                    f"Missing columns: {missing_cols}"
                )

            return df.astype(str)

        except Exception as exc:
            print(
                "[Warning] Could not parse Parquet dataset.\n"
                f"Path: {path}\n"
                f"Error: {exc}"
            )
            return pd.DataFrame()

    print(
        "[Warning] Unsupported raw dataset format.\n"
        f"Path: {path}\n"
        f"Extension: {ext}"
    )
    return pd.DataFrame()


def _raw_dataframe_cache_key(
    path: str,
    required_cols: Optional[List[str]],
    nrows: Optional[int],
    bucket_name: str,
) -> Tuple[Any, ...]:
    object_key = clean_minio_object_key(path, bucket_name=bucket_name)
    cols_key = tuple(sorted(str(c) for c in (required_cols or []) if c is not None))
    return (bucket_name, object_key, cols_key, nrows)


def read_raw_dataset_for_columns_cached(
    s3_client,
    path: str,
    required_cols: List[str],
    nrows: Optional[int] = None,
    bucket_name: str = DEFAULT_BUCKET_NAME,
) -> pd.DataFrame:
    """
    Cached wrapper around read_raw_dataset_for_columns.

    Step 2 often reads the same raw file several times for different temporal
    parameters. In practice the required column set is usually identical, so
    this avoids repeated MinIO downloads and CSV parsing.
    """
    key = _raw_dataframe_cache_key(path, required_cols, nrows, bucket_name)
    cached = _RAW_DATAFRAME_CACHE.get(key)
    if cached is not None:
        return cached.copy()

    df = read_raw_dataset_for_columns(
        s3_client=s3_client,
        path=path,
        required_cols=required_cols,
        nrows=nrows,
        bucket_name=bucket_name,
    )
    _RAW_DATAFRAME_CACHE[key] = df.copy()
    return df.copy()


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def metadata_attributes(metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    return metadata.get("attributes") or []


def attribute_names(attr: Dict[str, Any]) -> List[str]:
    return [str(x) for x in ensure_list(attr.get("dataName")) if x is not None and str(x).strip()]


def is_existing_indicator(attr: Dict[str, Any]) -> bool:
    return isinstance(attr, dict) and all(k in attr for k in ["dataName", "dataDescription", "dataType", "indicatorType", "theme"])


def is_complementary_information(attr: Dict[str, Any]) -> bool:
    return isinstance(attr, dict) and all(k in attr for k in ["dataName", "dataDescription", "dataType", "granularity", "theme"]) and "indicatorType" not in attr


def is_spatial_parameter(attr: Dict[str, Any]) -> bool:
    return isinstance(attr, dict) and bool(attr.get("spatialLevel"))


def is_temporal_parameter(attr: Dict[str, Any]) -> bool:
    return isinstance(attr, dict) and bool(attr.get("temporalLevel"))


def attribute_theme_text(attr: Dict[str, Any]) -> str:
    theme = attr.get("theme")
    if isinstance(theme, dict):
        return " | ".join([str(theme.get("themeName") or ""), str(theme.get("themeDescription") or "")])
    if theme is None:
        return ""
    return str(theme)


def attribute_matches_need_theme(attr: Dict[str, Any], need: Dict[str, Any]) -> bool:
    theme_text = attribute_theme_text(attr).lower()
    return any(required_theme.lower() in theme_text for required_theme in need["themes"])


def select_need_relevant_attributes(metadata: Dict[str, Any], need: Dict[str, Any]) -> Dict[str, Any]:
    existing_indicators, complementary_information, spatial_parameters, temporal_parameters = [], [], [], []
    for attr in metadata_attributes(metadata):
        if is_existing_indicator(attr) and attribute_matches_need_theme(attr, need):
            existing_indicators.append(attr)
        elif is_complementary_information(attr) and attribute_matches_need_theme(attr, need):
            complementary_information.append(attr)
        elif is_spatial_parameter(attr):
            spatial_parameters.append(attr)
        elif is_temporal_parameter(attr):
            temporal_parameters.append(attr)
    selected_attrs = existing_indicators + complementary_information + spatial_parameters + temporal_parameters
    selected_cols = sorted({col for attr in selected_attrs for col in attribute_names(attr)})
    return {
        "existing_indicators": existing_indicators,
        "complementary_information": complementary_information,
        "spatial_parameters": spatial_parameters,
        "temporal_parameters": temporal_parameters,
        "selected_attributes": selected_attrs,
        "selected_columns": selected_cols,
    }


def parameter_descriptors_for_step3(
    params: List[Dict[str, Any]],
    dimension: str,
) -> List[Dict[str, Any]]:
    """
    Convert metadata parameter attributes into explicit column-level
    descriptors used by Step 3. Mixed spatial parameters keep their per-value
    level mapping so filtering and view construction can choose rows by level.
    """
    descriptors = []

    for attr in params or []:
        if dimension == "spatial":
            level = normalize_level(attr.get("spatialLevel"))
        elif dimension == "temporal":
            level = normalize_temporal_level(attr.get("temporalLevel"))
        else:
            level = None

        if level is None:
            continue

        for col in attribute_names(attr):
            if col is None:
                continue

            item = {
                "column": col,
                "level": level,
            }
            if dimension == "spatial" and level == "mixed":
                item["mixed_levels"] = [
                    normalize_level(x)
                    for x in (attr.get("mixed_levels") or [])
                    if normalize_level(x)
                ]
                item["values_by_level"] = attr.get("values_by_level") or {}
                item["value_level_map"] = attr.get("value_level_map") or {}
            descriptors.append(item)

    # Remove duplicates while preserving order.
    unique = []
    seen = set()

    for item in descriptors:
        key = (
            item["column"],
            item["level"],
            tuple(item.get("mixed_levels") or []),
        )
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique


def is_code_like_column_name(col: Any) -> bool:
    col = str(col).lower()
    name_markers = ["lib", "nom", "name", "label", "intitule", "libelle", "libellÃ©"]
    return not any(marker in col for marker in name_markers)


def _mixed_levels_from_attr(attr: Dict[str, Any]) -> List[str]:
    return list(dict.fromkeys(
        normalize_level(x)
        for x in (attr.get("mixed_levels") or [])
        if normalize_level(x)
    ))


def _compatible_mixed_levels(mixed_levels: List[str], target_level: Any) -> List[Dict[str, Any]]:
    target_level = normalize_level(target_level)
    out = []
    for level in mixed_levels:
        relation = best_spatial_relation(level, target_level)
        if relation["relation"] in {"equal", "finer"}:
            out.append({
                "level": level,
                "relation": relation["relation"],
                "distance": relation["distance"],
            })
    return out


def select_best_spatial_parameter(metadata: Dict[str, Any], need: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    target_level = normalize_level(need.get("spatial", {}).get("level"))
    spatial_params = [attr for attr in metadata_attributes(metadata) if is_spatial_parameter(attr)]
    scored = []
    for attr in spatial_params:
        source_level = normalize_level(attr.get("spatialLevel"))
        if source_level == "mixed":
            compatible = _compatible_mixed_levels(_mixed_levels_from_attr(attr), target_level)
            if not compatible:
                continue
            best_compatible = sorted(
                compatible,
                key=lambda x: ({"equal": 0, "finer": 1}[x["relation"]], x["distance"]),
            )[0]
            relation = {"relation": best_compatible["relation"], "distance": best_compatible["distance"]}
        else:
            relation = best_spatial_relation(source_level, target_level)
            if relation["relation"] not in {"equal", "finer"}:
                continue
            compatible = [{"level": source_level, **relation}]

        names = attribute_names(attr)
        first_name = names[0] if names else ""
        code_priority = 0 if is_code_like_column_name(first_name) else 1
        relation_priority = {"equal": 0, "finer": 1}[relation["relation"]]
        scored.append({
            "attr": attr,
            "source_level": source_level,
            "mixed_compatible_levels": compatible,
            "relation": relation["relation"],
            "distance": relation["distance"],
            "code_priority": code_priority,
            "score": (relation_priority, relation["distance"], code_priority),
        })
    if not scored:
        return None, None
    best = sorted(scored, key=lambda x: x["score"])[0]
    return best["attr"], best


def select_best_temporal_parameters(metadata: Dict[str, Any], need: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    target_level = normalize_temporal_level(need.get("temporal", {}).get("level"))
    temporal_params = [attr for attr in metadata_attributes(metadata) if is_temporal_parameter(attr)]
    scored = []
    for attr in temporal_params:
        source_level = normalize_temporal_level(attr.get("temporalLevel"))
        relation = temporal_level_relation(source_level, target_level)
        if relation["relation"] not in {"equal", "finer"}:
            continue
        relation_priority = {"equal": 0, "finer": 1}[relation["relation"]]
        scored.append({
            "attr": attr,
            "source_level": source_level,
            "relation": relation["relation"],
            "distance": relation["distance"],
            "score": (relation_priority, relation["distance"]),
        })
    if not scored:
        return [], []
    best_score = min(item["score"] for item in scored)
    best_items = [item for item in scored if item["score"] == best_score]
    selected_level = best_items[0]["source_level"]
    best_items = [item for item in best_items if item["source_level"] == selected_level]
    return [item["attr"] for item in best_items], best_items


def get_need_allowed_values_for_level(
    need: Dict[str, Any],
    target_level: Any,
    ref_spatial_complet_bytes: bytes,
    chunksize: int = 200_000,
) -> Dict[str, Any]:
    spatial = need.get("spatial")
    if isinstance(spatial, dict):
        need_level = normalize_level(spatial.get("level"))
        need_values = spatial.get("values") or []
    else:
        need_level = None
        need_values = spatial or []
    target_level = normalize_level(target_level)

    cache_key = (
        id(ref_spatial_complet_bytes),
        need_level,
        tuple(sorted(str(v) for v in need_values)),
        target_level,
    )
    cached = _NEED_ALLOWED_VALUES_CACHE.get(cache_key)
    if cached is not None:
        return {
            "country_all": cached.get("country_all", False),
            "codes": set(cached.get("codes", set())),
            "names_norm": set(cached.get("names_norm", set())),
        }

    if need_level == "country" or any(normalize_text(v) in {"france", "fr"} for v in need_values):
        out = {"country_all": True, "codes": set(), "names_norm": set()}
        _NEED_ALLOWED_VALUES_CACHE[cache_key] = {
            "country_all": out["country_all"],
            "codes": set(out["codes"]),
            "names_norm": set(out["names_norm"]),
        }
        return out

    need_info = ref_level_info(need_level)
    target_info = ref_level_info(target_level)
    if need_info is None or target_info is None:
        out = {"country_all": False, "codes": set(), "names_norm": set()}
        _NEED_ALLOWED_VALUES_CACHE[cache_key] = {
            "country_all": out["country_all"],
            "codes": set(out["codes"]),
            "names_norm": set(out["names_norm"]),
        }
        return out

    ensure_ref_spatial_loaded(ref_spatial_complet_bytes)

    need_code_col, need_nom_col = need_info["code"], need_info["nom"]
    target_code_col, target_nom_col = target_info["code"], target_info["nom"]
    need_codes = {normalize_spatial_code(v) for v in need_values if normalize_spatial_code(v)}
    need_names = {normalize_text(v) for v in need_values if normalize_text(v)}
    usecols = sorted(set([need_code_col, need_nom_col, target_code_col, target_nom_col]))
    allowed_codes, allowed_names_norm = set(), set()

    for chunk in pd.read_csv(io.BytesIO(ref_spatial_complet_bytes), dtype=str, usecols=_ref_usecols_predicate(usecols), chunksize=chunksize, low_memory=False):
        need_code_actual = _resolve_ref_col(chunk.columns, need_code_col)
        need_nom_actual = _resolve_ref_col(chunk.columns, need_nom_col)
        target_code_actual = _resolve_ref_col(chunk.columns, target_code_col)
        target_nom_actual = _resolve_ref_col(chunk.columns, target_nom_col)

        if need_code_actual in chunk.columns:
            chunk[need_code_actual] = chunk[need_code_actual].map(normalize_spatial_code)
        if target_code_actual in chunk.columns:
            chunk[target_code_actual] = chunk[target_code_actual].map(normalize_spatial_code)
        if need_nom_actual in chunk.columns:
            chunk[f"{need_nom_actual}__norm"] = chunk[need_nom_actual].map(normalize_text)
        if target_nom_actual in chunk.columns:
            chunk[f"{target_nom_actual}__norm"] = chunk[target_nom_actual].map(normalize_text)

        mask_code = (
            chunk[need_code_actual].isin(need_codes)
            if need_code_actual in chunk.columns
            else pd.Series(False, index=chunk.index)
        )
        mask_name = (
            chunk[f"{need_nom_actual}__norm"].isin(need_names)
            if need_nom_actual and f"{need_nom_actual}__norm" in chunk.columns
            else pd.Series(False, index=chunk.index)
        )
        matched = chunk[mask_code | mask_name]
        if matched.empty:
            continue
        if target_code_actual in matched.columns:
            allowed_codes.update(matched[target_code_actual].dropna().map(normalize_spatial_code).dropna().unique())
        if target_nom_actual and f"{target_nom_actual}__norm" in matched.columns:
            allowed_names_norm.update(matched[f"{target_nom_actual}__norm"].dropna().unique())

    out = {"country_all": False, "codes": allowed_codes, "names_norm": allowed_names_norm}
    _NEED_ALLOWED_VALUES_CACHE[cache_key] = {
        "country_all": out["country_all"],
        "codes": set(out["codes"]),
        "names_norm": set(out["names_norm"]),
    }
    return out


def filter_by_spatial_need_using_metadata_param(
    df: pd.DataFrame,
    spatial_param: Dict[str, Any],
    need: Dict[str, Any],
    ref_spatial_complet_bytes: bytes,
) -> pd.DataFrame:
    if spatial_param is None:
        return df.iloc[0:0].copy()
    spatial_names = attribute_names(spatial_param)
    if not spatial_names:
        return df.iloc[0:0].copy()
    spatial_col = spatial_names[0]
    if spatial_col not in df.columns:
        return df.iloc[0:0].copy()
    source_level = normalize_level(spatial_param.get("spatialLevel"))
    values_code = safe_series_to_text(df[spatial_col]).map(normalize_spatial_code)
    values_name = safe_series_to_text(df[spatial_col]).map(normalize_text)

    if source_level == "mixed":
        mixed_levels = _mixed_levels_from_attr(spatial_param)
        values_by_level = spatial_param.get("values_by_level") or {}
        keep = pd.Series(False, index=df.index)
        for level in mixed_levels:
            allowed = get_need_allowed_values_for_level(need, level, ref_spatial_complet_bytes)
            if allowed.get("country_all"):
                level_values = {normalize_text(v) for v in values_by_level.get(level, []) if normalize_text(v)}
                if level_values:
                    keep = keep | values_name.isin(level_values)
                else:
                    keep = keep | values_name.notna()
                continue
            level_values = {normalize_text(v) for v in values_by_level.get(level, []) if normalize_text(v)}
            level_mask = values_name.isin(level_values) if level_values else pd.Series(True, index=df.index)
            keep = keep | (level_mask & (values_code.isin(allowed["codes"]) | values_name.isin(allowed["names_norm"])))
        return df[keep].copy()

    allowed = get_need_allowed_values_for_level(need, source_level, ref_spatial_complet_bytes)
    if allowed.get("country_all"):
        return df.copy()
    mask = values_code.isin(allowed["codes"]) | values_name.isin(allowed["names_norm"])
    return df[mask].copy()


def filter_by_temporal_need(df: pd.DataFrame, temporal_col: str, periods: List[Tuple[str, str]]) -> pd.DataFrame:
    if temporal_col is None or temporal_col not in df.columns:
        return df.iloc[0:0].copy()

    normalized_values = df[temporal_col].map(normalize_temporal_cell)

    unique_values = [v for v in normalized_values.dropna().unique() if v is not None]
    start_lookup = {v: parse_time_value(v, end=False) for v in unique_values}
    end_lookup = {v: parse_time_value(v, end=True) for v in unique_values}

    parsed_start = normalized_values.map(start_lookup)
    parsed_end = normalized_values.map(end_lookup)

    keep = pd.Series(False, index=df.index)
    for start_raw, end_raw in periods:
        start = parse_time_value(normalize_temporal_cell(start_raw), end=False)
        end = parse_time_value(normalize_temporal_cell(end_raw), end=True)
        if start is None or end is None:
            continue
        keep = keep | ((parsed_start <= end) & (start <= parsed_end)).fillna(False)
    return df[keep].copy()


def construct_extracted_subset_for_temporal_param(
    dataset: Dict[str, Any],
    need_id: str,
    metadata: Dict[str, Any],
    raw_path: str,
    selected_info: Dict[str, Any],
    spatial_param: Dict[str, Any],
    spatial_selection_info: Dict[str, Any],
    temporal_param: Dict[str, Any],
    temporal_selection_info: Dict[str, Any],
    needs: Dict[str, Dict[str, Any]],
    s3_client,
    ref_spatial_complet_bytes: bytes,
    nrows: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    need = needs[need_id]

    selected_attribute_cols = selected_info["selected_columns"]

    existing_indicators = selected_info["existing_indicators"]
    complementary_information = selected_info["complementary_information"]

    spatial_col = attribute_names(spatial_param)[0] if spatial_param else None
    temporal_col = attribute_names(temporal_param)[0] if temporal_param else None

    subset_id = f"{need_id}::{dataset.get('title')}::{temporal_col}"

    # ------------------------------------------------------------
    # Store all spatial and temporal parameters with their own levels.
    # These descriptors are required by Step 3 to choose a parameter
    # according to the requested analytical view.
    # ------------------------------------------------------------
    spatial_parameters_for_step3 = parameter_descriptors_for_step3(
        selected_info["spatial_parameters"],
        dimension="spatial",
    )

    temporal_parameters_for_step3 = parameter_descriptors_for_step3(
        selected_info["temporal_parameters"],
        dimension="temporal",
    )

    all_spatial_param_cols = [
        item["column"]
        for item in spatial_parameters_for_step3
        if item.get("column")
    ]

    all_temporal_param_cols = [
        item["column"]
        for item in temporal_parameters_for_step3
        if item.get("column")
    ]

    # Read all columns needed for:
    #   - indicators and complementary information;
    #   - all spatial parameters;
    #   - all temporal parameters;
    #   - the Step 2 selected spatial / temporal columns.
    required_cols = sorted(set(
        selected_attribute_cols
        + all_spatial_param_cols
        + all_temporal_param_cols
        + ([spatial_col] if spatial_col else [])
        + ([temporal_col] if temporal_col else [])
    ))

    df = read_raw_dataset_for_columns_cached(
        s3_client,
        raw_path,
        required_cols,
        nrows=nrows,
    )

    rows_before = len(df)

    df = filter_by_spatial_need_using_metadata_param(
        df,
        spatial_param,
        need,
        ref_spatial_complet_bytes,
    )

    df = filter_by_temporal_need(
        df,
        temporal_col,
        need["temporal"]["periods"],
    )

    e = {
        "subset_id": subset_id,
        "need_id": need_id,
        "dataset_id": dataset.get("id"),
        "title": dataset.get("title"),

        "selected_attribute_columns": selected_attribute_cols,

        "existing_indicator_columns": sorted({
            col
            for attr in existing_indicators
            for col in attribute_names(attr)
        }),

        "complementary_information_columns": sorted({
            col
            for attr in complementary_information
            for col in attribute_names(attr)
        }),

        # Old format: kept for compatibility.
        "spatial_parameter_columns": sorted(set(all_spatial_param_cols)),
        "temporal_parameter_columns": sorted(set(all_temporal_param_cols)),

        # New format: required by Step 3.
        # Each parameter column keeps its own level.
        "spatial_parameters": spatial_parameters_for_step3,
        "temporal_parameters": temporal_parameters_for_step3,

        "matching_existing_indicator_count": len(existing_indicators),
        "matching_complementary_information_count": len(complementary_information),

        # Step 2 selected columns used for filtering the need.
        # They are kept for traceability and backward compatibility.
        "spatial_column": spatial_col,
        "temporal_column": temporal_col,

        # Dataset-level observation granularities.
        # Step 3 should prefer parameter-level descriptors above.
        "spatialGranularity": dataset.get("spatialGranularity"),
        "temporalGranularity": dataset.get("temporalGranularity"),

        "rows_before_filtering": rows_before,
        "rows_after_filtering": len(df),

        "data": df,
    }

    log = {
        k: v
        for k, v in e.items()
        if k != "data"
    }

    log.update({
        "status": "ok",

        "spatial_selected_level": (
            spatial_selection_info["source_level"]
            if spatial_selection_info
            else None
        ),
        "spatial_relation_to_need": (
            spatial_selection_info["relation"]
            if spatial_selection_info
            else None
        ),
        "spatial_distance_to_need": (
            spatial_selection_info["distance"]
            if spatial_selection_info
            else None
        ),

        "temporal_selected_level": (
            temporal_selection_info["source_level"]
            if temporal_selection_info
            else None
        ),
        "temporal_relation_to_need": (
            temporal_selection_info["relation"]
            if temporal_selection_info
            else None
        ),
        "temporal_distance_to_need": (
            temporal_selection_info["distance"]
            if temporal_selection_info
            else None
        ),
    })

    return e, log


def construct_extracted_subsets(
    dataset: Dict[str, Any],
    need_id: str,
    needs: Dict[str, Dict[str, Any]],
    s3_client,
    ref_spatial_complet_bytes: bytes,
    nrows: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    need = needs[need_id]
    metadata = load_metadata(dataset, s3_client)
    raw_path = raw_path_for_dataset(dataset, s3_client)

    if metadata is None or raw_path is None:
        return [], [{"need_id": need_id, "title": dataset.get("title"), "status": "missing_metadata_or_raw"}]

    selected_info = select_need_relevant_attributes(metadata, need)
    if not selected_info["selected_columns"]:
        return [], [{
            "need_id": need_id,
            "title": dataset.get("title"),
            "status": "no_matching_relevant_attribute",
            "matching_existing_indicator_count": 0,
            "matching_complementary_information_count": 0,
        }]

    spatial_param, spatial_selection_info = select_best_spatial_parameter(metadata, need)
    if spatial_param is None:
        return [], [{
            "need_id": need_id,
            "title": dataset.get("title"),
            "status": "no_spatial_parameter",
            "matching_existing_indicator_count": len(selected_info["existing_indicators"]),
            "matching_complementary_information_count": len(selected_info["complementary_information"]),
        }]

    temporal_params, temporal_selection_infos = select_best_temporal_parameters(metadata, need)
    if not temporal_params:
        return [], [{
            "need_id": need_id,
            "title": dataset.get("title"),
            "status": "no_temporal_parameter",
            "matching_existing_indicator_count": len(selected_info["existing_indicators"]),
            "matching_complementary_information_count": len(selected_info["complementary_information"]),
        }]

    subsets, logs = [], []
    for temporal_param, temporal_selection_info in zip(temporal_params, temporal_selection_infos):
        e, log = construct_extracted_subset_for_temporal_param(
            dataset=dataset,
            need_id=need_id,
            metadata=metadata,
            raw_path=raw_path,
            selected_info=selected_info,
            spatial_param=spatial_param,
            spatial_selection_info=spatial_selection_info,
            temporal_param=temporal_param,
            temporal_selection_info=temporal_selection_info,
            needs=needs,
            s3_client=s3_client,
            ref_spatial_complet_bytes=ref_spatial_complet_bytes,
            nrows=nrows,
        )
        subsets.append(e)
        logs.append(log)
    return subsets, logs


def extract_one_dataset_for_need(
    need_id: str,
    dataset: Dict[str, Any],
    needs: Dict[str, Dict[str, Any]],
    s3_client,
    ref_spatial_complet_bytes: bytes,
    nrows: Optional[int] = None,
) -> Dict[str, Any]:
    subsets, logs = construct_extracted_subsets(dataset, need_id, needs, s3_client, ref_spatial_complet_bytes, nrows=nrows)
    return {"need_id": need_id, "dataset_title": dataset.get("title"), "subsets": subsets, "logs": logs}


def run_step2_extraction(
    progressive_results_ref_spatial: Dict[str, Dict[str, List[Dict[str, Any]]]],
    needs: Dict[str, Dict[str, Any]],
    s3_client,
    ref_spatial_complet_bytes: bytes,
    nrows: Optional[int] = None,
    max_workers: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], pd.DataFrame, Dict[str, float], float]:
    """Run Step 2 extraction sequentially.

    ``max_workers`` is accepted for backward compatibility with older notebooks,
    but extraction intentionally stays sequential because dataset-level threading
    did not improve runtime in this workflow.
    """
    t_all = time.perf_counter()
    timing_by_need: Dict[str, float] = {}
    extracted_subsets: List[Dict[str, Any]] = []
    extraction_logs: List[Dict[str, Any]] = []

    for need_id in needs.keys():
        t0 = time.perf_counter()
        if need_id not in progressive_results_ref_spatial:
            print(f"[Warning] {need_id} is missing from progressive_results_ref_spatial. Skipped.")
            continue
        candidate_datasets = progressive_results_ref_spatial[need_id]["after_ref_spatial"]
        for dataset in _iter_with_progress(candidate_datasets, desc=f"Step 2 {need_id}"):
            try:
                result = extract_one_dataset_for_need(need_id, dataset, needs, s3_client, ref_spatial_complet_bytes, nrows=nrows)
            except Exception as exc:
                extraction_logs.append({
                    "need_id": need_id,
                    "title": dataset.get("title"),
                    "status": "extraction_exception",
                    "error": str(exc),
                })
                continue
            extraction_logs.extend(result["logs"])
            extracted_subsets.extend(result["subsets"])
        elapsed = time.perf_counter() - t0
        timing_by_need[need_id] = elapsed
        print(f"{need_id}: {len(candidate_datasets)} candidate datasets, {elapsed:.2f} seconds")

    df_extraction_logs = pd.DataFrame(extraction_logs)
    total_elapsed = time.perf_counter() - t_all
    return extracted_subsets, extraction_logs, df_extraction_logs, timing_by_need, total_elapsed


# ============================================================
# 6. Step 3: alignment and aggregation
# ============================================================

def temporal_bucket(value: Any, target_temporal_granularity: str) -> Optional[str]:
    value_norm = normalize_temporal_cell(value)
    parsed = parse_time_value(value_norm, end=False)
    if parsed is None:
        return None
    year = parsed // 10000
    month = (parsed % 10000) // 100
    day = parsed % 100
    target = normalize_temporal_level(target_temporal_granularity)
    if target == "year":
        return str(year)
    if target == "month":
        return f"{year:04d}-{month:02d}"
    if target == "date":
        return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def temporal_view_compatible(source_level: Any, target_level: Any) -> bool:
    return temporal_level_relation(source_level, target_level)["relation"] in {"equal", "finer"}


def spatial_view_compatible(source_level: Any, target_level: Any) -> bool:
    return spatial_level_relation(source_level, target_level)["relation"] in {"equal", "finer"}


def alignment_requirement(source_spatial: Any, source_temporal: Any, target_spatial: Any, target_temporal: Any) -> Dict[str, Any]:
    source_spatial = normalize_level(source_spatial)
    target_spatial = normalize_level(target_spatial)
    source_temporal = normalize_temporal_level(source_temporal)
    target_temporal = normalize_temporal_level(target_temporal)
    spatial_relation = spatial_level_relation(source_spatial, target_spatial)["relation"]
    temporal_relation = temporal_level_relation(source_temporal, target_temporal)["relation"]

    if spatial_relation not in {"equal", "finer"}:
        return {"alignable": False, "status": "not_alignable", "reason": "spatial granularity is coarser than target view or unknown", "spatial_relation": spatial_relation, "temporal_relation": temporal_relation}
    if temporal_relation not in {"equal", "finer"}:
        return {"alignable": False, "status": "not_alignable", "reason": "temporal granularity is coarser than target view or unknown", "spatial_relation": spatial_relation, "temporal_relation": temporal_relation}
    if spatial_relation == "equal" and temporal_relation == "equal":
        status = "directly_usable"
    elif spatial_relation == "finer" and temporal_relation == "equal":
        status = "spatial_aggregation"
    elif spatial_relation == "equal" and temporal_relation == "finer":
        status = "temporal_aggregation"
    else:
        status = "spatial_temporal_aggregation"
    return {"alignable": True, "status": status, "reason": None, "spatial_relation": spatial_relation, "temporal_relation": temporal_relation}


def analytical_columns_from_subset(e: Dict[str, Any]) -> List[str]:
    return list(dict.fromkeys(e.get("existing_indicator_columns") or []))


def complementary_columns_from_subset(e: Dict[str, Any]) -> List[str]:
    """
    Return ComplementaryInformation columns selected in Step 2.

    These columns are not numerically summed. They are aggregated as
    value-count lists for each target spatial-temporal unit.
    """
    return list(dict.fromkeys(e.get("complementary_information_columns") or []))


def _value_counts_as_list(series: pd.Series) -> List[Dict[str, Any]]:
    """
    Convert one grouped complementary information column into a list
    of value-count dictionaries.

    Example:
        [
            {"value": "A", "count": 12},
            {"value": "B", "count": 5}
        ]
    """
    values = safe_series_to_text(series)

    values = values.map(lambda x: x.strip() if isinstance(x, str) else x)

    values = values[
        values.notna()
        & ~values.astype(str).str.lower().isin(["", "nan", "none", "null"])
    ]

    if values.empty:
        return []

    counts = values.value_counts(dropna=False)

    return [
        {
            "value": str(value),
            "count": int(count),
        }
        for value, count in counts.items()
    ]


def aggregate_complementary_information_counts(
    df: pd.DataFrame,
    group_keys: List[str],
    complementary_cols: List[str],
) -> pd.DataFrame:
    """
    Aggregate ComplementaryInformation columns by producing value-count
    lists for each target spatial-temporal group.

    Output columns are named:
        <column_name>__value_counts
    """
    result = None

    for col in complementary_cols:
        if col not in df.columns:
            continue

        grouped_col = (
            df
            .groupby(group_keys, dropna=False)[col]
            .apply(_value_counts_as_list)
            .reset_index(name=f"{col}__value_counts")
        )

        if result is None:
            result = grouped_col
        else:
            result = result.merge(
                grouped_col,
                on=group_keys,
                how="outer",
            )

    if result is None:
        return pd.DataFrame(columns=group_keys)

    return result


def _read_ref_spatial_dataframe(ref_spatial_complet_bytes: bytes, usecols: Optional[List[str]] = None) -> pd.DataFrame:
    ensure_ref_spatial_loaded(ref_spatial_complet_bytes)
    usecols_predicate = _ref_usecols_predicate(usecols) if usecols is not None else None
    return pd.read_csv(io.BytesIO(ref_spatial_complet_bytes), dtype=str, usecols=usecols_predicate, low_memory=False)


def build_spatial_mapping(
    source_level: Any,
    target_level: Any,
    ref_spatial_complet_bytes: bytes,
) -> pd.DataFrame:
    """
    Build spatial mapping from source level to target level using
    ref_spatial_complet.csv.

    Examples:
        commune -> departement
        departement -> region

    Notes:
    - If source_level == target_level, no mapping is needed, so an empty
      DataFrame is returned.
    - Codes are normalized with their corresponding spatial level to preserve
      meaningful leading zeros, for example dÃ©partement 1 -> 01.
    """
    source_level = normalize_level(source_level)
    target_level = normalize_level(target_level)

    if source_level == target_level:
        return pd.DataFrame(
            columns=[
                "source_key",
                "target_spatial_value",
                "target_spatial_label",
            ]
        )

    source_info = ref_level_info(source_level)
    target_info = ref_level_info(target_level)

    if source_info is None or target_info is None:
        print(
            f"[Warning] Unknown spatial level mapping: "
            f"{source_level} -> {target_level}"
        )
        return pd.DataFrame(
            columns=[
                "source_key",
                "target_spatial_value",
                "target_spatial_label",
            ]
        )

    source_code_col = source_info.get("code")
    source_name_col = source_info.get("nom")
    target_code_col = target_info.get("code")
    target_name_col = target_info.get("nom")

    required_cols = [
        source_code_col,
        source_name_col,
        target_code_col,
        target_name_col,
    ]

    required_cols = [
        col for col in required_cols
        if col is not None
    ]

    if len(required_cols) < 4:
        print(
            "[Warning] Spatial reference columns could not be defined. "
            f"source_code_col={source_code_col}, "
            f"source_name_col={source_name_col}, "
            f"target_code_col={target_code_col}, "
            f"target_name_col={target_name_col}"
        )
        return pd.DataFrame(
            columns=[
                "source_key",
                "target_spatial_value",
                "target_spatial_label",
            ]
        )

    try:
        ref_df = _read_ref_spatial_dataframe(
            ref_spatial_complet_bytes,
            usecols=sorted(set(required_cols)),
        )

    except Exception as exc:
        print(
            f"[Warning] Could not read spatial reference mapping "
            f"for {source_level} -> {target_level}: {exc}"
        )
        return pd.DataFrame(
            columns=[
                "source_key",
                "target_spatial_value",
                "target_spatial_label",
            ]
        )

    if ref_df.empty:
        return pd.DataFrame(
            columns=[
                "source_key",
                "target_spatial_value",
                "target_spatial_label",
            ]
        )

    source_code_col = _resolve_ref_col(ref_df.columns, source_code_col)
    source_name_col = _resolve_ref_col(ref_df.columns, source_name_col)
    target_code_col = _resolve_ref_col(ref_df.columns, target_code_col)
    target_name_col = _resolve_ref_col(ref_df.columns, target_name_col)

    if not all([source_code_col, source_name_col, target_code_col, target_name_col]):
        print(
            "[Warning] Spatial reference columns could not be resolved after reading. "
            f"source_code_col={source_code_col}, "
            f"source_name_col={source_name_col}, "
            f"target_code_col={target_code_col}, "
            f"target_name_col={target_name_col}"
        )
        return pd.DataFrame(
            columns=[
                "source_key",
                "target_spatial_value",
                "target_spatial_label",
            ]
        )

    mapping_rows = []

    for _, row in ref_df.iterrows():
        source_code = normalize_spatial_code(
            row.get(source_code_col),
            level=source_level,
        )
        source_name = normalize_text(row.get(source_name_col))

        target_code = normalize_spatial_code(
            row.get(target_code_col),
            level=target_level,
        )
        target_name = row.get(target_name_col)

        if target_code:
            if source_code:
                mapping_rows.append({
                    "source_key": source_code,
                    "target_spatial_value": target_code,
                    "target_spatial_label": target_name,
                })

            if source_name:
                mapping_rows.append({
                    "source_key": source_name,
                    "target_spatial_value": target_code,
                    "target_spatial_label": target_name,
                })

    if not mapping_rows:
        return pd.DataFrame(
            columns=[
                "source_key",
                "target_spatial_value",
                "target_spatial_label",
            ]
        )

    mapping_df = (
        pd.DataFrame(mapping_rows)
        .dropna(subset=["source_key", "target_spatial_value"])
        .drop_duplicates()
        .reset_index(drop=True)
    )

    return mapping_df


def add_view_spatial_column(
    df: pd.DataFrame,
    spatial_col: Optional[str],
    source_level: Any,
    target_level: Any,
    ref_spatial_complet_bytes: bytes,
    mixed_values_by_level: Optional[Dict[str, List[Any]]] = None,
) -> pd.DataFrame:
    """
    Add target-view spatial columns:
        - view_spatial_value
        - view_spatial_label

    If source_level == target_level, use the selected spatial column directly.
    If source_level is finer than target_level, map source units to target units
    using ref_spatial_complet.

    This version avoids merge-based index misalignment by using Series.map().
    """
    df = df.copy()

    source_level = normalize_level(source_level)
    target_level = normalize_level(target_level)

    if spatial_col is None or spatial_col not in df.columns:
        df["view_spatial_value"] = None
        df["view_spatial_label"] = None
        return df

    # ------------------------------------------------------------
    # Case 0. Mixed-level source column. Map each row using the level
    # declared for its value in metadata values_by_level.
    # ------------------------------------------------------------
    if source_level == "mixed":
        df["view_spatial_value"] = None
        df["view_spatial_label"] = None
        values_name = safe_series_to_text(df[spatial_col]).map(normalize_text)
        mixed_values_by_level = mixed_values_by_level or {}

        for level, raw_values in mixed_values_by_level.items():
            level = normalize_level(level)
            if level is None:
                continue
            relation = spatial_level_relation(level, target_level)["relation"]
            if relation not in {"equal", "finer"}:
                continue
            level_names = {normalize_text(v) for v in raw_values if normalize_text(v)}
            if not level_names:
                continue
            row_mask = values_name.isin(level_names)
            if not row_mask.any():
                continue

            part = add_view_spatial_column(
                df.loc[row_mask].copy(),
                spatial_col=spatial_col,
                source_level=level,
                target_level=target_level,
                ref_spatial_complet_bytes=ref_spatial_complet_bytes,
            )
            df.loc[row_mask, "view_spatial_value"] = part["view_spatial_value"]
            df.loc[row_mask, "view_spatial_label"] = part["view_spatial_label"]

        return df
    # ------------------------------------------------------------
    # Case 1. Source level is already the target view level.
    # ------------------------------------------------------------
    if source_level == target_level:
        df["view_spatial_value"] = df[spatial_col].map(
            lambda x: normalize_spatial_code(x, level=source_level)
        )
        df["view_spatial_label"] = safe_series_to_text(df[spatial_col])
        return df

    # ------------------------------------------------------------
    # Case 2. Source level is finer than target level.
    # Build mapping source unit -> target unit.
    # ------------------------------------------------------------
    mapping_df = build_spatial_mapping(
        source_level=source_level,
        target_level=target_level,
        ref_spatial_complet_bytes=ref_spatial_complet_bytes,
    )

    if mapping_df is None or mapping_df.empty:
        df["view_spatial_value"] = None
        df["view_spatial_label"] = None
        return df

    # Keep one target per source key.
    mapping_df = (
        mapping_df
        .dropna(subset=["source_key", "target_spatial_value"])
        .drop_duplicates(subset=["source_key"])
        .copy()
    )

    value_map = mapping_df.set_index("source_key")["target_spatial_value"]
    label_map = mapping_df.set_index("source_key")["target_spatial_label"]

    source_key_code = df[spatial_col].map(
        lambda x: normalize_spatial_code(x, level=source_level)
    )

    source_key_name = df[spatial_col].map(normalize_text)

    mapped_value_by_code = source_key_code.map(value_map)
    mapped_label_by_code = source_key_code.map(label_map)

    mapped_value_by_name = source_key_name.map(value_map)
    mapped_label_by_name = source_key_name.map(label_map)

    df["view_spatial_value"] = mapped_value_by_code.fillna(mapped_value_by_name)
    df["view_spatial_label"] = mapped_label_by_code.fillna(mapped_label_by_name)

    return df


# ------------------------------------------------------------
# Step 3.x Select the best spatial / temporal parameter for a view
# ------------------------------------------------------------

def _safe_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _get_log_row_for_subset(e, extraction_logs_df=None):
    if extraction_logs_df is None or extraction_logs_df.empty:
        return None

    if "subset_id" not in extraction_logs_df.columns:
        return None

    subset_id = e.get("subset_id")
    if subset_id is None:
        return None

    matched = extraction_logs_df[
        extraction_logs_df["subset_id"] == subset_id
    ]

    if matched.empty:
        return None

    return matched.iloc[0]


def _parameter_column(p):
    """
    Extract column name from different possible parameter metadata structures.
    """
    if not isinstance(p, dict):
        return None

    for key in [
        "column",
        "column_name",
        "name",
        "attributeName",
        "attribute_name",
        "raw_column",
        "rawColumn",
    ]:
        value = p.get(key)
        if value is not None:
            return value

    return None


def _parameter_level(p, dimension):
    """
    Extract level from different possible parameter metadata structures.
    """
    if not isinstance(p, dict):
        return None

    if dimension == "spatial":
        keys = [
            "level",
            "spatialLevel",
            "spatial_level",
            "granularity",
            "spatialGranularity",
        ]
    else:
        keys = [
            "level",
            "temporalLevel",
            "temporal_level",
            "granularity",
            "temporalGranularity",
        ]

    for key in keys:
        value = p.get(key)
        if value is not None:
            return value

    return None


def collect_parameter_candidates(e, df, dimension, extraction_logs_df=None):
    """
    Collect available spatial or temporal parameter candidates.

    IMPORTANT:
    This function only accepts candidates with their own explicit level.

    It does NOT assign dataset spatialGranularity / temporalGranularity
    to an arbitrary column, because dataset granularity describes the
    observation level of the dataset, not necessarily the level of every
    parameter column.

    A valid candidate must contain:
        - column
        - level
    """
    candidates = []

    if dimension == "spatial":
        parameter_keys = [
            "spatial_parameters",
            "spatialParameters",
            "spatial_parameter_candidates",
            "spatialParameterCandidates",
        ]
        normalize_func = normalize_level
    else:
        parameter_keys = [
            "temporal_parameters",
            "temporalParameters",
            "temporal_parameter_candidates",
            "temporalParameterCandidates",
        ]
        normalize_func = normalize_temporal_level

    # 1. Structured parameter metadata from extracted subset.
    for key in parameter_keys:
        for p in _safe_list(e.get(key)):
            if not isinstance(p, dict):
                continue

            col = _parameter_column(p)
            level = _parameter_level(p, dimension)

            if col in df.columns and level is not None:
                item = {
                    "column": col,
                    "level": normalize_func(level),
                    "source": key,
                }
                if dimension == "spatial" and normalize_func(level) == "mixed":
                    item["mixed_levels"] = p.get("mixed_levels") or []
                    item["values_by_level"] = p.get("values_by_level") or {}
                candidates.append(item)

    # 2. Structured parameter metadata from extraction logs.
    log_row = _get_log_row_for_subset(e, extraction_logs_df)

    if log_row is not None:
        for key in parameter_keys:
            if key not in log_row.index:
                continue

            for p in _safe_list(log_row.get(key)):
                if not isinstance(p, dict):
                    continue

                col = _parameter_column(p)
                level = _parameter_level(p, dimension)

                if col in df.columns and level is not None:
                    item = {
                        "column": col,
                        "level": normalize_func(level),
                        "source": f"log:{key}",
                    }
                    if dimension == "spatial" and normalize_func(level) == "mixed":
                        item["mixed_levels"] = p.get("mixed_levels") or []
                        item["values_by_level"] = p.get("values_by_level") or {}
                    candidates.append(item)

    # 3. Remove duplicates.
    unique = []
    seen = set()

    for c in candidates:
        key = (c["column"], c["level"], tuple(c.get("mixed_levels") or []))
        if key not in seen:
            seen.add(key)
            unique.append(c)

    return unique


def normalize_hier_level(value: Any) -> Any:
    """
    Normalize spatial and temporal hierarchy level names.

    This helper is used by hierarchy distance and relation functions.
    It delegates to existing normalize_level / normalize_temporal_level
    when possible, and keeps tuple levels such as ("geometry", "wkt_geojson").
    """
    if value is None:
        return None

    if isinstance(value, tuple):
        return tuple(normalize_hier_level(v) for v in value)

    v = str(value).strip().lower()

    if v == "" or v in {"none", "nan", "null"}:
        return None

    replacements = {
        # spatial aliases
        "dÃ©partement": "departement",
        "department": "departement",
        "departments": "departement",
        "dep": "departement",

        "rÃ©gion": "region",
        "regions": "region",

        "acadÃ©mie": "academie",
        "academy": "academie",

        "arrondissement": "arrondissement_departemental",
        "arrondissement dÃ©partemental": "arrondissement_departemental",
        "arrondissement departemental": "arrondissement_departemental",

        "arrondissement_communal": "commune_arrondissement_municipal",
        "arrondissement communal": "commune_arrondissement_municipal",
        "arrondissement municipal": "commune_arrondissement_municipal",
        "arrondissement_municipal": "commune_arrondissement_municipal",
        "commune_arrondissement": "commune_arrondissement_municipal",

        "communes": "commune",
        "municipality": "commune",
        "city": "commune",

        "coordinates": "latlon_pair",
        "lat_lon": "latlon_pair",
        "latlon": "latlon_pair",
        "latitude_longitude": "latlon_pair",

        "geometry": ("geometry", "wkt_geojson"),
        "wkt": ("geometry", "wkt_geojson"),
        "geojson": ("geometry", "wkt_geojson"),
        "wkt_geojson": ("geometry", "wkt_geojson"),

        # temporal aliases
        "years": "year",
        "annual": "year",
        "annuel": "year",
        "annÃ©e": "year",
        "annee": "year",

        "quarters": "quarter",
        "quarterly": "quarter",
        "trimestre": "quarter",
        "trimestriel": "quarter",

        "months": "month",
        "monthly": "month",
        "mensuel": "month",
        "mois": "month",

        "weeks": "week",
        "weekly": "week",
        "hebdomadaire": "week",
        "semaine": "week",

        "day": "date",
        "daily": "date",
        "jour": "date",
        "quotidien": "date",
    }

    return replacements.get(v, v)


def _hierarchy_distance(source_level, target_level, relation_func, paths):
    """
    Return distance between source and target inside hierarchy paths.

    Smaller distance means closer level.
    """
    source_level = normalize_hier_level(source_level)
    target_level = normalize_hier_level(target_level)

    relation = relation_func(source_level, target_level)["relation"]

    if relation == "equal":
        return 0

    if relation != "finer":
        return None

    distances = []

    for path in paths:
        norm_path = [normalize_hier_level(x) for x in path]

        if source_level in norm_path and target_level in norm_path:
            source_rank = norm_path.index(source_level)
            target_rank = norm_path.index(target_level)

            if source_rank > target_rank:
                distances.append(source_rank - target_rank)

    if not distances:
        return None

    return min(distances)


def choose_parameter_for_view(
    e,
    df,
    target_level,
    dimension,
    extraction_logs_df=None,
):
    """
    Choose the best parameter column for a target view level.

    Priority:
    1. Same-level parameter column.
    2. Closest finer-level parameter column.
    3. No compatible parameter.
    """
    if dimension == "spatial":
        target_level = normalize_level(target_level)
        relation_func = spatial_level_relation
        paths = HIER["spatial"]
    else:
        target_level = normalize_temporal_level(target_level)
        relation_func = temporal_level_relation
        paths = HIER["temporal"]

    candidates = collect_parameter_candidates(
        e=e,
        df=df,
        dimension=dimension,
        extraction_logs_df=extraction_logs_df,
    )

    # 1. Prefer same-level column.
    same_level = [
        c for c in candidates
        if c["level"] == target_level
        or (dimension == "spatial" and c["level"] == "mixed" and target_level in [normalize_level(x) for x in (c.get("mixed_levels") or [])])
    ]

    if same_level:
        chosen = same_level[0]
        return {
            "column": chosen["column"],
            "level": chosen["level"],
            "selection_status": "same_level_parameter",
            "selection_source": chosen["source"],
            "mixed_levels": chosen.get("mixed_levels"),
            "values_by_level": chosen.get("values_by_level"),
            "candidates": candidates,
        }

    # 2. Otherwise choose closest finer level.
    finer_candidates = []

    for c in candidates:
        if dimension == "spatial" and c["level"] == "mixed":
            compatible = _compatible_mixed_levels([normalize_level(x) for x in (c.get("mixed_levels") or []) if normalize_level(x)], target_level)
            relation = "finer" if compatible else "unknown"
        else:
            relation = relation_func(c["level"], target_level)["relation"]

        if relation == "finer":
            distance = _hierarchy_distance(
                source_level=(compatible[0]["level"] if dimension == "spatial" and c["level"] == "mixed" and compatible else c["level"]),
                target_level=target_level,
                relation_func=relation_func,
                paths=paths,
            )

            if distance is not None:
                finer_candidates.append({
                    **c,
                    "distance": distance,
                })

    if finer_candidates:
        finer_candidates = sorted(
            finer_candidates,
            key=lambda x: x["distance"],
        )

        chosen = finer_candidates[0]

        return {
            "column": chosen["column"],
            "level": chosen["level"],
            "selection_status": "closest_finer_parameter",
            "selection_source": chosen["source"],
            "mixed_levels": chosen.get("mixed_levels"),
            "values_by_level": chosen.get("values_by_level"),
            "candidates": candidates,
        }

    # 3. No compatible parameter.
    return {
        "column": None,
        "level": None,
        "selection_status": "no_compatible_parameter",
        "selection_source": None,
        "candidates": candidates,
    }


def get_dataset_granularity_for_alignment_status(
    e: Dict[str, Any],
    spatial_choice: Dict[str, Any],
    temporal_choice: Dict[str, Any],
) -> Tuple[Any, Any]:
    """
    Return source granularities used to classify the alignment status.

    IMPORTANT:
    The alignment status should reflect the dataset observation
    granularity, not only the selected parameter level.

    Example:
        dataset spatialGranularity = commune
        selected spatial parameter = DEP / departement
        target spatial = departement

    The data can be grouped directly by DEP, but the operation is still
    a spatial aggregation because the underlying observations are commune-level.
    """
    dataset_spatial = e.get("spatialGranularity")
    dataset_temporal = e.get("temporalGranularity")

    dataset_spatial = normalize_level(dataset_spatial)
    dataset_temporal = normalize_temporal_level(dataset_temporal)

    # Fallback only if dataset granularity is missing.
    if dataset_spatial is None:
        dataset_spatial = spatial_choice.get("level")

    if dataset_temporal is None:
        dataset_temporal = temporal_choice.get("level")

    return dataset_spatial, dataset_temporal


def aggregate_subset_for_need_view(
    e: Dict[str, Any],
    need: Dict[str, Any],
    view_id: str,
    view_spec: Dict[str, str],
    ref_spatial_complet_bytes: bytes,
    extraction_logs_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    target_spatial = normalize_level(
        view_spec["target_spatial_granularity"]
    )
    target_temporal = normalize_temporal_level(
        view_spec["target_temporal_granularity"]
    )

    log = {
        "need_id": e.get("need_id"),
        "view_id": view_id,
        "subset_id": e.get("subset_id"),
        "dataset_id": e.get("dataset_id"),
        "dataset_title": e.get("title"),

        "rows_before_alignment": 0,
        "rows_after_alignment": 0,
        "aligned_rows": 0,

        "alignment_status": None,
        "not_alignable_reason": None,

        "target_spatial_granularity": target_spatial,
        "target_temporal_granularity": target_temporal,

        # Used for classification/status.
        # These should represent the dataset observation granularity.
        "source_spatial_level": None,
        "source_temporal_level": None,

        # Used for actually building the view.
        # These are the selected parameter levels.
        "selected_spatial_parameter_level": None,
        "selected_temporal_parameter_level": None,

        "spatial_relation": None,
        "temporal_relation": None,

        "spatial_column": None,
        "temporal_column": None,

        "spatial_parameter_selection": None,
        "temporal_parameter_selection": None,

        "spatial_parameter_source": None,
        "temporal_parameter_source": None,

        "spatial_mapped_rows": None,
        "temporal_mapped_rows": None,

        "dataset_spatial_granularity": e.get("spatialGranularity"),
        "dataset_temporal_granularity": e.get("temporalGranularity"),

        "existing_indicator_columns_used": None,
        "complementary_information_columns_used": None,
    }

    if e.get("data") is None or e["data"].empty:
        log["alignment_status"] = "empty_subset"
        log["not_alignable_reason"] = "no extracted data"
        return pd.DataFrame(), log

    df = e["data"].copy()
    log["rows_before_alignment"] = len(df)

    # ------------------------------------------------------------
    # 1. Select the best spatial and temporal parameters for the view.
    #
    # This is for constructing the target view.
    # Priority is handled by choose_parameter_for_view():
    #   1. same-level parameter
    #   2. closest finer-level parameter
    # ------------------------------------------------------------
    spatial_choice = choose_parameter_for_view(
        e=e,
        df=df,
        target_level=target_spatial,
        dimension="spatial",
        extraction_logs_df=extraction_logs_df,
    )

    temporal_choice = choose_parameter_for_view(
        e=e,
        df=df,
        target_level=target_temporal,
        dimension="temporal",
        extraction_logs_df=extraction_logs_df,
    )

    spatial_col = spatial_choice["column"]
    spatial_parameter_level = spatial_choice["level"]

    temporal_col = temporal_choice["column"]
    temporal_parameter_level = temporal_choice["level"]

    log["spatial_column"] = spatial_col
    log["temporal_column"] = temporal_col

    log["selected_spatial_parameter_level"] = spatial_parameter_level
    log["selected_temporal_parameter_level"] = temporal_parameter_level

    log["spatial_parameter_selection"] = spatial_choice["selection_status"]
    log["temporal_parameter_selection"] = temporal_choice["selection_status"]

    log["spatial_parameter_source"] = spatial_choice["selection_source"]
    log["temporal_parameter_source"] = temporal_choice["selection_source"]

    if spatial_col is None or spatial_parameter_level is None:
        log["alignment_status"] = "not_alignable"
        log["not_alignable_reason"] = (
            "no compatible spatial parameter for target view"
        )
        log["spatial_relation"] = "unknown"
        return pd.DataFrame(), log

    if temporal_col is None or temporal_parameter_level is None:
        log["alignment_status"] = "not_alignable"
        log["not_alignable_reason"] = (
            "no compatible temporal parameter for target view"
        )
        log["temporal_relation"] = "unknown"
        return pd.DataFrame(), log

    # ------------------------------------------------------------
    # 2. Determine the dataset observation granularity.
    #
    # IMPORTANT:
    #   The alignment status is based on dataset granularity,
    #   not on the selected parameter level.
    #
    # Example:
    #   dataset spatialGranularity = commune
    #   selected parameter = DEP / departement
    #   target view = departement
    #
    #   The view can be constructed directly with DEP, but the operation
    #   is still spatial_aggregation because the observations are commune-level.
    # ------------------------------------------------------------
    dataset_spatial_granularity = normalize_level(
        e.get("spatialGranularity")
    )
    dataset_temporal_granularity = normalize_temporal_level(
        e.get("temporalGranularity")
    )

    # Fallback only if dataset-level granularity is missing.
    # This avoids total failure on older subsets, but the preferred
    # source remains dataset spatialGranularity / temporalGranularity.
    if dataset_spatial_granularity is None:
        dataset_spatial_granularity = spatial_parameter_level

    if dataset_spatial_granularity == "mixed":
        dataset_spatial_granularity = target_spatial

    if dataset_temporal_granularity is None:
        dataset_temporal_granularity = temporal_parameter_level

    log["source_spatial_level"] = dataset_spatial_granularity
    log["source_temporal_level"] = dataset_temporal_granularity

    if dataset_spatial_granularity is None:
        log["alignment_status"] = "not_alignable"
        log["not_alignable_reason"] = "missing dataset spatialGranularity"
        log["spatial_relation"] = "unknown"
        return pd.DataFrame(), log

    if dataset_temporal_granularity is None:
        log["alignment_status"] = "not_alignable"
        log["not_alignable_reason"] = "missing dataset temporalGranularity"
        log["temporal_relation"] = "unknown"
        return pd.DataFrame(), log

    # ------------------------------------------------------------
    # 3. Classify alignment requirement based on dataset granularity.
    # ------------------------------------------------------------
    req = alignment_requirement(
        source_spatial=dataset_spatial_granularity,
        source_temporal=dataset_temporal_granularity,
        target_spatial=target_spatial,
        target_temporal=target_temporal,
    )

    log["alignment_status"] = req["status"]
    log["not_alignable_reason"] = req["reason"]
    log["spatial_relation"] = req["spatial_relation"]
    log["temporal_relation"] = req["temporal_relation"]

    if not req["alignable"]:
        return pd.DataFrame(), log

    # ------------------------------------------------------------
    # 4. Spatial alignment using the selected spatial parameter.
    #
    # This uses the parameter's own level, not the dataset granularity.
    # If the selected parameter is already at target level, it is used
    # directly. If it is finer, it is mapped through ref_spatial_complet.
    # ------------------------------------------------------------
    df = add_view_spatial_column(
        df=df,
        spatial_col=spatial_col,
        source_level=spatial_parameter_level,
        target_level=target_spatial,
        ref_spatial_complet_bytes=ref_spatial_complet_bytes,
        mixed_values_by_level=spatial_choice.get("values_by_level"),
    )

    log["spatial_mapped_rows"] = int(
        df["view_spatial_value"].notna().sum()
    )

    # ------------------------------------------------------------
    # 5. Temporal alignment using the selected temporal parameter.
    # ------------------------------------------------------------
    df["view_temporal_value"] = df[temporal_col].map(
        lambda x: temporal_bucket(x, target_temporal)
    )

    log["temporal_mapped_rows"] = int(
        df["view_temporal_value"].notna().sum()
    )

    # ------------------------------------------------------------
    # 6. Keep only rows successfully aligned to the target view.
    # ------------------------------------------------------------
    df = df[
        df["view_spatial_value"].notna()
        & df["view_temporal_value"].notna()
    ].copy()

    log["rows_after_alignment"] = len(df)

    if df.empty:
        log["alignment_status"] = "not_alignable"
        log["not_alignable_reason"] = "no row can be mapped to target view"
        return pd.DataFrame(), log

    # ------------------------------------------------------------
    # 7. Select analytical content.
    #
    # ExistingIndicator:
    #   numeric aggregation with sum(min_count=1)
    #
    # ComplementaryInformation:
    #   value-count lists for each target spatial-temporal unit
    # ------------------------------------------------------------
    group_keys = [
        "view_spatial_value",
        "view_spatial_label",
        "view_temporal_value",
    ]

    analytical_cols = [
        col for col in analytical_columns_from_subset(e)
        if col in df.columns
    ]

    complementary_cols = [
        col for col in complementary_columns_from_subset(e)
        if col in df.columns
    ]

    log["existing_indicator_columns_used"] = analytical_cols
    log["complementary_information_columns_used"] = complementary_cols

    if not analytical_cols and not complementary_cols:
        log["alignment_status"] = "not_alignable"
        log["not_alignable_reason"] = (
            "no analytical or complementary column available"
        )
        return pd.DataFrame(), log

    # ------------------------------------------------------------
    # 7.1 Aggregate ExistingIndicator columns.
    #
    # Numeric indicators are summed. Non-numeric indicators, such as boolean
    # or category fields, are retained as value-count lists so an otherwise
    # alignable subset is not discarded just because the indicator is textual.
    # ------------------------------------------------------------
    numeric_cols = []
    categorical_indicator_cols = []

    for col in analytical_cols:
        numeric_values = pd.to_numeric(df[col], errors="coerce")

        if numeric_values.notna().any():
            df[col] = numeric_values
            numeric_cols.append(col)
        else:
            categorical_indicator_cols.append(col)

    if numeric_cols:
        grouped_numeric = (
            df
            .groupby(group_keys, dropna=False)[numeric_cols]
            .sum(min_count=1)
            .reset_index()
        )
    else:
        grouped_numeric = (
            df[group_keys]
            .drop_duplicates()
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------
    # 7.2 Aggregate non-numeric indicators and ComplementaryInformation
    #     columns as value-count lists.
    # ------------------------------------------------------------
    value_count_source_cols = list(dict.fromkeys(
        categorical_indicator_cols + complementary_cols
    ))
    grouped_value_counts = aggregate_complementary_information_counts(
        df=df,
        group_keys=group_keys,
        complementary_cols=value_count_source_cols,
    )

    # ------------------------------------------------------------
    # 7.3 Combine numeric and value-count aggregations.
    # ------------------------------------------------------------
    if not grouped_value_counts.empty:
        grouped = grouped_numeric.merge(
            grouped_value_counts,
            on=group_keys,
            how="left",
        )
    else:
        grouped = grouped_numeric

    value_count_cols = [
        col for col in grouped.columns
        if col.endswith("__value_counts")
    ]

    if not numeric_cols and not value_count_cols:
        log["alignment_status"] = "not_alignable"
        log["not_alignable_reason"] = (
            "no aggregatable indicator or complementary information"
        )
        return pd.DataFrame(), log

    # ------------------------------------------------------------
    # 8. Add provenance and need/view metadata.
    # ------------------------------------------------------------
    grouped["need_id"] = e.get("need_id")
    grouped["need_themes"] = "; ".join(need.get("themes", []))
    grouped["view_id"] = view_id

    grouped["source_subset_id"] = e.get("subset_id")
    grouped["source_dataset_title"] = e.get("title")

    grouped["target_spatial_granularity"] = target_spatial
    grouped["target_temporal_granularity"] = target_temporal

    # These represent the dataset observation granularity and explain
    # why the subset was classified as directly usable or aggregated.
    grouped["source_spatial_level"] = dataset_spatial_granularity
    grouped["source_temporal_level"] = dataset_temporal_granularity

    # These represent the actual parameter columns used to build the view.
    grouped["selected_spatial_parameter_level"] = spatial_parameter_level
    grouped["selected_temporal_parameter_level"] = temporal_parameter_level

    grouped["spatial_column"] = spatial_col
    grouped["temporal_column"] = temporal_col

    grouped["spatial_parameter_selection"] = spatial_choice["selection_status"]
    grouped["temporal_parameter_selection"] = temporal_choice["selection_status"]

    grouped["spatial_parameter_source"] = spatial_choice["selection_source"]
    grouped["temporal_parameter_source"] = temporal_choice["selection_source"]

    grouped["aggregated_existing_indicator_columns"] = "; ".join(numeric_cols)
    grouped["aggregated_existing_indicator_value_count_columns"] = "; ".join(
        categorical_indicator_cols
    )
    grouped["aggregated_complementary_information_columns"] = "; ".join(
        complementary_cols
    )

    grouped["alignment_status"] = req["status"]

    log["alignment_status"] = req["status"]
    log["aligned_rows"] = len(grouped)

    return grouped, log


def aggregate_view_for_need(
    need_id: str,
    view_id: str,
    extracted_subsets: List[Dict[str, Any]],
    extraction_logs_df: pd.DataFrame,
    needs: Dict[str, Dict[str, Any]] = NEEDS,
    views: Dict[str, Dict[str, str]] = VIEWS,
    ref_spatial_complet_bytes: Optional[bytes] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    if ref_spatial_complet_bytes is None:
        raise ValueError("ref_spatial_complet_bytes is required.")
    start_time = time.perf_counter()
    if need_id not in needs:
        raise ValueError(f"Unknown need_id: {need_id}")
    if view_id not in views:
        raise ValueError(f"Unknown view_id: {view_id}")
    need = needs[need_id]
    view_spec = views[view_id]
    need_subsets = [e for e in extracted_subsets if e.get("need_id") == need_id and e.get("rows_after_filtering", 0) > 0]
    aggregated_results, alignment_logs = [], []
    for e in _iter_with_progress(need_subsets, desc=f"Step 3 {need_id}-{view_id}"):
        aggregated, log = aggregate_subset_for_need_view(e, need, view_id, view_spec, ref_spatial_complet_bytes, extraction_logs_df)
        alignment_logs.append(log)
        if not aggregated.empty:
            aggregated_results.append(aggregated)
    df_view = pd.concat(aggregated_results, ignore_index=True) if aggregated_results else pd.DataFrame()
    df_alignment_logs = pd.DataFrame(alignment_logs)
    elapsed_time = time.perf_counter() - start_time

    if df_alignment_logs.empty:
        status_counts = {}
        view_aligned_subsets = 0
        not_alignable_count = 0
    else:
        status_counts = df_alignment_logs["alignment_status"].value_counts().to_dict()
        alignable_statuses = ["directly_usable", "spatial_aggregation", "temporal_aggregation", "spatial_temporal_aggregation"]
        view_aligned_subsets = int(df_alignment_logs["alignment_status"].isin(alignable_statuses).sum())
        not_alignable_count = int(len(df_alignment_logs) - view_aligned_subsets)

    summary = {
        "need_id": need_id,
        "view_id": view_id,
        "extracted_subsets": len(df_alignment_logs),
        "directly_usable": status_counts.get("directly_usable", 0),
        "spatial_aggregation": status_counts.get("spatial_aggregation", 0),
        "temporal_aggregation": status_counts.get("temporal_aggregation", 0),
        "spatial_temporal_aggregation": status_counts.get("spatial_temporal_aggregation", 0),
        "not_alignable": not_alignable_count,
        "view_aligned_subsets": view_aligned_subsets,
        "view_rows": len(df_view),
        "elapsed_time_sec": elapsed_time,
        "elapsed_time_min": elapsed_time / 60,
    }
    return df_view, df_alignment_logs, summary


def run_step3_all_need_views(
    extracted_subsets: List[Dict[str, Any]],
    extraction_logs_df: pd.DataFrame,
    needs: Dict[str, Dict[str, Any]] = NEEDS,
    views: Dict[str, Dict[str, str]] = VIEWS,
    ref_spatial_complet_bytes: Optional[bytes] = None,
    need_ids: Optional[List[str]] = None,
    view_ids: Optional[List[str]] = None,
) -> Tuple[Dict[Tuple[str, str], pd.DataFrame], pd.DataFrame, pd.DataFrame, Dict[Tuple[str, str], float], float]:
    if ref_spatial_complet_bytes is None:
        raise ValueError("ref_spatial_complet_bytes is required.")
    t0 = time.perf_counter()
    if need_ids is None:
        need_ids = list(needs.keys())
    if view_ids is None:
        view_ids = list(views.keys())
    all_view_results, all_logs, all_summaries, timing_agg = {}, [], [], {}
    timing_by_need = {need_id: 0.0 for need_id in need_ids}
    pairs = [(need_id, view_id) for need_id in need_ids for view_id in view_ids]
    for need_id, view_id in _iter_with_progress(pairs, desc="Step 3 need-view"):
        start_time = time.perf_counter()
        df_view, df_logs, summary = aggregate_view_for_need(
            need_id=need_id,
            view_id=view_id,
            extracted_subsets=extracted_subsets,
            extraction_logs_df=extraction_logs_df,
            needs=needs,
            views=views,
            ref_spatial_complet_bytes=ref_spatial_complet_bytes,
        )
        elapsed = time.perf_counter() - start_time
        timing_agg[(need_id, view_id)] = elapsed
        timing_by_need[need_id] = timing_by_need.get(need_id, 0.0) + elapsed
        all_view_results[(need_id, view_id)] = df_view
        if not df_logs.empty:
            all_logs.append(df_logs)
        all_summaries.append(summary)
    df_all_alignment_logs = pd.concat(all_logs, ignore_index=True) if all_logs else pd.DataFrame()
    df_step3_summary = pd.DataFrame(all_summaries)
    if not df_step3_summary.empty and "need_id" in df_step3_summary.columns:
        df_step3_summary["step3_need_total_time_sec"] = df_step3_summary["need_id"].map(timing_by_need)
        df_step3_summary["step3_need_total_time_min"] = (
            df_step3_summary["step3_need_total_time_sec"] / 60
        )
    for need_id, elapsed in timing_by_need.items():
        timing_agg[(need_id, "__ALL_VIEWS__")] = elapsed
    total_elapsed = time.perf_counter() - t0
    return all_view_results, df_all_alignment_logs, df_step3_summary, timing_agg, total_elapsed


# ============================================================
# 7. Summaries and full pipeline helper
# ============================================================

def summarize_extracted_subsets(subsets: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
    subsets = [] if subsets is None else subsets
    return pd.DataFrame([
        {
            "need_id": e.get("need_id"),
            "subset_id": e.get("subset_id"),
            "dataset_id": e.get("dataset_id"),
            "title": e.get("title"),
            "matching_existing_indicator_count": e.get("matching_existing_indicator_count"),
            "matching_complementary_information_count": e.get("matching_complementary_information_count"),
            "spatial_column": e.get("spatial_column"),
            "temporal_column": e.get("temporal_column"),
            "spatialGranularity": e.get("spatialGranularity"),
            "temporalGranularity": e.get("temporalGranularity"),
            "rows_after_filtering": e.get("rows_after_filtering"),
        }
        for e in subsets
    ])


def summarize_step2_for_paper(
    subsets: Optional[List[Dict[str, Any]]] = None,
    all_subsets: Optional[List[Dict[str, Any]]] = None,
    extraction_logs: Optional[List[Dict[str, Any]]] = None,
    df_extraction_logs: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Summarize Step 2 extraction for reporting.

    Candidate datasets should reflect the Step 1 candidates that entered Step
    2, even if extraction/filtering produced zero rows. Extraction-specific
    counts are computed on positive subsets only.
    """
    if df_extraction_logs is not None:
        df_logs = df_extraction_logs.copy()
    elif extraction_logs is not None:
        df_logs = pd.DataFrame(extraction_logs)
    else:
        df_logs = pd.DataFrame()

    df_all = summarize_extracted_subsets(all_subsets if all_subsets is not None else subsets)
    df = summarize_extracted_subsets(subsets)

    if df_logs.empty and df_all.empty and df.empty:
        return pd.DataFrame()

    if not df_logs.empty and {"need_id", "title"}.issubset(df_logs.columns):
        candidate_counts = df_logs.groupby("need_id")["title"].nunique()
    elif not df_all.empty:
        candidate_counts = df_all.groupby("need_id")["title"].nunique()
    else:
        candidate_counts = pd.Series(dtype="int64")

    df_positive = df[df["rows_after_filtering"] > 0] if not df.empty else df

    if df_positive.empty:
        out = candidate_counts.rename("Candidate datasets").reset_index()
        out = out.rename(columns={"need_id": "Need"})
        for col in [
            "Datasets with matched indicators",
            "Datasets with matched complementary information",
            "Matching indicators",
            "Matching complementary information",
            "Extracted subsets",
            "Extracted observations",
        ]:
            out[col] = 0
        return out

    out = (
        df_positive.groupby("need_id")
        .agg(
            datasets_with_matched_indicators=(
                "title",
                lambda s: (
                    df_positive.loc[s.index, "matching_existing_indicator_count"]
                    .gt(0)
                    .groupby(s)
                    .any()
                    .sum()
                ),
            ),
            datasets_with_matched_complementary_information=(
                "title",
                lambda s: (
                    df_positive.loc[s.index, "matching_complementary_information_count"]
                    .gt(0)
                    .groupby(s)
                    .any()
                    .sum()
                ),
            ),
            matching_indicators=(
                "matching_existing_indicator_count",
                "sum",
            ),
            matching_complementary_information=(
                "matching_complementary_information_count",
                "sum",
            ),
            extracted_subsets=(
                "subset_id",
                "nunique",
            ),
            extracted_observations=(
                "rows_after_filtering",
                "sum",
            ),
        )
        .reset_index()
        .rename(
            columns={
                "need_id": "Need",
                "datasets_with_matched_indicators": "Datasets with matched indicators",
                "datasets_with_matched_complementary_information": "Datasets with matched complementary information",
                "matching_indicators": "Matching indicators",
                "matching_complementary_information": "Matching complementary information",
                "extracted_subsets": "Extracted subsets",
                "extracted_observations": "Extracted observations",
            }
        )
    )
    out["Candidate datasets"] = out["Need"].map(candidate_counts).fillna(0).astype(int)
    ordered = [
        "Need",
        "Candidate datasets",
        "Datasets with matched indicators",
        "Datasets with matched complementary information",
        "Matching indicators",
        "Matching complementary information",
        "Extracted subsets",
        "Extracted observations",
    ]
    return out[ordered]


def find_step2_candidates_without_positive_subset(
    df_extraction_logs: pd.DataFrame,
    subsets: List[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Return Step 2 candidate datasets that did not produce any positive subset.

    This is the diagnostic table to use when Step 1 candidate counts and Step 2
    positive extraction counts diverge.
    """
    logs = pd.DataFrame() if df_extraction_logs is None else df_extraction_logs.copy()
    if logs.empty or not {"need_id", "title"}.issubset(logs.columns):
        return pd.DataFrame()

    sub = summarize_extracted_subsets(subsets)
    if sub.empty:
        positives = pd.DataFrame(columns=["need_id", "title", "positive_subsets", "positive_rows"])
    else:
        positive = sub[sub["rows_after_filtering"] > 0].copy()
        positives = (
            positive.groupby(["need_id", "title"], dropna=False)
            .agg(
                positive_subsets=("subset_id", "nunique"),
                positive_rows=("rows_after_filtering", "sum"),
            )
            .reset_index()
        )

    candidates = (
        logs.groupby(["need_id", "title"], dropna=False)
        .agg(
            statuses=("status", lambda s: sorted(set(str(x) for x in s if pd.notna(x)))),
            rows_before_filtering=("rows_before_filtering", "max"),
            rows_after_filtering=("rows_after_filtering", "max"),
            matching_existing_indicator_count=("matching_existing_indicator_count", "max"),
            matching_complementary_information_count=("matching_complementary_information_count", "max"),
            spatial_column=("spatial_column", lambda s: next((x for x in s if pd.notna(x)), None)),
            temporal_column=("temporal_column", lambda s: next((x for x in s if pd.notna(x)), None)),
        )
        .reset_index()
    )

    out = candidates.merge(positives, on=["need_id", "title"], how="left")
    out["positive_subsets"] = out["positive_subsets"].fillna(0).astype(int)
    out["positive_rows"] = out["positive_rows"].fillna(0).astype(int)
    return out[out["positive_subsets"] == 0].reset_index(drop=True)


def run_metadata_usage_pipeline(
    s3_client,
    needs: Dict[str, Dict[str, Any]] = NEEDS,
    views: Dict[str, Dict[str, str]] = VIEWS,
    nrows: Optional[int] = None,
) -> Dict[str, Any]:
    """Convenience helper. The notebook can still store all returned values in state."""
    catalog = load_catalog(s3_client)
    datasets = catalog.get("datasets", [])
    ref_bytes = load_ref_spatial_complet(s3_client)
    step1_results, df_step1, step1_time = run_step1_filtering(datasets, needs, ref_bytes)
    extracted_subsets, extraction_logs, df_extraction_logs, timing_by_need, step2_time = run_step2_extraction(step1_results, needs, s3_client, ref_bytes, nrows=nrows)
    df_step2_summary = summarize_step2_for_paper(extracted_subsets)
    all_view_results, df_alignment_logs, df_step3_summary, timing_agg, step3_time = run_step3_all_need_views(extracted_subsets, df_extraction_logs, needs, views, ref_bytes)
    return {
        "catalog": catalog,
        "datasets": datasets,
        "ref_spatial_complet_bytes": ref_bytes,
        "progressive_results_ref_spatial": step1_results,
        "filtering_counts_ref_spatial": df_step1,
        "extracted_subsets": extracted_subsets,
        "extraction_logs": extraction_logs,
        "df_extraction_logs": df_extraction_logs,
        "timing_by_need": timing_by_need,
        "df_step2_summary": df_step2_summary,
        "all_view_results": all_view_results,
        "df_alignment_logs": df_alignment_logs,
        "df_step3_summary": df_step3_summary,
        "timing_agg": timing_agg,
        "timing": {
            "step1_filtering": step1_time,
            "step2_extraction": step2_time,
            "step3_alignment": step3_time,
        },
    }


# ============================================================
# Export outputs of our proposed method
# ============================================================

def _make_json_serializable(obj):
    """
    Convert objects that are not directly JSON serializable.
    This is useful for dictionaries, tuples, lists and pandas/numpy objects.
    """
    if isinstance(obj, dict):
        return {
            str(k): _make_json_serializable(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [
            _make_json_serializable(v)
            for v in obj
        ]

    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass

    if pd.isna(obj) if not isinstance(obj, (list, dict, tuple)) else False:
        return None

    return obj


def _safe_to_csv(df, path):
    """
    Save a DataFrame to CSV.

    Columns containing lists/dicts are converted to JSON strings.
    """
    if df is None or df.empty:
        pd.DataFrame().to_csv(path, index=False)
        return

    df_out = df.copy()

    for col in df_out.columns:
        if df_out[col].map(lambda x: isinstance(x, (list, dict, tuple))).any():
            df_out[col] = df_out[col].map(
                lambda x: json.dumps(
                    _make_json_serializable(x),
                    ensure_ascii=False,
                )
                if isinstance(x, (list, dict, tuple))
                else x
            )

    df_out.to_csv(path, index=False, encoding="utf-8-sig")

    
def flatten_step1_candidate_datasets(
    progressive_results_ref_spatial: Dict[str, Dict[str, List[Dict[str, Any]]]]
) -> pd.DataFrame:
    """
    Flatten Step 1 progressive candidate datasets into a tabular DataFrame.

    Output:
        one row per need_id, filtering_stage and candidate dataset.
    """
    rows = []

    for need_id, stages in (progressive_results_ref_spatial or {}).items():
        for stage_name, datasets in (stages or {}).items():
            for rank, dataset in enumerate(datasets or [], start=1):
                row = {
                    "need_id": need_id,
                    "filtering_stage": stage_name,
                    "candidate_rank": rank,

                    "dataset_id": dataset.get("id"),
                    "dataset_title": dataset.get("title"),
                    "sourcePath": dataset.get("sourcePath"),
                    "sourceName": dataset.get("sourceName"),
                    "sourceType": dataset.get("sourceType"),

                    "inputObjectKey": dataset.get("inputObjectKey"),
                    "rawzonePath": dataset.get("rawzonePath"),
                    "metadataPath": dataset.get("metadataPath"),
                    "perfPath": dataset.get("perfPath"),

                    "fileType": dataset.get("fileType"),
                    "dataFormat": dataset.get("dataFormat"),
                    "fileSizeBytes": dataset.get("fileSizeBytes"),
                    "fileSizeHuman": dataset.get("fileSizeHuman"),

                    "spatialGranularity": dataset.get("spatialGranularity"),
                    "temporalGranularity": dataset.get("temporalGranularity"),

                    "nRows": dataset.get("nRows"),
                    "nCols": dataset.get("nCols"),
                    "nRecords": dataset.get("nRecords"),
                    "nFeatures": dataset.get("nFeatures"),

                    "status": dataset.get("status"),
                    "generatedAt": dataset.get("generatedAt"),
                    "version": dataset.get("version"),
                }

                # Keep complex metadata as JSON strings so the CSV remains usable.
                for complex_col in [
                    "themes",
                    "spatialScope",
                    "temporalScope",
                ]:
                    value = dataset.get(complex_col)
                    row[complex_col] = json.dumps(
                        _make_json_serializable(value),
                        ensure_ascii=False,
                    )

                rows.append(row)

    return pd.DataFrame(rows)


def export_step1_candidate_tables(
    progressive_results_ref_spatial: Dict[str, Dict[str, List[Dict[str, Any]]]],
    output_dir: Path,
) -> None:
    """
    Export Step 1 candidate dataset details.

    Files:
      - step1_candidate_datasets_all_stages.csv
      - step1_candidate_datasets_after_ref_spatial.csv
      - step1_candidate_datasets_by_stage/<need_id>_<stage>.csv
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_candidates = flatten_step1_candidate_datasets(
        progressive_results_ref_spatial
    )

    _safe_to_csv(
        df_candidates,
        output_dir / "step1_candidate_datasets_all_stages.csv",
    )

    if not df_candidates.empty and "filtering_stage" in df_candidates.columns:
        df_final_candidates = df_candidates[
            df_candidates["filtering_stage"] == "after_ref_spatial"
        ].copy()

        _safe_to_csv(
            df_final_candidates,
            output_dir / "step1_candidate_datasets_after_ref_spatial.csv",
        )

    by_stage_dir = output_dir / "step1_candidate_datasets_by_stage"
    by_stage_dir.mkdir(parents=True, exist_ok=True)

    for need_id, stages in (progressive_results_ref_spatial or {}).items():
        for stage_name, datasets in (stages or {}).items():
            df_stage = flatten_step1_candidate_datasets({
                need_id: {
                    stage_name: datasets
                }
            })

            safe_need = str(need_id).replace("/", "_").replace(" ", "_")
            safe_stage = str(stage_name).replace("/", "_").replace(" ", "_")

            _safe_to_csv(
                df_stage,
                by_stage_dir / f"{safe_need}_{safe_stage}.csv",
            )
    

def export_our_method_outputs(
    state,
    output_dir=Path("our_method_outputs"),
):
    """
    Export outputs of the proposed metadata-driven method.

    Exported outputs:
      - Step 1 filtering counts
      - Step 2 extraction logs
      - Step 2 positive extraction logs
      - Step 3 alignment logs
      - Step 3 summary
      - Step 3 view-aligned results for each need-view pair
      - timing information
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # Step 1 outputs
    # ------------------------------------------------------------
    _safe_to_csv(
        state.get("filtering_counts_ref_spatial", pd.DataFrame()),
        output_dir / "step1_filtering_counts_ref_spatial.csv",
    )

    export_step1_candidate_tables(
        progressive_results_ref_spatial=state.get(
            "progressive_results_ref_spatial",
            {},
        ),
        output_dir=output_dir,
    )

    # ------------------------------------------------------------
    # Step 2 outputs
    # ------------------------------------------------------------
    _safe_to_csv(
        state.get("df_extraction_logs", pd.DataFrame()),
        output_dir / "step2_extraction_logs_all.csv",
    )

    _safe_to_csv(
        state.get("df_extraction_logs_positive", pd.DataFrame()),
        output_dir / "step2_extraction_logs_positive.csv",
    )

    if "df_step2_summary" in state:
        _safe_to_csv(
            state.get("df_step2_summary", pd.DataFrame()),
            output_dir / "step2_summary.csv",
        )

    if "df_step2_summary_positive" in state:
        _safe_to_csv(
            state.get("df_step2_summary_positive", pd.DataFrame()),
            output_dir / "step2_summary_positive.csv",
        )

    # ------------------------------------------------------------
    # Step 3 outputs
    # ------------------------------------------------------------
    _safe_to_csv(
        state.get("df_alignment_logs_positive", pd.DataFrame()),
        output_dir / "step3_alignment_logs_positive.csv",
    )

    _safe_to_csv(
        state.get("df_step3_summary_positive", pd.DataFrame()),
        output_dir / "step3_summary_positive.csv",
    )

    # Also export non-positive/main Step 3 outputs if they exist.
    _safe_to_csv(
        state.get("df_alignment_logs", pd.DataFrame()),
        output_dir / "step3_alignment_logs.csv",
    )

    _safe_to_csv(
        state.get("df_step3_summary", pd.DataFrame()),
        output_dir / "step3_summary.csv",
    )

    # ------------------------------------------------------------
    # Step 3 view results for each need-view pair
    # ------------------------------------------------------------
    view_results = (
        state.get("all_view_results_positive")
        or state.get("all_view_results")
        or {}
    )

    view_results_dir = output_dir / "step3_view_results"
    view_results_dir.mkdir(parents=True, exist_ok=True)

    for key, df_view in view_results.items():
        if not isinstance(key, tuple) or len(key) != 2:
            file_stem = str(key).replace("/", "_").replace(" ", "_")
        else:
            need_id, view_id = key
            file_stem = f"{need_id}_{view_id}"

        _safe_to_csv(
            df_view,
            view_results_dir / f"{file_stem}.csv",
        )

    # ------------------------------------------------------------
    # Metadata / timing outputs
    # ------------------------------------------------------------
    timing_payload = {
        "timing": state.get("timing", {}),
        "timing_by_need": state.get("timing_by_need", {}),
        "timing_agg": {
            f"{k[0]}::{k[1]}" if isinstance(k, tuple) else str(k): v
            for k, v in state.get("timing_agg", {}).items()
        },
    }

    with open(output_dir / "timing.json", "w", encoding="utf-8") as f:
        json.dump(
            _make_json_serializable(timing_payload),
            f,
            ensure_ascii=False,
            indent=2,
        )

    # ------------------------------------------------------------
    # Compact manifest
    # ------------------------------------------------------------
    manifest = {
        "step1_filtering_counts_rows": len(
            state.get("filtering_counts_ref_spatial", pd.DataFrame())
        ),
        "step2_extraction_logs_rows": len(
            state.get("df_extraction_logs", pd.DataFrame())
        ),
        "step2_positive_extraction_logs_rows": len(
            state.get("df_extraction_logs_positive", pd.DataFrame())
        ),
        "step3_alignment_logs_rows": len(
            state.get("df_alignment_logs_positive", pd.DataFrame())
        ),
        "step3_summary_rows": len(
            state.get("df_step3_summary_positive", pd.DataFrame())
        ),
        "step3_view_result_count": len(view_results),
    }

    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            manifest,
            f,
            ensure_ascii=False,
            indent=2,
        )

    return output_dir


# ============================================================
# End of module
# ============================================================


