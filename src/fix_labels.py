from argparse import ArgumentParser
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "JustRAIGS"
ORIG_CSV = DATA_DIR / "JustRAIGS_Train_labels.csv"
OUT_CSV = DATA_DIR / "JustRAIGS_processed.csv"

SYMPTOMS = ["ANRS", "ANRI", "RNFLDS", "RNFLDI", "BCLVS", "BCLVI", "NVT", "DH", "LD", "LC"]


def _norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower().strip() if ch.isalnum())


def _resolve_column(df: pd.DataFrame, requested: str, required: bool = True) -> Optional[str]:
    if requested in df.columns:
        return requested
    target = _norm(requested)
    for c in df.columns:
        if _norm(c) == target:
            return c
    if required:
        raise KeyError(f"No se encontro la columna requerida: {requested}")
    return None


def _resolve_feature_column(df: pd.DataFrame, feature: str, grader_token: str) -> Optional[str]:
    token_f = _norm(feature)
    token_g = _norm(grader_token)
    matches: List[str] = []
    for c in df.columns:
        cn = _norm(c)
        if token_f in cn and token_g in cn:
            matches.append(c)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        exact = [c for c in matches if _norm(c) in {f"{token_f}{token_g}", f"{token_g}{token_f}"}]
        if len(exact) == 1:
            return exact[0]
        return matches[0]
    return None


def _to_binary_or_nan(v: object) -> float:
    if pd.isna(v):
        return np.nan
    if isinstance(v, str):
        vv = v.strip().lower()
        if vv in {"1", "true", "yes", "y", "present", "pos", "positive"}:
            return 1.0
        if vv in {"0", "false", "no", "n", "absent", "neg", "negative"}:
            return 0.0
    try:
        fv = float(v)
    except Exception:
        return np.nan
    if np.isnan(fv):
        return np.nan
    return 1.0 if fv >= 0.5 else 0.0


def _series_to_binary_or_nan(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    out = pd.Series(np.nan, index=series.index, dtype=np.float32)
    valid_num = numeric.notna()
    out.loc[valid_num] = (numeric.loc[valid_num] >= 0.5).astype(np.float32)
    str_values = series.astype(str).str.strip().str.lower()
    pos = {"1", "true", "yes", "y", "present", "pos", "positive"}
    neg = {"0", "false", "no", "n", "absent", "neg", "negative"}
    remaining = out.isna() & series.notna()
    out.loc[remaining & str_values.isin(pos)] = 1.0
    out.loc[remaining & str_values.isin(neg)] = 0.0
    return out


def _infer_group_id(row: pd.Series, eye_id_col: str, fellow_col: str) -> str:
    fellow = row.get(fellow_col, np.nan)
    eye = row.get(eye_id_col, np.nan)
    if pd.notna(fellow):
        a = str(eye)
        b = str(fellow)
        return "|".join(sorted([a, b]))
    return f"solo|{eye}"


def _build_image_index(data_root: Path) -> Dict[str, str]:
    image_index: Dict[str, str] = {}
    for i in range(6):
        folder = data_root / f"JustRAIGS_Train_{i}" / str(i)
        if not folder.exists():
            continue
        for p in folder.iterdir():
            if not p.is_file():
                continue
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image_index[p.stem] = str(p)
    return image_index


def build_processed(df: pd.DataFrame) -> pd.DataFrame:
    # Resolve column names (best-effort)
    main_label_col = _resolve_column(df, "Final Label")
    eye_id_col = _resolve_column(df, "Eye ID")
    fellow_col = _resolve_column(df, "Fellow Eye ID", required=False) or "Fellow Eye ID"

    # Map main label to target_main
    rg_value = "RG"
    nrg_value = "NRG"
    out = df.copy()
    out[main_label_col] = out[main_label_col].astype(str)
    out["target_main"] = out[main_label_col].str.strip().str.upper().map({rg_value: 1.0, nrg_value: 0.0})
    out["target_main"] = out["target_main"].fillna(0.0)

    # Resolve feature columns per grader
    feat_cols = {"G1": {}, "G2": {}, "G3": {}}
    for feat in SYMPTOMS:
        feat_cols["G1"][feat] = _resolve_feature_column(out, feat, "g1")
        feat_cols["G2"][feat] = _resolve_feature_column(out, feat, "g2")
        feat_cols["G3"][feat] = _resolve_feature_column(out, feat, "g3")

    main_upper = out[main_label_col].astype(str).str.strip().str.upper()
    is_nrg = main_upper == nrg_value
    g1_label = out[_resolve_column(out, "Label G1")]
    g2_label = out[_resolve_column(out, "Label G2")]
    consensus = g1_label.notna() & g2_label.notna() & (g1_label.astype(str) == g2_label.astype(str))
    rg_mask = ~is_nrg

    for feat in SYMPTOMS:
        c1 = feat_cols["G1"][feat]
        c2 = feat_cols["G2"][feat]
        c3 = feat_cols["G3"][feat]

        g1_feat = _series_to_binary_or_nan(out[c1]) if c1 and c1 in out.columns else pd.Series(np.nan, index=out.index)
        g2_feat = _series_to_binary_or_nan(out[c2]) if c2 and c2 in out.columns else pd.Series(np.nan, index=out.index)
        g3_feat = _series_to_binary_or_nan(out[c3]) if c3 and c3 in out.columns else pd.Series(np.nan, index=out.index)

        target = pd.Series(np.nan, index=out.index, dtype=np.float32)
        target.loc[is_nrg] = 0.0

        rr = pd.Series(np.nan, index=out.index, dtype=np.float32)
        both = g1_feat.notna() & g2_feat.notna()
        eq = both & (g1_feat == g2_feat)
        neq = both & (g1_feat != g2_feat)

        cons = consensus & rg_mask
        non_cons = (~consensus) & rg_mask

        rr.loc[cons & eq] = g1_feat.loc[cons & eq]
        rr.loc[cons & neq & g3_feat.notna()] = g3_feat.loc[cons & neq & g3_feat.notna()]
        rr.loc[cons & ~both & g1_feat.notna()] = g1_feat.loc[cons & ~both & g1_feat.notna()]
        rr.loc[cons & ~both & g1_feat.isna() & g2_feat.notna()] = g2_feat.loc[
            cons & ~both & g1_feat.isna() & g2_feat.notna()
        ]

        rr.loc[non_cons & g3_feat.notna()] = g3_feat.loc[non_cons & g3_feat.notna()]
        rr.loc[non_cons & g3_feat.isna() & eq] = g1_feat.loc[non_cons & g3_feat.isna() & eq]
        rr.loc[non_cons & g3_feat.isna() & g1_feat.notna() & g2_feat.isna()] = g1_feat.loc[
            non_cons & g3_feat.isna() & g1_feat.notna() & g2_feat.isna()
        ]
        rr.loc[non_cons & g3_feat.isna() & g1_feat.isna() & g2_feat.notna()] = g2_feat.loc[
            non_cons & g3_feat.isna() & g1_feat.isna() & g2_feat.notna()
        ]

        target.loc[rg_mask] = rr.loc[rg_mask]
        out[f"target_{feat}"] = target

    return out


def generate_processed_csv(input_csv: Path = ORIG_CSV, output_csv: Path = OUT_CSV) -> Path:
    if not input_csv.exists():
        raise FileNotFoundError(f"Archivo original no encontrado: {input_csv}")
    df = pd.read_csv(input_csv, sep=';')

    # Map image paths using index
    image_index = _build_image_index(DATA_DIR)
    eye_id_col = _resolve_column(df, "Eye ID")
    df["image_path"] = df[eye_id_col].astype(str).map(image_index)

    # Drop rows without image_path (old pipeline did this)
    df = df[df["image_path"].notna()].copy()

    # Build targets
    processed = build_processed(df)

    # is_offline_preprocessed default 0 (we don't generate cache here)
    processed["is_offline_preprocessed"] = 0

    # group_id
    processed["group_id"] = processed.apply(lambda r: _infer_group_id(r, eye_id_col, "Fellow Eye ID"), axis=1)

    ordered_cols = list(df.columns) + ["is_offline_preprocessed", "target_main"] + [
        f"target_{symptom}" for symptom in SYMPTOMS
    ] + ["group_id"]
    ordered_cols = [column for column in ordered_cols if column in processed.columns]
    processed = processed[ordered_cols]

    # Save CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_csv, index=False)
    print(f"Saved processed CSV to: {output_csv}")
    return output_csv


def main():
    parser = ArgumentParser(description="Generate JustRAIGS_processed.csv from original labels CSV")
    parser.add_argument("--input", type=Path, default=ORIG_CSV, help="Path to JustRAIGS_Train_labels.csv")
    parser.add_argument("--output", type=Path, default=OUT_CSV, help="Output processed CSV path")
    args = parser.parse_args()
    generate_processed_csv(input_csv=args.input, output_csv=args.output)


if __name__ == "__main__":
    main()
