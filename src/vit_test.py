from __future__ import annotations

import argparse

from utils import load_config


def _get_symptom_unc_mode(cfg: dict, symptom_key: str) -> str:
    from vit_multilabel_utils import resolve_symptom_cfg
    s_cfg = resolve_symptom_cfg(cfg, symptom_key)
    return s_cfg.get("uncertainty", {}).get("mode", "none").lower()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test ViT / ViT-SVGP model")
    parser.add_argument(
        "--symptom", type=str, default=None,
        help="Symptom key (e.g. LD, ANRS). Omit to test the binary glaucoma model."
    )
    parser.add_argument(
        "--config", dest="config_path", type=str, default=None,
        help="Path to configs.yaml"
    )
    args = parser.parse_args()

    cfg = load_config(args.config_path)

    if args.symptom:
        symptom_key = args.symptom.strip().upper()
        unc_mode = _get_symptom_unc_mode(cfg, symptom_key)

        if unc_mode == "svgp":
            from uncertainty import test_svgp_symptom
            results = test_svgp_symptom(symptom_key, config_path=args.config_path)
        else:
            # Standard (non-SVGP) symptom model – delegates to vit_multilabel_test
            from vit_multilabel_test import evaluate_symptom
            results = evaluate_symptom(symptom_key, config_path=args.config_path)
    else:
        # Binary glaucoma model (ensemble / svgp / plain)
        from test_utils import test_model
        results = test_model("vit", config_path=args.config_path)

    print("\n=== Test Results ===")
    for key, val in results.items():
        if isinstance(val, dict) and "metrics" in val:
            m = val["metrics"]
            auc_pr  = m.get("auc_pr",  "N/A")
            auc_roc = m.get("auc_roc", "N/A")
            f1      = m.get("f1",      "N/A")
            thr     = val.get("threshold", "N/A")
            print(f"  [{key}]  thr={thr:.3f}  AUC-PR={auc_pr:.4f}  AUC-ROC={auc_roc:.4f}  F1={f1:.4f}"
                  if isinstance(auc_pr, float) else f"  [{key}]: {val}")
        else:
            print(f"  {key}: {val}")
