from __future__ import annotations

import argparse
from vit_multilabel_train_utils import train_vit_multilabel, train_vit_multilabel_symptom


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Train ViT multilabel models")
	parser.add_argument("--symptom", "--sintoma", dest="symptom", help="Symptom code (e.g., DH)")
	parser.add_argument("--config", dest="config_path", help="Path to configs.yaml")
	args = parser.parse_args()

	if args.symptom:
		train_vit_multilabel_symptom(args.symptom, config_path=args.config_path)
	else:
		train_vit_multilabel(config_path=args.config_path)
