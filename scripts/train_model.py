from argparse import ArgumentParser
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasao_escolar.config import PROCESSED_DATA_DIR
from evasao_escolar.model import evaluate_baselines, save_model, train_final_model
from evasao_escolar.sample_data import make_sample_dataset


def parse_args():
    parser = ArgumentParser(description="Treina modelos de previsao de evasao escolar.")
    parser.add_argument(
        "--dados",
        default=str(PROCESSED_DATA_DIR / "amostra_evasao.csv"),
        help="CSV com as features e a coluna evadido.",
    )
    parser.add_argument("--modelo", default="random_forest", choices=["random_forest", "logistic_regression", "xgboost"])
    parser.add_argument("--sem-smote", action="store_true", help="Desativa SMOTE no modelo final.")
    return parser.parse_args()


def load_or_create_dataset(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    df = make_sample_dataset()
    df.to_csv(path, index=False)
    return df


def main() -> None:
    args = parse_args()
    df = load_or_create_dataset(Path(args.dados))

    print("Resultados baseline:")
    for result in evaluate_baselines(df):
        print(
            f"- {result.name}: acuracia={result.accuracy:.3f}, "
            f"f1={result.f1_score:.3f}, auc_roc={result.auc_roc:.3f}"
        )

    model = train_final_model(df, model_name=args.modelo, use_smote=not args.sem_smote)
    model_path = save_model(model)
    print(f"Modelo final salvo em {model_path}")


if __name__ == "__main__":
    main()
