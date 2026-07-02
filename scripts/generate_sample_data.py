from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasao_escolar.config import PROCESSED_DATA_DIR
from evasao_escolar.sample_data import make_sample_dataset


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / "amostra_evasao.csv"
    df = make_sample_dataset()
    df.to_csv(output_path, index=False)
    print(f"Amostra salva em {output_path}")
    print(df["evadido"].value_counts(normalize=True).rename("proporcao"))


if __name__ == "__main__":
    main()
