from argparse import ArgumentParser
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasao_escolar.config import PROCESSED_DATA_DIR
from evasao_escolar.data import infer_evasion_target, read_censo_chunks


def parse_args():
    parser = ArgumentParser(description="Monta a base de treino cruzando Censo Escolar 2022 e 2023.")
    parser.add_argument("--censo-2022", required=True, help="CSV bruto ou filtrado do Censo Escolar 2022.")
    parser.add_argument("--censo-2023", required=True, help="CSV bruto ou filtrado do Censo Escolar 2023.")
    parser.add_argument("--saida", default=str(PROCESSED_DATA_DIR / "evasao_treino.csv"))
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--sep", default=";")
    parser.add_argument("--encoding", default="latin1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    base_2022 = read_censo_chunks(
        args.censo_2022,
        chunksize=args.chunksize,
        sep=args.sep,
        encoding=args.encoding,
    )
    base_2023 = read_censo_chunks(
        args.censo_2023,
        chunksize=args.chunksize,
        sep=args.sep,
        encoding=args.encoding,
    )
    dataset = infer_evasion_target(base_2022, base_2023)
    dataset.to_csv(args.saida, index=False)

    print(f"Base final salva em {args.saida}")
    print(dataset["evadido"].value_counts(normalize=True).rename("proporcao"))


if __name__ == "__main__":
    main()
