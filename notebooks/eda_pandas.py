"""
EDA на pandas: читает все датасеты и выводит базовую статистику.
Запуск: python notebooks/eda_pandas.py
"""
from pathlib import Path

import pandas as pd

try:
    DATA = Path(__file__).parent.parent / "public_dataset"
except NameError:
    # Запуск из Jupyter/interactive — берём относительный путь от notebooks/
    DATA = Path("..") / "public_dataset"


def describe(name: str, path: Path) -> None:
    df = pd.read_parquet(path)
    print(f"=== {name} ===")
    print(f"shape: {df.shape}")
    print("\ndtypes:")
    print(df.dtypes)
    print("\nnulls:")
    print(df.isna().sum())
    print("\ndescribe:")
    print(df.describe(include="all").T)
    print("\n" + "=" * 50 + "\n")


def main():
    describe("catalog", DATA / "catalog.parquet")
    describe("history", DATA / "history.parquet")
    describe("requests", DATA / "requests.parquet")
    describe("requests_extra", DATA / "requests_extra.parquet")


if __name__ == "__main__":
    main()
