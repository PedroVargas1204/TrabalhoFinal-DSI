"""Baixa o dataset MovieLens do site do GroupLens.

O repositório já inclui o ``ml-latest-small`` em ``data/`` (a licença do
MovieLens permite redistribuição), então este script só é necessário para
baixar de novo ou para testar com outra versão do dataset.

Uso:
    python scripts/download_data.py              # baixa se ainda não existir
    python scripts/download_data.py --force      # baixa mesmo que exista
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
REQUIRED = ("movies.csv", "ratings.csv")


def is_complete(target: Path) -> bool:
    return all((target / name).exists() for name in REQUIRED)


def download(url: str, target: Path) -> None:
    print(f"Baixando {url} ...")
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [m for m in archive.namelist() if m.endswith((".csv", ".txt"))]
        target.mkdir(parents=True, exist_ok=True)
        for member in members:
            name = Path(member).name
            with archive.open(member) as src, open(target / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"  {name}")
    if not is_complete(target):
        raise SystemExit(f"O arquivo baixado não contém {REQUIRED}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--target", default=str(ROOT / "data" / "ml-latest-small"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    target = Path(args.target)
    if is_complete(target) and not args.force:
        print(f"Dataset já presente em {target}. Use --force para baixar de novo.")
        return
    try:
        download(args.url, target)
    except OSError as exc:
        sys.exit(f"Falha ao baixar o dataset: {exc}")
    print(f"Dataset salvo em {target}")


if __name__ == "__main__":
    main()
