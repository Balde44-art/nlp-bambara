"""Invoke a separately installed Sɛbɛni model for Bambara analysis."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bambara-analyze",
        description="Submit a Bambara sentence to a configured Sɛbɛni model.",
    )
    parser.add_argument("--config", required=True, type=Path, help="Sɛbɛni config.yaml")
    parser.add_argument("--text", required=True, help="Bambara sentence to analyze")
    parser.add_argument("--lang", default="bam", help="Sɛbɛni language code (default: bam)")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum generated tokens (default: 512)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    executable = shutil.which("sebeni")
    if executable is None:
        print(
            "Erreur : la commande 'sebeni' est introuvable. Installe Sɛbɛni "
            "dans l'environnement actif en suivant sa documentation.",
            file=sys.stderr,
        )
        return 127
    if not args.config.is_file():
        print(f"Erreur : fichier de configuration introuvable : {args.config}", file=sys.stderr)
        return 2
    if args.max_new_tokens < 1:
        print("Erreur : --max-new-tokens doit être supérieur à zéro.", file=sys.stderr)
        return 2

    command = [
        executable,
        "generate",
        "-c",
        str(args.config),
        "--prompt",
        args.text,
        "--lang",
        args.lang,
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    try:
        return subprocess.run(command, check=False).returncode
    except OSError as exc:
        print(f"Erreur lors du lancement de Sɛbɛni : {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
