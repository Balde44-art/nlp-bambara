"""Compare Bambara reference and LoRA translations with Daba's analyzer."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import beni
from daba.mparser import DictLoader, GrammarLoader, Processor, Tokenizer


PROJECT = Path(__file__).resolve().parent.parent
INPUT = PROJECT / "nlp-bambara-wsl/results/predictions_final_test.tsv"
OUTPUT = Path(__file__).resolve().parent / "results"
RUNTIME = Path("/tmp/sebeni-bambara-analyzer-daba-runtime")


def format_gloss(gloss: object) -> str:
    """Serialize a gloss and any nested morphemes for the detail report."""
    form = getattr(gloss, "form", "")
    ps = ",".join(getattr(gloss, "ps", ()) or ())
    meaning = getattr(gloss, "gloss", "")
    morphemes = getattr(gloss, "morphemes", ()) or ()
    value = f"{form}:{ps}:{meaning}"
    if morphemes:
        value += "[" + ";".join(format_gloss(m) for m in morphemes) + "]"
    return value


def create_processor() -> Processor:
    data = Path(beni.__file__).parent / "data"
    baseline = data / "baselines/bam"
    RUNTIME.mkdir(parents=True, exist_ok=True)

    dictionary = DictLoader(runtimedir=str(RUNTIME))
    dictionary.addfile(str(baseline / "baseline.dict"))

    grammar = GrammarLoader(runtimedir=str(RUNTIME))
    grammar.load(str(baseline / "baseline.gram"))

    return Processor(
        dictloader=dictionary,
        grammarloader=grammar,
        tokenizer=Tokenizer(),
    )


def analyze(processor: Processor, text: str | None):
    stats: Counter[str] = Counter()
    unknown_words: set[str] = set()
    nonbamana_words: set[str] = set()
    details: list[dict[str, object]] = []

    if not (text or "").strip():
        return stats, unknown_words, nonbamana_words, details

    result = processor.parse([text.strip()])
    for paragraph in result:
        for sentence in paragraph:
            for token in sentence[1]:
                if getattr(token, "type", None) != "w":
                    continue

                word = str(token.token)
                stage = str(token.stage)
                glosses = getattr(token, "glosslist", []) or []
                count = len(glosses)
                stats["total"] += 1

                if stage in {"0", "1", "2", "3", "4", "5"}:
                    stats["analysed_0_5"] += 1
                elif stage == "6":
                    stats["nonbamana_6"] += 1
                    nonbamana_words.add(word.casefold())
                elif stage == "-1":
                    stats["unknown"] += 1
                    unknown_words.add(word.casefold())
                elif stage == "tokenizer":
                    # Daba emits Cardinal tokens with this stage; they are not
                    # lexical analyses and should not be counted as unknown.
                    stats["numeric"] += 1
                else:
                    stats["other"] += 1

                if stage == "0":
                    stats["stage_0"] += 1
                elif stage in {"1", "2", "3", "4", "5"}:
                    stats["morphology_1_5"] += 1
                if count > 1:
                    stats["ambiguous"] += 1

                details.append({
                    "word": word,
                    "stage": stage,
                    "analyses": count,
                    "interpretations": " | ".join(format_gloss(g) for g in glosses),
                })

    return stats, unknown_words, nonbamana_words, details


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    processor = create_processor()
    totals = {side: Counter() for side in ("bam", "lora")}
    distinct_unknown = {side: set() for side in ("bam", "lora")}
    distinct_nonbamana = {side: set() for side in ("bam", "lora")}

    with INPUT.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        required = {"bam", "lora"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Colonnes attendues : {required}. Trouvées : {reader.fieldnames}")

        with (OUTPUT / "token_analysis.tsv").open("w", encoding="utf-8", newline="") as token_file, \
             (OUTPUT / "row_comparison.tsv").open("w", encoding="utf-8", newline="") as row_file:
            token_writer = csv.DictWriter(
                token_file,
                fieldnames=["row", "side", "word", "stage", "analyses", "interpretations"],
                delimiter="\t",
            )
            row_writer = csv.DictWriter(
                row_file,
                fieldnames=[
                    "row", "side", "total", "stage_0", "morphology_1_5",
                    "nonbamana_6", "numeric", "unknown", "ambiguous", "coverage_0_5_percent",
                ],
                delimiter="\t",
            )
            token_writer.writeheader()
            row_writer.writeheader()

            row_count = 0
            for row_count, record in enumerate(reader, start=1):
                for side in ("bam", "lora"):
                    stats, unknown, nonbamana, details = analyze(processor, record.get(side, ""))
                    totals[side].update(stats)
                    distinct_unknown[side].update(unknown)
                    distinct_nonbamana[side].update(nonbamana)

                    total = stats["total"]
                    coverage = 100 * stats["analysed_0_5"] / total if total else 0
                    row_writer.writerow({
                        "row": row_count,
                        "side": side,
                        "total": total,
                        "stage_0": stats["stage_0"],
                        "morphology_1_5": stats["morphology_1_5"],
                        "nonbamana_6": stats["nonbamana_6"],
                        "numeric": stats["numeric"],
                        "unknown": stats["unknown"],
                        "ambiguous": stats["ambiguous"],
                        "coverage_0_5_percent": round(coverage, 2),
                    })
                    for item in details:
                        token_writer.writerow({"row": row_count, "side": side, **item})

    with (OUTPUT / "summary.tsv").open("w", encoding="utf-8", newline="") as summary_file:
        writer = csv.writer(summary_file, delimiter="\t")
        writer.writerow(["indicateur", "bam", "lora"])
        for label, key in [
            ("Nombre de mots", "total"),
            ("Analyses étapes 0 à 5", "analysed_0_5"),
            ("Étape 0", "stage_0"),
            ("Morphologie étapes 1 à 5", "morphology_1_5"),
            ("Nonbamana étape 6", "nonbamana_6"),
            ("Nombres traités par le tokenizer", "numeric"),
            ("Sans analyse", "unknown"),
            ("Mots ambigus", "ambiguous"),
        ]:
            writer.writerow([label, totals["bam"][key], totals["lora"][key]])
        for side in ("bam", "lora"):
            total = totals[side]["total"]
            coverage = 100 * totals[side]["analysed_0_5"] / total if total else 0
            writer.writerow([f"Couverture étapes 0-5 (%) - {side}", round(coverage, 2), ""])
        writer.writerow(["Mots inconnus distincts - bam", len(distinct_unknown["bam"]), ""])
        writer.writerow(["Mots inconnus distincts - lora", len(distinct_unknown["lora"]), ""])
        writer.writerow(["Formes nonbamana distinctes - bam", len(distinct_nonbamana["bam"]), ""])
        writer.writerow(["Formes nonbamana distinctes - lora", len(distinct_nonbamana["lora"]), ""])

    print("Analyse terminée.")
    print("Nombre de lignes traitées :", row_count)
    print("Résultats enregistrés dans :", OUTPUT)
    print(" - summary.tsv")
    print(" - row_comparison.tsv")
    print(" - token_analysis.tsv")


if __name__ == "__main__":
    main()
