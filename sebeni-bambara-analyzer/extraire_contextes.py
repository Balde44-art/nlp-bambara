import csv
from collections import defaultdict
from pathlib import Path

ANALYSIS = Path("results/token_analysis.tsv")
PREDICTIONS = Path.home() / "Documents/nlp-bambara/nlp-bambara-wsl/results/predictions_final_test.tsv"
OUTPUT = Path("results/unknown_contexts.tsv")

targets = {
    "ki", "yi", "yu", "no",
    "perezidan", "federason", "miliyon"
}

rows = defaultdict(set)

with ANALYSIS.open(encoding="utf-8-sig", newline="") as f:
    for item in csv.DictReader(f, delimiter="\t"):
        if (
            item["side"] == "lora"
            and item["stage"] == "-1"
            and item["word"].casefold() in targets
        ):
            rows[item["row"]].add(item["word"])

with PREDICTIONS.open(encoding="utf-8-sig", newline="") as source:
    reader = csv.DictReader(source, delimiter="\t")

    with OUTPUT.open("w", encoding="utf-8", newline="") as dest:
        fields = ["ligne", "formes_inconnues", "fr", "bam", "lora"]
        writer = csv.DictWriter(dest, fieldnames=fields, delimiter="\t")
        writer.writeheader()

        for index, record in enumerate(reader, start=1):
            key = str(index)
            if key in rows:
                writer.writerow({
                    "ligne": index,
                    "formes_inconnues": ", ".join(sorted(rows[key])),
                    "fr": record.get("fr", ""),
                    "bam": record.get("bam", ""),
                    "lora": record.get("lora", ""),
                })

print("Phrases extraites :", len(rows))
print("Fichier créé :", OUTPUT)
