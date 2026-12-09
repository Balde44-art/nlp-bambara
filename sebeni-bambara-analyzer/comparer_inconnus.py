import csv
from collections import defaultdict
from pathlib import Path

SOURCE = Path("results/token_analysis.tsv")
DESTINATION = Path("results/unknown_forms_comparison.tsv")

# Une entrée par forme normalisée et par corpus
data = {
    "bam": defaultdict(lambda: {"count": 0, "surface": "", "rows": set()}),
    "lora": defaultdict(lambda: {"count": 0, "surface": "", "rows": set()}),
}

if not SOURCE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {SOURCE}")

with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f, delimiter="\t")

    required = {"row", "side", "word", "stage"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"Colonnes manquantes. Colonnes trouvées : {reader.fieldnames}")

    for item in reader:
        side = item["side"].strip()
        stage = item["stage"].strip()
        word = item["word"].strip()

        if side not in data or stage != "-1" or not word:
            continue

        key = word.casefold()
        entry = data[side][key]
        entry["count"] += 1

        if not entry["surface"]:
            entry["surface"] = word

        entry["rows"].add(item["row"])

all_words = set(data["bam"]) | set(data["lora"])

with DESTINATION.open("w", encoding="utf-8", newline="") as f:
    fields = [
        "forme",
        "occurrences_bam",
        "occurrences_lora",
        "difference_lora_moins_bam",
        "categorie",
        "phrases_bam",
        "phrases_lora",
    ]

    writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
    writer.writeheader()

    for key in sorted(
        all_words,
        key=lambda k: (
            data["lora"][k]["count"] - data["bam"][k]["count"]
        ),
        reverse=True,
    ):
        b = data["bam"][key]
        l = data["lora"][key]

        if b["count"] and l["count"]:
            category = "Commun aux deux"
        elif l["count"]:
            category = "Uniquement LoRA"
        else:
            category = "Uniquement référence"

        writer.writerow({
            "forme": l["surface"] or b["surface"],
            "occurrences_bam": b["count"],
            "occurrences_lora": l["count"],
            "difference_lora_moins_bam": l["count"] - b["count"],
            "categorie": category,
            "phrases_bam": ",".join(sorted(b["rows"], key=int)),
            "phrases_lora": ",".join(sorted(l["rows"], key=int)),
        })

print("Comparaison terminée.")
print("Formes inconnues distinctes dans bam :", len(data["bam"]))
print("Formes inconnues distinctes dans lora :", len(data["lora"]))
print("Résultat :", DESTINATION)
