# Étude descriptive des analyses Daba sur bam et LoRA

## Objet et méthode

Cette étude compare les 1 499 traductions de référence (`bam`) aux sorties du modèle (`lora`) dans `predictions_final_test.tsv`. Les deux colonnes bambara ont été analysées avec le même dictionnaire et le même plan grammatical Bambara de Daba. Les résultats détaillés sont conservés dans `summary.tsv`, `row_comparison.tsv` et `token_analysis.tsv`.

Les étapes 0 à 5 indiquent une analyse lexicale ou morphologique par Daba. L'étape 6 correspond au traitement `nonbamana` et ne prouve pas qu'une forme est un emprunt. `-1` signifie qu'aucune analyse n'a été renvoyée. Les tokens `tokenizer` sont des nombres détectés par le tokenizer et sont comptés séparément.

## Résultats agrégés

| Mesure | Référence `bam` | Sortie `lora` |
|---|---:|---:|
| Tokens-mots, nombres inclus | 34 463 | 32 148 |
| Nombres détectés par le tokenizer | 595 | 626 |
| Tokens analysés aux étapes 0–5 | 32 679 | 30 280 |
| Étape 0 | 28 707 (83,3 %) | 27 042 (84,1 %) |
| Étapes morphologiques 1–5 | 3 972 (11,5 %) | 3 238 (10,1 %) |
| Étape `nonbamana` 6 | 31 (0,09 %) | 122 (0,38 %) |
| Aucune analyse (`-1`) | 1 158 (3,36 %) | 1 120 (3,48 %) |
| Tokens avec plusieurs analyses renvoyées | 23 955 (69,5 %) | 23 024 (71,6 %) |
| Formes distinctes sans analyse | 434 | 451 |
| Formes distinctes à l'étape 6 | 24 | 94 |

En excluant les nombres du dénominateur, la couverture des étapes 0–5 est de **96,49 %** pour `bam` et **96,06 %** pour `lora`. Le résumé brut donne 94,82 % et 94,19 %, car son dénominateur inclut les nombres ; cette version est moins adaptée à une mesure de couverture lexicale.

Les sorties LoRA ont moins de tokens en tout. En comparaison appariée phrase par phrase, les références ont davantage de tokens morphologiques (étapes 1–5) dans 660 phrases, contre 296 où LoRA en a davantage ; 543 sont à égalité. Les références ont une couverture des étapes 0–5 légèrement supérieure, tandis que la proportion sans analyse est proche (3,36 % contre 3,48 %).

## Interprétation et limites

- La forte part de l'étape 0 indique que Daba trouve beaucoup d'analyses de premier niveau ; elle ne confirme pas que le mot convient au sens ou à la grammaire de la phrase.
- La part plus faible des étapes 1–5 pour LoRA indique moins de tokens analysés par ces règles dans ce corpus. Cela ne permet pas de conclure que sa morphologie est moins correcte : Daba peut manquer des variantes et plusieurs analyses peuvent être possibles.
- L'étape 6 regroupe tout ce que le traitement `nonbamana` accepte. Elle peut contenir des noms propres, des mots étrangers, des variantes, du bruit typographique ou des formes non reconnues auparavant ; ce n'est pas un détecteur d'emprunts.
- Les formes souvent sans analyse comprennent des candidats à vérifier, comme `perezidan` (59 occurrences dans `bam`, 79 dans `lora`), `Afiriki` (26 et 28), `miliyon` (0 et 26) et `federason` (0 et 18). Ce ne sont pas des erreurs établies : l'orthographe, les noms propres et la couverture du lexique sont à considérer.
- « Plusieurs analyses » compte les tokens pour lesquels Daba renvoie plusieurs glosses. Ce n'est pas une mesure de l'ambiguïté résolue en contexte.

## Conclusion et suite

Daba analyse lexicalement la grande majorité des tokens dans les deux colonnes. Il met en évidence des différences descriptives de couverture, de recours aux étapes morphologiques et de traitement `nonbamana`, utiles pour sélectionner des phrases à examiner. Ces mesures ne classent pas la qualité globale des traductions et ne remplacent pas BLEU/chrF ni une évaluation humaine du sens, de la grammaire et de l'acceptabilité.

La prochaine étape linguistique est de relire un échantillon équilibré de formes `-1`, de l'étape 6 et de décompositions des étapes 1–5 avec leur contexte phrastique, puis de les annoter comme nom propre, variante orthographique, emprunt, forme bambara valide absente du dictionnaire, erreur probable ou indéterminé.

## Fichiers de révision préparés

- `review_unknown_nonbamana.tsv` : jusqu'à trois contextes par forme et par colonne pour les 1 003 couples catégorie/colonne/formes distincts. Les champs d'annotation humaine sont laissés vides.
- `review_unknown_nonbamana_valide.tsv` : copie du tableau de revue avec 13 exemples LoRA de `no` annotés après validation humaine contextuelle ; les autres occurrences restent non annotées.
- `review_morphology_sample.tsv` : échantillon déterministe de 100 tokens répartis entre les colonnes et les étapes 1–5, avec phrase source, référence, sortie LoRA et analyses imbriquées de Daba. Ce fichier est un échantillon de triage, pas une validation représentative par un locuteur.

## Complément : validations humaines de « no »

Le locuteur a validé comme formulations acceptables en bambara les 13 exemples LoRA ci-dessous. Ils sont annotés `particularite_bambara` dans `review_unknown_nonbamana_valide.tsv`.

Cette validation est **contextuelle** : elle ne signifie pas que toutes les occurrences de la chaîne `no` dans le corpus sont correctes. Elle ne modifie pas non plus la référence orthographique `bam`. Lorsque cette référence emploie une apostrophe (par exemple `N’o tɛ`, `N’a kun ye` ou `K’o yɔrɔw`), cette graphie reste à préserver dans la comparaison.

| Ligne de contexte | Extrait LoRA | Annotation |
|---:|---|---|
| 326 | `No kulu 4 ninnu bɛ na kɛlɛba kɛ ɲɔgɔndan tɔgɔ kama...` | `particularite_bambara` |
| 436 | `No ye walasa ka jamana fanga minɛ, o kɔrɔ ye ko a labɛnnen tɛ baara kama.` | `particularite_bambara` |
| 605 | `Mɔgɔ min bɛ jiginɛ kɛ banki la hali no ye 20% sɔngɔn ye, a bɛ dɔɔnin sɔrɔ.` | `particularite_bambara` |
| 698 | `No ye zuwɛnkalo tile 28 ye, no ye zuwɛnkalo tile tan ni duuru fɔlɔ kɔnɔ.` | `particularite_bambara` |
| 993 | `No yɔrɔw tɛ yen, yɛlɛmani wɛrɛ ta la.` | `particularite_bambara` |
| 1015 | `No ye Mali sɔrɔdasi ye...` | `particularite_bambara` |
| 1209 | `..., no ɲɔgɔnna jɛkulu dɔw ye.` | `particularite_bambara` |
| 1217 | `Kidali jɔyɔrɔ no bɛ to ka kɛ ko gɛlɛn ye halibi...` | `particularite_bambara` |
| 1281 | `... no ka kan.` | `particularite_bambara` |
| 1295 | `Wa no ma kɛ...` | `particularite_bambara` |
| 1324 | `No kɔ, an ka kunnafonidɔnw...` | `particularite_bambara` |
| 1401 | `... no tɛ sisan ye.` | `particularite_bambara` |
| 1446 | `..., no ye Bubakari M. Jalo ye...` | `particularite_bambara` |

L’absence d’une forme dans le lexique ou son signalement comme inconnue par Daba ne suffit pas à conclure à une erreur de traduction. Ces exemples montrent qu’une validation linguistique humaine est nécessaire pour distinguer les particularités acceptables des erreurs potentielles. Les champs français et `bam` n’ont pas été reconstitués lorsqu’ils n’étaient pas disponibles dans le contexte consulté ; ils restent vides plutôt que d’être inventés.
