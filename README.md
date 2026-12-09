# nlp-bambara — traduction et détection de langue français ↔ bambara

Projet d'apprentissage du NLP, prévu pour tourner **directement sous Ubuntu** (testé sur Ubuntu 26.10) :

- un **détecteur de langue** (français, anglais, bambara et six langues voisines) ;
- un **traducteur français ↔ bambara** basé sur NLLB-200, avec fine-tuning LoRA pour le sens français → bambara ;
- des **données supplémentaires** (Bayelemabaga) et une comparaison d'adaptateurs ;
- une **synthèse vocale** en bambara ;
- une **interface web** pour utiliser le traducteur.

Le code est dans le dossier `nlp-bambara-wsl/` (nom hérité de l'ancienne installation WSL). Toutes les commandes ci-dessous se lancent **depuis ce dossier**, dans un terminal Ubuntu.

Les notebooks restent réglés pour une **carte NVIDIA de 4 Go** (mode économe automatique sous 6 Go). Sans carte NVIDIA, les notebooks 01, 02 et 07 passent ; la traduction et l'entraînement sont beaucoup plus lents, et le fine-tuning du notebook 05 n'est pas réaliste sur processeur.

## 1. Les notebooks

| N° | Fichier | À quoi il sert | GPU NVIDIA ? |
|---|---|---|---|
| 01 | `01_exploration_donnees` | Télécharger et nettoyer le corpus MAFAND-MT | non |
| 02 | `02_detection_langue` | Détecteur de langue (9 langues) | non |
| 03 | `03_traduction_nllb_baseline` | Mesurer NLLB-200 tel quel | recommandé |
| 05 | `05_finetuning` | Fine-tuning LoRA français → bambara | **indispensable** |
| 04 | `04_evaluation` | Score final et analyse d'erreurs (après le 05) | recommandé |
| 06 | `06_interface_gradio` | Interface web de traduction | recommandé |
| 07 | `07_plus_de_donnees` | Ajouter le corpus Bayelemabaga (~47 000 paires) | non |
| 08 | `08_comparer_adaptateurs` | Comparer les adaptateurs (presse et hors presse) | recommandé |
| 09 | `09_kumatigi` | Ajouter un échantillon Kumatigi filtré au mélange d’entraînement | facultatif |
| 08 | `08_synthese_vocale` | Texte bambara → voix, puis traduction → voix | facultatif pour la voix seule |

**Parcours de base : 01 → 02 → 03 → 05 → 04 → 06.**

**Données en plus (facultatif) : 07 → 05 (avec `train_plus_….tsv`) → 08 comparer. Pour Kumatigi : 07 → 09 → 05 → 08.** La synthèse vocale se fait après un traducteur qui fonctionne.

---

## 2. Carte de 4 Go

Le mode **économe** (`LOW_VRAM`) s'active tout seul quand la carte a moins de 6 Go :

- le modèle de base, gelé pendant l'entraînement, est gardé en **demi-précision** (1,2 Go au lieu de 2,4 Go) ;
- le **gradient checkpointing** recalcule certains résultats au lieu de les stocker ;
- **1 phrase à la fois**, accumulée sur 16 (le lot effectif reste 16) ;
- le modèle est converti en demi-précision **avant** d'être envoyé sur la carte ;
- avant l'évaluation du notebook 05, le matériel d'entraînement est libéré ;
- l'interface (notebook 06 et `app/demo_gradio.py`) ne charge qu'**un seul** modèle.

Ferme les autres programmes qui utilisent la carte. Voir la section 7 si une erreur `CUDA out of memory` apparaît.

Sur cette machine (environ 7 Go de mémoire vive), le chargement de NLLB peut être tué par le système si trop d'applications sont ouvertes. Ferme le navigateur et les autres notebooks avant de charger le modèle.

---

## 3. Prérequis

- **Ubuntu** avec un terminal (26.10 convient).
- **Python 3.10 ou plus**, avec `venv`. Ubuntu 26.10 fournit Python 3.14 : `installer.sh` l'utilise s'il n'y a pas de Python 3.12 à côté.
- **Pilote NVIDIA** seulement si tu as une carte NVIDIA. Il s'installe **dans Ubuntu**, pas via un pilote Windows. Après installation, `nvidia-smi` doit afficher la carte.
- **Disque** : environ 12 Go libres (le modèle NLLB pèse environ 2,5 Go au premier téléchargement).
- **Mémoire vive** : environ 7 Go suffisent pour charger le modèle si le reste du système est calme.

---

## 4. Installation (une seule fois)

Dans un terminal, place-toi dans le dossier du code :

```bash
cd ~/Documents/nlp-bambara/nlp-bambara-wsl
```

(Adapte le chemin si le dépôt n'est pas dans `Documents`.)

**Paquets système :**

```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip unzip zip
```

**Carte NVIDIA (si tu en as une) :**

```bash
sudo ubuntu-drivers install
```

Redémarre, puis vérifie avec `nvidia-smi`.

**Installer le projet :**

```bash
bash installer.sh
```

Le script crée `.venv` et demande la version de PyTorch :

| Choix | Quand |
|---|---|
| 1 | Carte courante : GTX 16xx, RTX 20, 30 ou 40 (dont RTX 2050). Proposé par défaut si `nvidia-smi` répond. |
| 2 | Carte très récente : RTX 50 |
| 3 | Pas de NVIDIA, ou pilote absent : processeur, plus lent |

Compte plusieurs minutes. À la fin, la vérification doit afficher `Tout est pret`.

---

## 5. Utilisation

Toujours depuis `nlp-bambara-wsl/` :

| Commande | Effet |
|---|---|
| `bash verifier_installation.sh` | Vérifie Python, bibliothèques, GPU et mémoire vidéo libre |
| `bash lancer_tests.sh` | Tests du détecteur de langue |
| `bash etat_gpu.sh` | Mémoire vidéo et noyaux Jupyter encore ouverts |
| `bash etat_gpu.sh --liberer` | Arrête ces noyaux et libère la mémoire vidéo |
| `bash lancer_jupyter.sh` | JupyterLab sur `http://127.0.0.1:8888/lab?token=...` |
| `bash lancer_interface.sh` | Interface de traduction sur `http://127.0.0.1:7860` |

**Déroulé :**

1. `bash verifier_installation.sh` puis `bash lancer_tests.sh`.
2. `bash lancer_jupyter.sh`, ouvrir l'adresse dans le navigateur, dossier `notebooks`.
3. **01** puis **02** : cellules une par une (`Maj + Entrée`).
4. **03** : mesure NLLB tel quel. Ensuite, menu **Kernel → Shut Down Kernel**.
5. **05**, d'abord un essai court : dans « 5. Régler les paramètres », mets temporairement `EPOCHS = 1` et `TRAIN_SUBSET = 200`. Si aucune erreur `CUDA out of memory` n'apparaît, remets `EPOCHS = 4` et `TRAIN_SUBSET = None if device == "cuda" else 64`, **Kernel → Restart Kernel**, puis lance le vrai entraînement.
6. Pendant l'entraînement, `nvidia-smi` dans un second terminal : la mémoire doit rester sous la taille de la carte.
7. **04** après avoir fermé le noyau du 05.
8. **06**, ou `bash lancer_interface.sh` après avoir fermé JupyterLab (`Ctrl+C` deux fois).

**Un seul notebook chargé à la fois** sur une carte de 4 Go. Chaque noyau Jupyter garde son modèle en mémoire tant qu'il n'est pas arrêté.

**Reprendre un autre jour :**

```bash
cd ~/Documents/nlp-bambara/nlp-bambara-wsl
bash lancer_jupyter.sh
```

**Plus de données.** Le notebook 07 produit `data/processed/train_plus_<N>.tsv`. Dans le notebook 05, pointe `TRAIN_FILE` vers ce fichier (ou `donnees_supplementaires.tsv`, colonnes `fr` et `bam`). Pour enchaîner un second entraînement, `INIT_ADAPTER` peut reprendre un adaptateur déjà dans `models/`. Le notebook 08 (`08_comparer_adaptateurs`) compare ensuite ces adaptateurs sur la presse MAFAND et hors presse.

---

## 6. Plan B : notebook 05 sur Google Colab

Si l'entraînement ne tient pas sur la carte :

1. Depuis le dossier du projet : `zip -r colab_05.zip src data/processed results/metrics.csv results/predictions_nllb_baseline.tsv`
2. Mets `colab_05.zip` dans un dossier **`nlp-bambara`** de Google Drive.
3. Sur Colab : importe `notebooks/05_finetuning.ipynb`, choisis **T4 GPU**, exécute les cellules dans l'ordre. La cellule 0 monte le Drive. L'adaptateur est copié dans le Drive.
4. Télécharge le dossier d'adaptateur (`nllb-fr-bam-lora` ou le nom choisi) et place-le dans `models/`. Les notebooks 04, 06 et 08 fonctionnent ensuite sur Ubuntu.

---

## 7. Problèmes courants

| Symptôme | Cause probable | Solution |
|---|---|---|
| `CUDA out of memory` | Mémoire vidéo prise par un noyau ou un autre programme | `bash etat_gpu.sh --liberer`, ferme le navigateur, relance le notebook depuis la première cellule |
| `CUDA out of memory` malgré tout | 4 Go trop justes | Dans les paramètres du 05 : `MAX_LEN = 96`, puis `LORA_R = 16` et `LORA_ALPHA = 32`. Sinon, Colab (section 6) |
| « Mémoire vidéo libre : < 3 Go » | Un noyau ou une appli garde la carte | `bash etat_gpu.sh`, puis `--liberer` |
| `Killed` au chargement du modèle | Mémoire vive insuffisante (~7 Go ici) | Ferme navigateur et autres notebooks ; un seul modèle à la fois |
| `nvidia-smi` introuvable | Pilote absent | `sudo ubuntu-drivers install`, redémarrage, puis `nvidia-smi` |
| `bad interpreter: /bin/bash^M` | Fins de ligne Windows dans un `.sh` | `sed -i 's/\r$//' *.sh` |
| `Permission denied` avec `./script.sh` | Droit d'exécution absent | `bash script.sh` |
| `ensurepip is not available` | Paquet venv absent | `sudo apt install -y python3-venv` |
| PyTorch « version PROCESSEUR » avec une NVIDIA | Mauvaise variante installée | `rm -rf .venv`, puis `bash installer.sh`, choix 1 ou 2 |
| « Dossier du projet introuvable » | Jupyter lancé hors du projet | `bash lancer_jupyter.sh` |
| « lance d'abord le notebook XX » | Étape précédente non terminée | Exécuter le notebook indiqué |
| Téléchargement du modèle interrompu | Connexion instable | Relancer la cellule : le téléchargement reprend |
| Échec de `pip install torch` | Roue absente pour cette version de Python | Installer Python 3.12 (`sudo apt install python3.12 python3.12-venv`) et relancer `installer.sh` |

---

## 8. Organisation

```
nlp-bambara-wsl/
├── installer.sh
├── lancer_jupyter.sh
├── lancer_interface.sh
├── verifier_installation.sh
├── verifier_installation.py
├── lancer_tests.sh
├── etat_gpu.sh
├── requirements.txt
├── notebooks/          01 à 09 (deux notebooks numérotés 08)
├── src/langid.py
├── app/demo_gradio.py
├── tests/
├── data/               raw/ et processed/ (train, val, test, train_plus_…)
├── models/             langid.joblib et adaptateurs LoRA (créés par les notebooks)
└── results/            metrics.csv, prédictions, figures, errors_analysis.md
```

À conserver après un entraînement : les dossiers d'adaptateurs dans `models/` et le dossier `results/`.

---

## 9. Licences et limites

- Le corpus **MAFAND-MT** (Masakhane) et le modèle **NLLB-200** (Meta) sont sous licence **CC BY-NC-4.0** : usage non commercial, avec attribution.
- **Bayelemabaga** (RobotsMali) est ajouté par le notebook 07 ; respecte la licence de ce corpus.
- Le code de ce dépôt est sous licence **MIT** (voir `LICENSE`).
- Le corpus fr-bam de presse est petit (environ 3 000 paires). Même avec Bayelemabaga, la traduction automatique doit être relue par un locuteur avant un usage important.
