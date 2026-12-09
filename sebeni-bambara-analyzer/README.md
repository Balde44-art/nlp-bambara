# Analyseur morphologique bambara avec Sɛbɛni

Prototype indépendant pour analyser des phrases bambara avec un modèle Sɛbɛni. Ce projet ne remplace pas le traducteur NLLB + LoRA du dépôt parent. Il pourra recevoir sa sortie bambara et afficher une analyse morphologique à côté.

## État actuel

Le prototype fournit une petite commande qui délègue à `sebeni generate` dans un environnement où Sɛbɛni est déjà installé et configuré. Il n'installe ni ne copie Sɛbɛni ou Daba. L'analyse renvoyée est expérimentale : elle ne garantit ni la correction grammaticale ni la qualité d'une traduction, et aucune correction automatique n'est appliquée.

## Prérequis

- Python 3.10 ou plus pour ce projet.
- Une installation séparée de Sɛbɛni, un modèle configuré et une configuration YAML créée par Sɛbɛni.
- Pour préparer un modèle, suivre la documentation Sɛbɛni : créer les données `text`/`lang`, puis lancer `sebeni distill`, `sebeni train` et `sebeni eval`.

Le dépôt Daba utilisé par DabaX est sous GPLv2+. Il n'est pas inclus ici. Vérifier les licences applicables avant toute distribution qui regrouperait plusieurs composants.

## Installation du prototype

Depuis ce dossier, dans un environnement virtuel propre :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

La commande `sebeni` doit être disponible dans l'environnement actif. Configure d'abord un modèle Sɛbɛni selon sa documentation, puis lance :

```bash
bambara-analyze \
  --config ./runs/bam/config.yaml \
  --text "Aw ka kɛnɛ wa?"
```

Pour analyser le texte traduit par NLLB, passe simplement cette phrase bambara avec `--text`. Le prototype transmet la phrase à Sɛbɛni et affiche sa réponse brute.

## Données

Le corpus parallèle du projet parent peut fournir des phrases bambara pour l'expérience. La colonne bambara seule ne fournit toutefois pas les annotations morphologiques nécessaires pour conclure qu'une analyse est correcte. Garder un jeu de phrases relues et annotées par des locuteurs pour vérifier les résultats. Ne pas réutiliser les données sans respecter leurs licences et conditions d'attribution.

## Licence

Le code de ce prototype est sous licence MIT (voir `LICENSE`). Les logiciels, modèles et données installés séparément gardent leurs propres licences.
