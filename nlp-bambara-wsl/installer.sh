#!/usr/bin/env bash
# Installation du projet nlp-bambara sous Ubuntu (une seule fois).
# Lancement :  bash installer.sh
set -e
cd "$(dirname "$(readlink -f "$0")")"

echo "============================================================"
echo "  Installation du projet nlp-bambara (Ubuntu)"
echo "============================================================"

# Un dossier sous /mnt (disque Windows monte) est lent et casse parfois les liens.
case "$PWD" in
  /mnt/*)
    echo
    echo "ATTENTION : le projet est sur un disque monte ($PWD)."
    echo "Copie-le plutot dans ton dossier personnel, par exemple :"
    echo "    cp -r \"$PWD\" ~/nlp-bambara-wsl && cd ~/nlp-bambara-wsl"
    read -r -p "Continuer quand meme ? (o/N) " rep
    [ "$rep" = "o" ] || [ "$rep" = "O" ] || exit 1
    ;;
esac

# 1. Python : 3.12 s'il est installe, sinon le python3 du systeme (3.10+).
if command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="python3.12"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "ERREUR : Python 3 est introuvable."
  echo "Installe : sudo apt install -y python3 python3-venv python3-pip"
  exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "ERREUR : Python 3.10 ou plus est requis."
  "$PYTHON_BIN" --version
  exit 1
fi

"$PYTHON_BIN" --version
PY_MM="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"

if ! "$PYTHON_BIN" -c "import venv, ensurepip" >/dev/null 2>&1; then
  echo "ERREUR : le module venv ou ensurepip manque."
  echo "Installe : sudo apt install -y python${PY_MM}-venv"
  echo "(ou : sudo apt install -y python3-venv)"
  exit 1
fi

# Recréer le venv s'il utilise une autre version de Python
if [ -x ".venv/bin/python" ] &&
   ! .venv/bin/python -c "import sys; raise SystemExit(0 if '%d.%d' % sys.version_info[:2] == '$PY_MM' else 1)"; then
  echo "L'environnement existant n'utilise pas Python ${PY_MM}."
  echo "Suppression de l'ancien environnement .venv ..."
  rm -rf .venv
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Creation de l'environnement virtuel .venv avec Python ${PY_MM} ..."
  "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
mkdir -p "$HOME/.cache/pip-tmp"
export TMPDIR="$HOME/.cache/pip-tmp"


python -m pip install --upgrade pip

# 3. Version de PyTorch (le pilote NVIDIA s'installe dans Ubuntu)
echo
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "GPU NVIDIA visible :"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  DEFAULT=1
else
  echo "nvidia-smi ne repond pas : aucun GPU NVIDIA utilisable pour l'instant."
  echo "(Si tu as une carte NVIDIA : sudo ubuntu-drivers install, puis redemarre.)"
  DEFAULT=3
fi
echo
echo "Quelle version de PyTorch installer ?"
echo "   1 = Carte NVIDIA courante : GTX 16xx, RTX 20, 30 ou 40 (dont RTX 2050)"
echo "   2 = Carte NVIDIA tres recente : RTX 50"
echo "   3 = Pas de NVIDIA, ou je ne sais pas : processeur, plus lent"
read -r -p "Ton choix (1, 2 ou 3) [${DEFAULT}] : " CHOICE
CHOICE="${CHOICE:-$DEFAULT}"
case "$CHOICE" in
  3) INDEX="cpu" ;;
  2) INDEX="cu128" ;;
  *) INDEX="cu126" ;;
esac

echo
echo "Installation de PyTorch depuis https://download.pytorch.org/whl/${INDEX}"
echo "Gros telechargement, plusieurs minutes, ne ferme pas le terminal."
pip install torch --index-url "https://download.pytorch.org/whl/${INDEX}"

# 4. Le reste
echo
echo "Installation des autres bibliotheques ..."
pip install -r requirements.txt

# 5. Verification
echo
python -X utf8 verifier_installation.py || true
echo
echo "Installation terminee. Etape suivante : bash lancer_jupyter.sh"
