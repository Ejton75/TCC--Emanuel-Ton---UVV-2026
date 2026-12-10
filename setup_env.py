"""
Cria um ambiente virtual Python e instala as dependências do projeto SSVEP.

Uso:
    python setup_env.py              # cria a pasta .venv e instala tudo (incluindo EEG e DSP)
    python setup_env.py --recreate   # apaga o .venv existente e recria do zero

Funciona em Windows, Linux e macOS (só usa a biblioteca padrão do Python).
"""
import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path

# ----------------------------------------------------------------------------
# CONFIGURAÇÃO  (é aqui que você expande o script)
# ----------------------------------------------------------------------------

# Nome da pasta do ambiente virtual (criada ao lado deste script).
VENV_DIR = Path(__file__).parent / ".venv"

# Dependências OBRIGATÓRIAS do projeto (agora já inclui DSP e EEG para a Cyton).
DEPENDENCIES = [
    "pygame>=2.5",
    "numpy>=1.26",
    "scipy>=1.11",
    "scikit-learn>=1.3",
    "brainflow>=5.10",
    "pylsl>=1.16",
]

# Dependências OPCIONAIS, agrupadas por assunto.
EXTRAS = {
    "eeg": [
        "pylsl",
        "brainflow",
    ],
    "dsp": [
        "numpy",
        "scipy",
        "scikit-learn",
    ],
    # Análise offline e visualização de EEG
    "analysis": [
        "mne",
        "matplotlib",
    ],
}

USE_REQUIREMENTS_FILE = False
REQUIREMENTS_FILE = Path(__file__).parent / "requirements.txt"

# ----------------------------------------------------------------------------


def venv_python() -> Path:
    """Caminho do executável Python dentro do ambiente virtual."""
    if sys.platform.startswith("win"):
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def run(cmd):
    print("> " + " ".join(str(c) for c in cmd))
    subprocess.check_call([str(c) for c in cmd])


def main():
    parser = argparse.ArgumentParser(description="Configura o ambiente do projeto SSVEP.")
    parser.add_argument("--recreate", action="store_true", help="apaga e recria o .venv")
    parser.add_argument("--extras", nargs="*", default=[], choices=sorted(EXTRAS),
                        help="grupos opcionais de dependências a instalar")
    args = parser.parse_args()

    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 ou mais novo é necessário.")

    if args.recreate and VENV_DIR.exists():
        print(f"Removendo {VENV_DIR} ...")
        shutil.rmtree(VENV_DIR)

    if not VENV_DIR.exists():
        print(f"Criando ambiente virtual em {VENV_DIR} ...")
        venv.EnvBuilder(with_pip=True).create(VENV_DIR)
    else:
        print(f"Ambiente virtual já existe em {VENV_DIR} (use --recreate para refazer).")

    py = venv_python()
    run([py, "-m", "pip", "install", "--upgrade", "pip"])

    packages = list(DEPENDENCIES)
    for group in args.extras:
        for pkg in EXTRAS[group]:
            if pkg not in packages:
                packages.append(pkg)

    if packages:
        run([py, "-m", "pip", "install", *packages])
    if USE_REQUIREMENTS_FILE and REQUIREMENTS_FILE.exists():
        run([py, "-m", "pip", "install", "-r", REQUIREMENTS_FILE])

    # Gera um requirements.lock.txt com as versões exatas instaladas.
    frozen = subprocess.check_output([str(py), "-m", "pip", "freeze"], text=True)
    (Path(__file__).parent / "requirements.lock.txt").write_text(frozen)

    if sys.platform.startswith("win"):
        activate = r".venv\Scripts\activate"
    else:
        activate = "source .venv/bin/activate"
    print("\nPronto! Para usar o ambiente:")
    print(f"  {activate}")
    print("  python ssvep_interface.py")


if __name__ == "__main__":
    main()