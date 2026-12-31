"""Confira o conteúdo local sem desserializar pesos nem importar código do aplicativo."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("cv2", "cv2b")
WEIGHT = "cattle_weight_cv2_best.pt"


def verificar(root=ROOT):
    erros = []
    for nome in ("app/app.py", "app/src/model.py", "app/src/engine.py", "app/requirements.txt"):
        if not (root / nome).is_file():
            erros.append(f"Falta {nome}.")
    try:
        data = json.loads((root / "models/checkpoints.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return erros + ["Não foi possível ler models/checkpoints.json."]
    digests = set()
    for key in MODELS:
        path = root / "models" / key / WEIGHT
        try:
            with path.open("rb") as f:
                if f.read(80).startswith(b"version https://git-lfs.github.com/spec/"):
                    erros.append(f"{key} contém apenas o ponteiro. Use git lfs pull.")
                    continue
                f.seek(0)
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest in digests:
                erros.append("Os dois modelos têm conteúdo idêntico.")
            digests.add(digest)
            if data[key]["sha256"] != digest or data[key]["bytes"] != path.stat().st_size:
                erros.append(f"{key} difere do inventário desta versão.")
        except (KeyError, TypeError, OSError):
            erros.append(f"Confira o arquivo e o registro de {key} em models/.")
    return erros


if __name__ == "__main__":
    problemas = verificar()
    for msg in problemas:
        print("ERRO -", msg)
    if problemas:
        sys.exit(1)
    print("OK - estrutura básica e integridade dos dois checkpoints.")
    for nome in ("animals_with_split.csv", "cv21_tta_validation_predictions.csv",
                 "best_validation_predictions.csv"):
        if not (ROOT / "data" / nome).is_file():
            print(f"Opcional para análise local - data/{nome} ausente.")
