"""Referência numérica do ensemble CV2. As três entradas são previsões em kg."""
import argparse
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Estimativa:
    base: float
    peso: float
    diferenca_tta: float
    diferenca_modelos: float


def combinar(a_of: float, a_ff: float, b_oo: float) -> Estimativa:
    """Combina OF e FF do modelo A com OO do modelo B, sem arredondar a base."""
    if not all(map(isfinite, (a_of, a_ff, b_oo))):
        raise ValueError("As três previsões precisam ser finitas.")
    base = 0.70 * a_of + 0.30 * a_ff
    return Estimativa(base, 0.81 * base + 0.19 * b_oo, abs(a_of - a_ff), abs(base - b_oo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for nome in ("a_of", "a_ff", "b_oo"):
        parser.add_argument(nome, type=float)
    args = parser.parse_args()
    try:
        resultado = combinar(args.a_of, args.a_ff, args.b_oo)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Base TTA                 {resultado.base:8.2f} kg")
    print(f"Diferença entre variações{resultado.diferenca_tta:8.2f} kg")
    print(f"Diferença entre modelos  {resultado.diferenca_modelos:8.2f} kg")
    print(f"Peso estimado            {resultado.peso:8.2f} kg")
