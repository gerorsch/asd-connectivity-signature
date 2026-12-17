"""Formatação centralizada de quantidades para tabelas/figuras (elimina divergência de
arredondamento, ex.: 0.710 vs 0.709). UMA função por tipo de grandeza."""
from __future__ import annotations


def z(x) -> str:
    """Stouffer Z: 2 casas, com sinal."""
    return f"{x:+.2f}"


def r(x) -> str:
    """Correlação r: 3 casas, com sinal."""
    return f"{x:+.3f}"


def q(x) -> str:
    """q-valor BH: notação '<0.001' abaixo de 1e-3, senão 3 casas."""
    return "$<0.001$" if x < 0.001 else f"{x:.3f}"


def p_perm(x, n_perm) -> str:
    """p de permutação: piso 1/(P+1); '<' + piso quando no piso, senão 3 casas."""
    floor = 1.0 / (n_perm + 1)
    return f"$<${floor:.0e}".replace("e-0", "e$-$").replace("e-", "e$-$") if x <= floor * 1.5 \
        else f"{x:.3f}"


def fd(x) -> str:
    """Framewise displacement: 3 casas."""
    return f"{x:.3f}"


def auc(x) -> str:
    """AUC: 3 casas."""
    return f"{x:.3f}"


def rr(x, n=4) -> float:
    """Arredondamento numérico (para comparação/regressão)."""
    return round(float(x), n)
