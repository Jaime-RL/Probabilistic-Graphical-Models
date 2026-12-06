# encadenamiento.py — Python 3.10+
# Tarea 1: encadenamiento hacia delante (modus ponens) en lógica proposicional.
#
# Representación:
#   - Cláusula: tupla (premisas, conclusión), con premisas un frozenset de átomos (str).
#   - Hecho ⊤ → q: cláusula sin premisas → (frozenset(), q).
#   - BC: conjunto de cláusulas.
#
# Notación de complejidad:
#   n = nº de átomos, m = nº de cláusulas,
#   L = tamaño de la BC (suma de |premisas| + 1 en cada cláusula).


def hecho(bc: set, x: str) -> None:
    """Añade el hecho ⊤ → x. O(1)."""
    bc.add((frozenset(), x))


def regla(bc: set, p: list[str], q: str) -> None:
    """Añade la regla p1 ∧ ... ∧ pk → q. O(|p|)."""
    bc.add((frozenset(p), q))


def una_pasada(bc: set, conocidos: set) -> bool:
    """Aplica modus ponens una vez a cada cláusula.
    Devuelve True si se ha deducido algún átomo nuevo. O(L)."""
    cambio = False
    for p, q in bc:
        # Modus ponens: todas las premisas conocidas y conclusión nueva
        if p <= conocidos and q not in conocidos:
            conocidos.add(q)
            cambio = True
    return cambio


def deducidos(bc: set) -> set:
    """Repite pasadas hasta el punto fijo y devuelve {q | BC ⊢ q}.
    Como mucho n + 1 pasadas (cada pasada útil añade ≥ 1 átomo) → O(n · L)."""
    conocidos = set()
    while una_pasada(bc, conocidos):
        pass   # el trabajo se hace en la condición
    return conocidos


def encadenamiento_hacia_delante(bc: set, consulta: str) -> bool:
    """¿BC ⊢ consulta? Reutiliza deducidos. O(n · L)."""
    return consulta in deducidos(bc)


if __name__ == "__main__":
    # Ejemplo 4.4: (A ∧ C → E) ∧ (B → C) ∧ (B ∧ D → F) ∧ (C → D) ∧ B
    bc = set()
    regla(bc, ["A", "C"], "E")
    regla(bc, ["B"], "C")
    regla(bc, ["B", "D"], "F")
    regla(bc, ["C"], "D")
    hecho(bc, "B")

    print(deducidos(bc))                           # {'B', 'C', 'D', 'F'}
    print(encadenamiento_hacia_delante(bc, "F"))   # True
    print(encadenamiento_hacia_delante(bc, "E"))   # False (falta A)