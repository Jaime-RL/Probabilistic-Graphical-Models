# completo.py — Python 3.10+
# Tarea 2: decidir si el encadenamiento hacia delante es completo para una BC,
# es decir, si {q | BC ⊢ q} = {q | BC ⊨ q}.
#
# Lado ⊢: deducidos(bc), del archivo de la tarea 1.
# Lado ⊨: verificación de modelos (tabla de verdad).
#
# Notación de complejidad:
#   n = nº de átomos, m = nº de cláusulas,
#   L = tamaño de la BC (suma de |premisas| + 1 en cada cláusula).

from itertools import product
from encadenamiento import deducidos, hecho, regla


def atomos(bc: set) -> set:
    """Átomos de la BC: unión de premisas y conclusiones (columnas de la tabla). O(L)."""
    resultado = set()
    for p, q in bc:
        resultado.update(p)   # varios átomos
        resultado.add(q)      # un átomo
    return resultado


def modelos(atomos_set: set) -> list[dict]:
    """Todas las filas de la tabla de verdad como diccionarios {átomo: bool}.
    2^n filas de n entradas → O(n · 2^n) en tiempo y memoria."""
    lista = list(atomos_set)   # orden fijo para emparejar con zip
    resultado = []
    for valores in product([False, True], repeat=len(lista)):
        resultado.append(dict(zip(lista, valores)))
    return resultado


def cumple_clausula(clausula: tuple, fila: dict) -> bool:
    """¿Vale 1 la cláusula p → q en la fila?
    Solo es falsa si todas las premisas valen 1 y q vale 0. O(|p|)."""
    p, q = clausula
    todas_premisas = all(fila[x] for x in p)   # all([]) = True → los hechos funcionan solos
    return not (todas_premisas and not fila[q])


def cumple_bc(bc: set, fila: dict) -> bool:
    """¿Vale 1 la BC en la fila? (AND de todas las cláusulas). O(L)."""
    for clausula in bc:
        if not cumple_clausula(clausula, fila):
            return False   # basta con que falle una
    return True


def consecuencias(bc: set) -> set:
    """Devuelve {q | BC ⊨ q}: átomos que valen 1 en todas las filas donde la BC vale 1.
    2^n filas × (cumple_bc O(L) + revisar candidatos O(n)) → O(2^n · (L + n))."""
    todos = atomos(bc)
    candidatos = set(todos)          # copia: todos se usa para generar las filas
    tabla = modelos(todos)

    for fila in tabla:
        if cumple_bc(bc, fila):                # solo cuentan los modelos de la BC
            for atomo in set(candidatos):      # copia: no se borra de lo que se recorre
                if not fila[atomo]:
                    candidatos.remove(atomo)   # vale 0 en un modelo → no es consecuencia

    return candidatos


def es_completo(bc: set) -> bool:
    """¿{q | BC ⊢ q} = {q | BC ⊨ q}?
    Domina consecuencias → O(2^n · (L + n))."""
    return deducidos(bc) == consecuencias(bc)


if __name__ == "__main__":
    # Ejemplo 1: (Llueve → Mojado) ∧ Llueve
    bc1 = set()
    regla(bc1, ["Llueve"], "Mojado")
    hecho(bc1, "Llueve")
    print(deducidos(bc1))       # {'Llueve', 'Mojado'}
    print(consecuencias(bc1))   # {'Llueve', 'Mojado'}
    print(es_completo(bc1))     # True

    # Ejemplo 4.4: (A ∧ C → E) ∧ (B → C) ∧ (B ∧ D → F) ∧ (C → D) ∧ B
    bc2 = set()
    regla(bc2, ["A", "C"], "E")
    regla(bc2, ["B"], "C")
    regla(bc2, ["B", "D"], "F")
    regla(bc2, ["C"], "D")
    hecho(bc2, "B")
    print(deducidos(bc2))       # {'B', 'C', 'D', 'F'}
    print(consecuencias(bc2))   # {'B', 'C', 'D', 'F'}
    print(es_completo(bc2))     # True