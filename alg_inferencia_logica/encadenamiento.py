# Python 3.10+

bc = set()

def hecho(x: str):
    """Añade a la BC el hecho ⊤ → x (regla sin premisas)."""
    bc.add((frozenset(), x))

def regla(p: list[str], q: str):
    """Añade a la BC la regla p1 ∧ ... ∧ pn → q."""
    bc.add((frozenset(p), q))

def una_pasada(bc, conocidos):
    """Aplica modus ponens a cada regla una vez.
    Devuelve True si se ha deducido algún átomo nuevo."""
    cambio = False
    for p, q in bc:
        if p <= conocidos and q not in conocidos:   # modus ponens
            conocidos.add(q)
            cambio = True
    return cambio

def deducidos(bc):
    """Devuelve todos los átomos que deduce el encadenamiento hacia delante."""
    conocidos = set()
    while una_pasada(bc, conocidos):
        pass
    return conocidos

def encadenamiento_hacia_delante(bc, consulta):
    return consulta in deducidos(bc)

# Ejemplo 4.4
regla(["A", "C"], "E")
regla(["B"], "C")
regla(["B", "D"], "F")
regla(["C"], "D")
hecho("B")

print(encadenamiento_hacia_delante(bc, "F"))   # True
print(encadenamiento_hacia_delante(bc, "E"))   # False