from encadenamiento import deducidos

def atomos(bc):
    resultado = set()
    for p, q in bc:
        resultado.update(p)   # añadir VARIOS: todos los de p
        resultado.add(q)   # añadir UNO: q
    return resultado

from itertools import product

def modelos(atomos_set):
    """Devuelve todas las filas de la tabla de verdad como diccionarios {átomo: bool}."""
    lista = list(atomos_set)       # orden fijo para emparejar con zip
    resultado = []

    # product genera todas las combinaciones de False/True de longitud len(lista)
    for valores in product([False, True], repeat=len(lista)):
        # zip empareja cada átomo con su valor; dict lo convierte en diccionario
        resultado.append(dict(zip(lista, valores)))

    return resultado


def cumple_clausula(clausula, fila):
    """Devuelve True si la cláusula (p, q) vale 1 en la fila dada."""
    p, q = clausula

    # ¿Valen 1 TODAS las premisas?
    cumple = True
    for premisa in p:
        if not fila[premisa]:   # consultamos su valor en la fila
            cumple = False
            break               # basta con una falsa: no hace falta seguir

    # Única forma de que la cláusula sea falsa: premisas 1 y conclusión 0
    if cumple and not fila[q]:
        return False
    return True



def cumple_bc(bc, fila):
    for clausula in bc:
        if not cumple_clausula(clausula, fila):
            return False
    return True


def consecuencias(bc):
    todos = atomos(bc)
    candidatos = set(todos)
    tabla = modelos(todos)

    for fila in tabla:
        if cumple_bc(bc, fila):
            for atomo in set(candidatos):
                if not fila[atomo]:
                    candidatos.remove(atomo)

    return candidatos
