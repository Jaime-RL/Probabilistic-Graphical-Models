"""Aprendizaje de la estructura de una RB discreta como arborescencia (algoritmo de Chow-Liu)."""

from collections import deque

import networkx as nx
import numpy as np


# ── Paso ➀: información mutua ────────────────────────────────────────────────

def termino_im(p_real: float, p_esperado: float) -> float:
    """Aporte de una casilla a la información mutua: p(x,y) · log2(p(x,y) / (p(x)·p(y)))."""
    if p_real == 0:  # 0 · log 0 = 0 por convenio
        return 0.0
    return p_real * np.log2(p_real / p_esperado)


def informacion_mutua_desde_tabla(p_xy: np.ndarray) -> float:
    """Información mutua (en bits) a partir de la tabla de probabilidad conjunta p(x,y).

    p_xy[i, j] = p(X = i, Y = j). Las filas son los valores de X y las columnas los de Y.
    """
    px = p_xy.sum(axis=1)  # marginal p(x): suma de cada fila
    py = p_xy.sum(axis=0)  # marginal p(y): suma de cada columna

    I = 0.0
    for i in range(len(px)):
        for j in range(len(py)):  # recorre cada casilla (x, y)
            I += termino_im(p_xy[i, j], px[i] * py[j])  # real frente a "si fueran independientes"
    return I


def informacion_mutua(x: np.ndarray, y: np.ndarray) -> float:
    """Información mutua empírica I(X; Y | D) a partir de dos columnas de datos.

    x, y: arrays de enteros 0..k-1 de la misma longitud (una posición por observación).
    """
    kx = x.max() + 1  # nº de valores distintos de X (empiezan en 0)
    ky = y.max() + 1

    conteos = np.zeros((kx, ky))
    for posx, posy in zip(x, y):  # cada observación suma 1 en su casilla (x, y)
        conteos[posx, posy] += 1

    p_xy = conteos / len(x)  # frecuencias relativas = estimación de máxima verosimilitud
    return informacion_mutua_desde_tabla(p_xy)


# ── Paso ➀: grafo completo K ────────────────────────────────────────────────

def construir_grafo_completo(D: np.ndarray) -> nx.Graph:
    """Grafo completo K: un nodo por variable (columna de D) y w_ij = I(X_i; X_j | D)."""
    _, num_variables = D.shape  # D: N observaciones × n variables

    grafo = nx.Graph()
    grafo.add_nodes_from(range(num_variables))  # asegura los nodos aunque n = 1

    for i in range(num_variables):
        for j in range(i + 1, num_variables):  # cada par una sola vez (I es simétrica)
            peso = informacion_mutua(D[:, i], D[:, j])
            grafo.add_edge(i, j, weight=peso)

    return grafo


# ── Paso ➁: árbol de recubrimiento de peso máximo (Kruskal) ──────────────────

def arbol_recubrimiento_maximo(K: nx.Graph) -> nx.Graph:
    """Árbol de recubrimiento de peso máximo de K, con Kruskal y Union-Find."""

    # Union-Find: cada nodo apunta a su padre; el representante se apunta a sí mismo
    padre = {nodo: nodo for nodo in K.nodes()}

    def buscar(nodo):
        """Devuelve el representante del grupo de 'nodo'."""
        while padre[nodo] != nodo:
            nodo = padre[nodo]
        return nodo

    def unir(u, v):
        """Fusiona los grupos de u y v, colgando un representante del otro."""
        padre[buscar(u)] = buscar(v)

    # Aristas (u, v, peso) de mayor a menor peso
    aristas = list(K.edges(data="weight"))
    aristas.sort(key=lambda arista: arista[2], reverse=True)

    arbol = nx.Graph()
    arbol.add_nodes_from(K.nodes())

    for u, v, peso in aristas:
        if arbol.number_of_edges() == K.number_of_nodes() - 1:  # un árbol tiene n-1 aristas
            break
        if buscar(u) != buscar(v):  # grupos distintos → no forma ciclo
            arbol.add_edge(u, v, weight=peso)
            unir(u, v)

    return arbol


# ── Paso ➂: orientar el árbol desde una raíz (BFS) ──────────────────────────

def orientar_arbol(T: nx.Graph, raiz: int = 0) -> nx.DiGraph:
    """Arborescencia: orienta las aristas de T hacia fuera desde 'raiz' con un recorrido en anchura."""
    explorar = deque([raiz])  # cola FIFO: nodos descubiertos pendientes de explorar
    visitados = {raiz}        # nodos ya descubiertos (se marcan al entrar en la cola)

    G = nx.DiGraph()
    G.add_nodes_from(T.nodes())

    while explorar:
        nodo_actual = explorar.popleft()  # el primero que entró → recorrido por capas
        for vecino in T.neighbors(nodo_actual):
            if vecino not in visitados:  # evita volver hacia el padre
                explorar.append(vecino)
                visitados.add(vecino)
                G.add_edge(nodo_actual, vecino, weight=T[nodo_actual][vecino]["weight"])  # padre → hijo

    return G


# ── Algoritmo completo ──────────────────────────────────────────────────────

def chow_liu(D: np.ndarray, raiz: int = 0) -> nx.DiGraph:
    """Algoritmo de Chow-Liu: datos D → arborescencia de máxima verosimilitud."""
    K = construir_grafo_completo(D)    # ➀ pesos = información mutua
    T = arbol_recubrimiento_maximo(K)  # ➁ árbol de peso máximo
    return orientar_arbol(T, raiz)     # ➂ direccionalidad hacia fuera


# ── Pruebas ─────────────────────────────────────────────────────────────────

def main() -> None:
    # Ejemplo 3.2 de clase (tablas p_D ya dadas)
    p_ab = np.array([[0.30, 0.20],
                     [0.20, 0.30]])
    p_ac = np.array([[0.18, 0.32],
                     [0.12, 0.38]])
    p_bc = np.array([[0.18, 0.32],
                     [0.12, 0.38]])

    print("── Información mutua desde tablas (Ejemplo 3.2)")
    print(f"I(A;B) = {informacion_mutua_desde_tabla(p_ab):.4f}  (esperado ≈ 0.0290)")
    print(f"I(A;C) = {informacion_mutua_desde_tabla(p_ac):.4f}  (esperado ≈ 0.0124)")
    print(f"I(B;C) = {informacion_mutua_desde_tabla(p_bc):.4f}  (esperado ≈ 0.0124)")

    # Información mutua a partir de datos
    x = np.array([0, 1, 1, 0, 0, 1, 0, 1])
    y = np.array([0, 1, 0, 0, 1, 1, 0, 1])
    print("\n── Información mutua desde datos")
    print(f"I(x;y) = {informacion_mutua(x, y):.4f}  (esperado ≈ 0.1887)")
    print(f"I(x;x) = {informacion_mutua(x, x):.4f}  (esperado = 1.0)")

    # Grafo completo y árbol máximo
    D = np.column_stack([x, y, x])  # 3 variables; la 2 es copia de la 0
    K = construir_grafo_completo(D)
    T = arbol_recubrimiento_maximo(K)
    print("\n── Grafo completo K")
    for u, v, w in K.edges(data="weight"):
        print(f"  {u} – {v}: {w:.4f}")
    print("── Árbol de recubrimiento máximo  (esperado: 0–2 y una de las de ≈ 0.1887)")
    for u, v, w in T.edges(data="weight"):
        print(f"  {u} – {v}: {w:.4f}")

    # Arborescencia
    B = orientar_arbol(T, raiz=0)
    print("── Arborescencia (raíz 0)")
    for u, v in B.edges():
        print(f"  {u} → {v}")
    print(f"  flechas entrantes por nodo: {dict(B.in_degree())}  (esperado: raíz 0, resto 1)")

    # Algoritmo completo en una llamada
    print("\n── chow_liu(D, raiz=2)")
    for u, v in chow_liu(D, raiz=2).edges():
        print(f"  {u} → {v}")


if __name__ == "__main__":
    main()
