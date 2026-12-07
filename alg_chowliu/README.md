# alg-chowliu

Chow-Liu algorithm packaged with [uv](https://docs.astral.sh/uv/). Work in progress: it rewrites `p3.py` as a module.

Done so far:

1. Empirical mutual information, I(Xi; Xj | D), and the complete weighted graph K.
2. Maximum-weight spanning tree (Kruskal with Union-Find).
3. Orient the tree from a chosen root (BFS). `chow_liu(D, raiz)` runs all three steps.

Still to do: CPT estimation, log-likelihood, the correctness tests and the timing experiment.

```bash
uv run alg-chowliu
```

On Windows consoles that do not use UTF-8, set `PYTHONUTF8=1` first.
