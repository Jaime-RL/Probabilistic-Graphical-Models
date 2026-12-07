# alg-chowliu

Chow-Liu algorithm packaged with [uv](https://docs.astral.sh/uv/). Work in progress: it rewrites `p3.py` as a module.

Done so far:

1. Empirical mutual information, I(Xi; Xj | D), and the complete weighted graph K.
2. Maximum-weight spanning tree (Kruskal with Union-Find).

Still to do: orient the tree from a root and estimate the CPTs.

```bash
uv run alg-chowliu
```

On Windows consoles that do not use UTF-8, set `PYTHONUTF8=1` first.
