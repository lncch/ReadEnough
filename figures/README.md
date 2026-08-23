# Figures

Generated, not committed — every figure imports its policies, scoring and tuning
from `analyze.py`, so it is reproduced from trajectory files rather than stored.

The README's two inline images need to exist before the repo is made public:

```bash
python make_figures.py buckets --traj results/traj_sniah_14b.jsonl --direct results/direct_sniah.jsonl
python make_figures.py scatter --traj results/traj_sniah_14b.jsonl
```

`.gitignore` excludes `*.png` / `*.pdf` here, so force-add the two the README
points at:

```bash
git add -f figures/fig5_context_length.png figures/fig2_oracle_scatter.png
```
