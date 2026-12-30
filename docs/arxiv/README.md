# arXiv Preprint Draft (`NanoBranch`)

This directory contains the two-column LaTeX source for the **NanoBranch** preprint:

- `nanobranch_arxiv.tex` — Complete paper source (pure ASCII, standard arXiv TeX Live packages only).
- `references.bib` — Bibliography database (verify `note = {...verify...}` arXiv identifiers before final submission).

## Local Build Check

If you have TeX Live (`pdflatex` + `bibtex`) or `tectonic` installed:

```bash
# With pdflatex + bibtex (build into /tmp to keep the repo clean)
mkdir -p /tmp/nanobranch_tex
pdflatex -output-directory=/tmp/nanobranch_tex nanobranch_arxiv.tex
BIBINPUTS=. bibtex /tmp/nanobranch_tex/nanobranch_arxiv
pdflatex -output-directory=/tmp/nanobranch_tex nanobranch_arxiv.tex
pdflatex -output-directory=/tmp/nanobranch_tex nanobranch_arxiv.tex

# Or with tectonic
tectonic -o /tmp/nanobranch_tex nanobranch_arxiv.tex
```

## Pre-Submission Checklist

1. Fill in final arXiv identifiers for the 3 entries flagged with `verify` notes in `references.bib` (`hu2024sam`, `li2025eagle3`, `deepseek2024v3`), and add any new cross-engine ABBA numbers (`llama.cpp` vs `ngram-mod`, `TensorFold`, `mlx-vlm`, `Exo`) once Phase 4 completes.
2. Confirm pure ASCII and zero undefined references/citations (`grep -E "Warning|Undefined|Overfull" /tmp/nanobranch_tex/nanobranch_arxiv.log`).
3. Create submission tarball:
   ```bash
   tar -czf /tmp/nanobranch_arxiv.tar.gz nanobranch_arxiv.tex references.bib
   ```
4. Target arXiv categories:
   - Primary: **`cs.AR`** (Hardware Architecture) or **`cs.CL`** (Computation and Language)
   - Cross-list: **`cs.LG`** (Machine Learning), **`cs.DC`** (Distributed, Parallel, and Cluster Computing)
5. License selection on arXiv: choose **CC BY 4.0** (recommended for arXiv papers) or arXiv non-exclusive perpetual license; code/specs remain **Apache License 2.0**.
6. Link the Zenodo DOI minted from `../zenodo/` in the arXiv Comments field and link the arXiv ID back in the GitHub README.
