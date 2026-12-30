# Zenodo Defensive Publication Deposit (`NanoBranch`)

This directory holds the permanent prior-art technical disclosure for **Zenodo** (CERN's open-access repository, which mints a permanent immutable **DOI** and timestamp at zero cost):

- `NANOBRANCH_DEFENSIVE_PUBLICATION.md` — Full enabling specification, binary `BPD1`/`NBD1` C structs, pseudocode algorithms, proofs, empirical Apple M5 Max silicon benchmarks, and broad multi-hardware/multi-runtime prior-art generalizations.

## Generating the Deposit PDF

### Option A — Export this Defensive Publication with `pandoc`
```bash
pandoc NANOBRANCH_DEFENSIVE_PUBLICATION.md \
  -o /tmp/NanoBranch_Defensive_Publication_v0.1.0.pdf \
  --toc --number-sections
```
*(Or compile the LaTeX manuscript in `../arxiv/nanobranch_arxiv.tex` when TeX Live / `tectonic` is installed, and upload **both** PDFs under the same Zenodo record.)*

## Launch-Day Deposit Steps (5 Minutes, Free)

1. Push the public `nanobranch` repository to GitHub and verify `../../.zenodo.json` and `../../CITATION.cff` match the release tag (e.g., `v0.1.0`).
2. Either:
   - **Automatic GitHub-Zenodo sync (recommended):** Enable the `nanobranch` repo toggle inside Zenodo (`Settings -> GitHub`), then publish the `v0.1.0` GitHub Release. Zenodo automatically archives the source snapshot, reads `.zenodo.json`, and mints a DOI.
   - **Manual preprint upload:** Upload the PDF of `NANOBRANCH_DEFENSIVE_PUBLICATION.md` (plus optionally the compiled `nanobranch_arxiv.pdf`) directly at [zenodo.org/deposit/new](https://zenodo.org/deposit/new) with:
     - **Resource type:** `Publication -> Preprint` (or `Technical note`)
     - **License:** `Apache License 2.0`
     - **Access right:** `Open Access`
     - **Metadata:** Copy fields from `../../.zenodo.json`
3. Record the minted DOI back into `README.md`, `CITATION.cff`, and the arXiv Comments field so every public reference cross-links permanently.
