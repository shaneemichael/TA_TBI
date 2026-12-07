# Indonesian *-nya* Preprocessing for Information Retrieval
 
Does it matter how a search system handles the Indonesian clitic *-nya*? We compared five preprocessing strategies on sparse (BM25) and dense (BGE-M3) retrieval over MIRACL-id.
 
**[Read the paper (PDF)](paper/main.pdf)**
 
## Results
 
Mean nDCG@10 over 960 dev queries:
 
| Strategy | BM25 | BGE-M3 |
|---|---|---|
| Keep (raw text) | 0.4486 | 0.5603 |
| Naive regex strip | **0.4495** | 0.5591 |
| Sastrawi clitic strip | 0.4490 | 0.5600 |
| Sentinel masking | 0.4469 | **0.5603** |
| Rule-based resolution | 0.4413 | 0.5583 |
 
- BGE-M3 scores higher than BM25 under every strategy.
- Preprocessing has a significant overall effect on BM25 (Friedman p = 4.1e-8), but the top three strategies differ by less than 0.001.
- BGE-M3 shows no significant effect (p = 0.62).
- Rule-based resolution of *-nya* did not improve retrieval.
 
**Recommendation:** keep raw text for dense models. If suffix handling is needed, prefer dictionary-guarded stripping over a naive regex.
 
## Setup
 
```sh
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest
python scripts/verify_preprocessing.py
```
 
For the experiments, add the extras you need:
 
```sh
pip install -e ".[preprocessing,data,bm25]"
pip install -e ".[dense]"
```
 
Each script in [`scripts/`](scripts) documents its options with `--help`. See the [BM25 runbook](reports/05_bm25_runbook.md) and the [BGE-M3 Kaggle sessions](reports/06_bge_m3_kaggle_sessions.md).
 
## Layout
 
| Path | Contents |
|---|---|
| `src/nya_ir/` | Preprocessing, data loading, retrieval, evaluation, analysis |
| `configs/` | Experiment, retriever and strategy settings |
| `results/` | Per-query metrics and statistical test outputs |
| `paper/`, `shared/`, `style/` | LaTeX source |
| `reports/` | Runbooks and analysis notes |
 
## Authors
 
Anders Willard Leo, Shane Michael Tanata Tendy, Simforianus Jonathan Flonas Harefa, Yose Yehezkiel Maranata (Faculty of Computer Science, Universitas Indonesia)
 
