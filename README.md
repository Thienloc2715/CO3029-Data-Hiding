# CO3029 Data Mining — Scientific Paper Recommendation & Reading Priority Ranking

**Data Hiding · Semester 261 · Ho Chi Minh City University of Technology (HCMUT)**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![Training](https://img.shields.io/badge/Training-Google_Colab_GPU-F9AB00?logo=googlecolab&logoColor=white) ![Execution](https://img.shields.io/badge/Ensemble-CPU-2563EB) ![Verification](https://img.shields.io/badge/CSV_Reproduction-PASS-16803C) ![Docker](https://img.shields.io/badge/Docker-Not_required-64748B)

Google Colab GPU was used for the original model development by the team. CPU commands reproduce the ensemble from the resulting predictions and verify the submissions.

Solution repository for the [Assignment Data Mining - 261](https://www.kaggle.com/competitions/assignment-data-mining-261) course competition. The objective is to recommend relevant computer science research papers and rank them in a useful reading order across 596 test papers, using a submission with the columns `id,priority`. A positive priority includes a paper in the reading list; larger values place it earlier.

**[Quickstart](#7-quickstart--verification-commands) · [Reproduction guide](REPRODUCE.md) · [Submission manifest](submissions/manifest.json) · [Final submission](submissions/ketthucroinhe.csv)**

---

## 1. Team & Final Submission Summary

| Competition result | Value |
|:--|--:|
| Kaggle team | **Data Hiding** |
| Final private leaderboard rank | **5** |
| Private score | **0.65100** |
| Public score | **0.68066** |
| Recommended papers | **318 / 596 (53.36%)** |
| Best submission | [`ketthucroinhe.csv`](submissions/ketthucroinhe.csv) |

### 1.1 Selected submissions

All three submissions were marked Selected on Kaggle. The competition uses the highest private score among the selected submissions to determine the final score.

| Submitted file | Selected papers | Public | Private | SHA-256 (first 16) |
|:--|--:|--:|--:|:--|
| [`ketthucroinhe.csv`](submissions/ketthucroinhe.csv) | 318 | **0.68066** | **0.65100** | `0e4ecccdd5a5a3ac` |
| [`Infinity.csv`](submissions/Infinity.csv) | 331 | 0.67833 | 0.64758 | `7efe685df8293868` |
| [`final_twostage_stack_mix_a0_25_t0_31_20261202_093312.csv`](predictions/final_twostage_stack_mix_a0_25_t0_31_20261202_093312.csv) | 337 | 0.67698 | 0.64778 | `ea807e235f6dfabd` |

The selected filenames, submitters, scores and full SHA-256 hashes are recorded in [`submissions/manifest.json`](submissions/manifest.json). Numeric submission identifiers were not displayed in the team's archived Kaggle Submissions view and are recorded as unavailable. Leaderboard scores are retrieved from Kaggle's recorded results; hidden labels are unavailable locally.

> [!IMPORTANT]
> The final F318 file has been reproduced byte-for-byte from the five original team prediction CSVs. CPU verification and ensembling require no GPU, Docker, raw competition data or model cache. The original S1 and S4 GPU notebooks are included (see Section 7.4). The training sources of B10 and v8 have not been recovered, so full retraining of every branch remains incomplete.

### 1.2 Team members

| Member | Student ID | Contribution share reported by the team |
|:--|:--|--:|
| Trần Thiên Lộc | 2352715 | 20% |
| Dương Lê Nhật Duy | 2352171 | 20% |
| Nguyễn Bùi Minh Khôi | 2352610 | 20% |
| Đinh Đoàn Vy | 2353350 | 20% |
| Bùi Đăng Khoa | 2252344 | 20% |

Course instructor: ThS. Vũ Ngọc Tú.

---

## 2. Repository Structure

```text
.
├── README.md                         # Overview, methodology and execution guide
├── REPRODUCE.md                      # Step-by-step verification and validation
├── requirements.txt                  # Pinned CPU ensemble environment
├── requirements-validation.txt       # Additional validation dependencies
├── requirements-training.txt         # Original GPU notebook dependency list
├── verify_all.py                     # Verify all three selected submissions
├── verify.py                         # Rebuild and verify F318 from saved F337
├── reproduce_ensemble.py             # Rebuild F337 and F318 from original predictions
├── notebooks/
│   ├── pipeline.ipynb                # Original S1 training and stacking pipeline
│   └── benchmark2_colab.ipynb         # Original benchmark 2 / S4 pipeline
├── src/
│   ├── make_final_F.py               # Deterministic four-family Huber ensemble
│   ├── blend_lib.py                  # Alignment and top-K selection utilities
│   ├── common.py                     # Data loading, metric and submission checks
│   ├── cpu_model.py                  # Original TF-IDF / logistic baseline
│   └── validate_cpu.py               # Original auxiliary CPU validation
├── predictions/                      # Five authentic upstream prediction CSVs
├── submissions/                      # Selected submissions, F337/F318 and manifest
├── audit/
│   ├── audit_data.py                 # Official-data quality and ID audit
│   ├── baseline_oof.py               # Supplemental grouped CV on labeled train
│   ├── baseline_fold_metrics.csv     # 15-fold results at five settings
│   ├── baseline_cases.csv            # Labeled error examples
│   └── source_sha256.txt              # Original competition data checksums
├── results/                          # Benchmark logs and prediction checksums
├── data/                             # Instructions for placing official data
└── docs/                             # Course requirements excerpt
```

Reproduced predictions are written to `generated/`; original submission files remain unchanged.

---

## 3. Methodology & Course Techniques

### 3.1 Course-taught methods

The main training notebook, [`pipeline.ipynb`](notebooks/pipeline.ipynb), builds multiple model and feature families using five fixed folds.

| Method | Role in the pipeline |
|:--|:--|
| **Classification** | Multinomial and two-stage logistic regression; estimate relevance and label distributions from out-of-fold model predictions. |
| Text representation | Word and character TF-IDF, frozen pretrained embeddings and fine-tuned scientific-text encoders. |
| Clustering | KMeans-derived features describe groups of semantically related papers. |
| Association rules | Frequent itemsets over title tokens and venue features provide rule-based relevance signals. |
| Neighborhood and graph features | kNN, author and citation relations and proceedings context capture links between papers. |
| Stacking | Base-model outputs and metadata are combined by logistic regression, including a relevance gate and conditional label prediction. |

The substantive course method is classification. Clustering and association rules are supporting components present in the original main notebook. The final ensemble operates on prediction files from several team experiments.

### 3.2 Selection and reading order

For a five-class label distribution, the expected normalized gain is

`EG = Σ[k=1..5] P(y=k) × (k−1)/4`.

In the original S1 notebook, the priority of a selected paper is mapped to `1 + 9 × EG`. The two-stage stack combines relevance probability and expected gain when deciding which papers to include. The final Huber ensemble aligns the upstream priorities, pools the scores and applies top-K selection.

### 3.3 Final four-family ensemble

| Upstream prediction | Selected papers | Role | Weight |
|:--|--:|:--|--:|
| [S1-mix](predictions/final_twostage_stack_mix_a0_25_t0_31_20261202_093312.csv) | 337 | Eligibility gate | — |
| [S1-iso](predictions/final_twostage_stack_iso_20261202_093312.csv) | 371 | Reference scale and score | 44% |
| [B10](predictions/bench10_HM_fwd_sel_stack_iso_ref_20261112_115557.csv) | 370 | Forward-selected stack | 13% |
| [S4](predictions/bench2_HM_REF_c_u_h_nh_n_p_egthr_0_22_20261104_070423.csv) | 348 | Benchmark 2 REF stack | 19% |
| [v8](predictions/submission_v8_decoupled_grand22.csv) | 346 | Additional team predictor | 24% |

```mermaid
flowchart TD
    A["S1-iso · 44%"] --> E["Score alignment and robust aggregation"]
    B["B10 · 13%"] --> E
    C["S4 · 19%"] --> E
    D["v8 · 24%"] --> E
    E --> G["Consensus gate and top 337"]
    S["S1-mix eligibility"] --> G
    G --> F["Top 318 (F318)"]
    F --> H["ketthucroinhe.csv"]
```

The deterministic implementation in [`src/make_final_F.py`](src/make_final_F.py) aligns the B10, S4 and v8 scores to the S1-iso scale by linear regression on jointly selected papers. Censored priorities are imputed at their aligned selection cutoff minus **0.25**. Deviations from the row median are clipped within **±0.65**, followed by a weighted mean. Eligibility requires at least two of the four score families and a positive S1-mix or v8 score.

F337 keeps the top 337 eligible papers. F318 preserves the highest 318 positive priorities and sets all remaining values to zero. Final cutoffs and ensemble weights were informed by prior experimentation and Public leaderboard feedback; no independent labeled validation result for F318 is available.

---

## 4. Data, External Sources & Metadata Disclosure

### 4.1 Official competition data

Download the original archive from the [competition Data page](https://www.kaggle.com/competitions/assignment-data-mining-261/data) and place the three files under `data/`. Access to the competition data is required only for the data audit and labeled baseline.

| Data file | Rows | SHA-256 (archived original) |
|:--|--:|:--|
| `data/train.csv` | 2,494 | `d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a` |
| `data/Test.csv` | 596 | `735631a93b61a10947716bd1ad9eb61bd4ec25eeb4f946adc6e6de5e80413cb8` |
| `data/Submission.csv` | 596 | `88a1d0ff0b3b00b8a380fe87d1b353e6cdf2045ef06a571c1149e2ffb8e38816` |

The archived Test.csv has an RTF wrapper. [`audit/audit_data.py`](audit/audit_data.py) decodes the wrapper and verifies its six fields, ID uniqueness and agreement with the submission template. The full data analysis is reproducible without test labels.

### 4.2 Data enrichment and pretrained models

The upstream notebooks incorporate scholarly metadata via OpenAlex and Semantic Scholar, including author associations and bibliography relationships. The following model identifiers appear in the recovered notebook configurations.

| Model family | Representative configured model IDs |
|:--|:--|
| Scientific text encoders | `allenai/specter2_base`, `allenai/scibert_scivocab_uncased`, `malteos/scincl` |
| Retrieval embeddings | `BAAI/bge-large-en-v1.5`, `intfloat/e5-large-v2`, `Qwen/Qwen3-Embedding-4B`, `Qwen/Qwen3-Embedding-8B` |
| Fine-tuned encoder / LLM configurations | `microsoft/deberta-v3-large`, `FacebookAI/roberta-large`, `Qwen/Qwen3-8B`, `microsoft/phi-4` |

These are configured checkpoints documented in the team's source notebooks. Actual model execution depends on compute availability and cached artifacts. A complete training record for B10 and v8 is unavailable.

References: [SciBERT](https://aclanthology.org/D19-1371/) · [SciRepEval / SPECTER2](https://aclanthology.org/2023.emnlp-main.338/) · [LoRA](https://arxiv.org/abs/2106.09685) · [OpenAlex](https://arxiv.org/abs/2205.01833) · [Semantic Scholar](https://arxiv.org/abs/2301.10140).

### 4.3 Metadata and evaluation disclosures

The recovered pipelines use visible, unlabeled test metadata for representation and relation-based features. Original benchmark code also references a test partition whose source has not been verified. The supplemental grouped CPU validation uses only labeled training data and does not depend on that partition. Historical lockbox metrics are retained as recorded with their limitations. The official test label set remains unavailable.

Raw competition data, API secrets, training checkpoints and large caches are excluded from Git. The repository is intended for authorized course assessment.

---

## 5. Environment & Determinism

| Component | Version or setting |
|:--|:--|
| Verified CPU Python environment | 3.12.16 |
| Ensemble dependencies | NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 |
| Supplemental baseline | scikit-learn 1.8.0 |
| Original notebook dependency list | [`requirements-training.txt`](requirements-training.txt), original unpinned requirements |
| Original base-fold seed / meta-fold seed | 42 / 7 (benchmark 2) |
| Supplemental grouped CV | 5 folds × 3 seeds: 42, 7, 2026 |
| Ensemble | Deterministic computation; no random seed, stable ID tie-break |

The GPU log dated 2026-11-06 records Python 3.13.16, PyTorch 2.11.0+cu130, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.16.3, Transformers 5.22.1, PEFT 0.21.2 and Sentence Transformers 6.2.0. See [the original validation log](results/final_validation_20261106_073045.json). These recorded versions describe that experiment and do not constitute a fully tested GPU lockfile.

---

## 6. Local Validation & Experimental Results

### 6.1 Evaluation metric

The course metric balances relevance at the beginning of the list and coverage of relevant papers. For selected papers, gains are `(y−1)/4` and position weights are `1/log2(i+1)`. Relevance **Q** is the weighted mean gain, coverage **R** is recall among papers with label greater than 1, and **HM = 2QR/(Q+R)**. Ties follow string-ID ordering.

### 6.2 Historical GPU component validation

The recorded benchmark protocol uses two 298-paper evaluation sets, A and B, from labeled training data. Values below are taken from the archived internal benchmark logs. The lockbox scoring is out-of-fold; supervised model selection and stacking dependencies limit holdout independence.

| Component | HM A | HM B | Mean HM |
|:--|--:|--:|--:|
| Report baseline | 0.62434 | 0.63233 | 0.62834 |
| SPECTER2 | 0.63054 | 0.65424 | 0.64239 |
| SPECTER2, ICLP weight 0.5 | 0.63691 | 0.65485 | 0.64588 |
| S4 / Benchmark 2 REF | 0.64027 | 0.66258 | 0.65142 |
| Bench7 / two-stage iso (Nov. 6) | 0.63783 | 0.67274 | 0.65528 |
| Bench10 / forward-selected iso | 0.62714 | 0.67055 | 0.64884 |
| Benchmark 10 two-stage iso comparison | 0.63960 | 0.67658 | 0.65809 |

Sources: [Benchmark 2](results/lockbox_20261104_093751.csv), [Nov. 6 final validation](results/final_validation_20261106_073045.json), [Benchmark 10](results/lockbox_20261112_115557.csv). These historical metrics assess components and should be interpreted within their recorded protocols.

### 6.3 Supplemental grouped cross-validation on labeled training data

The independently executable supplemental baseline uses `StratifiedGroupKFold` with 5 folds and 3 seeds. Duplicate canonical titles and non-empty DOI keys are grouped before splitting. Feature extraction and logistic regression are fitted within each training fold. The evaluator scores the non-ICLP subset of held-out folds.

| Configuration | EG cutoff | Q mean | R mean | HM mean | HM SD |
|:--|--:|--:|--:|--:|--:|
| Venue prior | 0.20 | 0.35552 | 1.00000 | 0.52452 | 0.00645 |
| TF-IDF + LR | 0.15 | 0.42873 | 0.93024 | 0.58689 | 0.00612 |
| TF-IDF + LR | 0.20 | 0.45934 | 0.85225 | **0.59682** | 0.00816 |
| TF-IDF + LR | 0.25 | 0.49134 | 0.76067 | 0.59671 | 0.00819 |
| TF-IDF + LR | 0.30 | 0.53471 | 0.65094 | 0.58648 | 0.00901 |

The 75 rows (15 scored folds × 5 configurations) were reproduced exactly on the test environment. See [`baseline_fold_metrics.csv`](audit/baseline_fold_metrics.csv) and [`baseline_cases.csv`](audit/baseline_cases.csv) for the two labeled error examples. Variability across overlapping folds is described using standard deviation; no independent confidence interval is inferred. The baseline is an additional experiment for the report, and does not generate F318.

---

## 7. Quickstart & Verification Commands

Clone the authorized repository using GitHub Desktop or use **Code → Download ZIP**. Open a terminal at the repository root. Python 3.12 is recommended.

### 7.1 Verify all three selected submissions and the final F318

```powershell
python verify_all.py
python verify.py
```

Expected: each selected CSV has 596 unique, matching IDs, finite nonnegative priorities, no positive ties and the exact recorded SHA-256. F318 must contain 318 positive values and 278 zeros. No installation or GPU is required.

### 7.2 Reproduce F337 and F318 on CPU

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce_ensemble.py
```

On Linux/macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

Expected output (abbreviated):

```text
PASS F_final_4family_huber_k337.csv SHA256=...
PASS F318_final_huber_cliff_k318.csv SHA256=...
PASS: all 596 IDs; F337=337 positive; F318=318 positive, 278 zero
PASS: F318 byte-for-byte matches Kaggle download ketthucroinhe.csv
```

| Reproduced file | Exact SHA-256 |
|:--|:--|
| F337 | `0314558730e28ed80170250de6388de713fe26f6ed79513c4279b7d24eb316ed` |
| F318 | `0e4ecccdd5a5a3aceaff19861ae3f1e5e191a2510f5aace43e216762052efa0c` |

Output files are written to `generated/`, then compared byte-for-byte with the preserved reference files. F318 is also checked against the original Kaggle download.

### 7.3 Audit original data and run the labeled CPU baseline

After placing official files under `data/`:

```powershell
python verify_all.py --data-dir data
python audit/audit_data.py data/train.csv data/Test.csv --sample data/Submission.csv
.\.venv\Scripts\python.exe -m pip install -r requirements-validation.txt
.\.venv\Scripts\python.exe audit/baseline_oof.py data/train.csv
```

Expected: original data hashes pass, the test ID set matches each selected submission, and baseline metrics agree with Section 6.3 to the displayed precision. See [`REPRODUCE.md`](REPRODUCE.md) for details and platform-specific commands.

---

### 7.4 Original GPU training in Google Colab

The archived notebooks were developed and run by Khoa on Google Colab. They contain the actual model training and stacking source; the CPU verification commands in Sections 7.1–7.3 are a separate execution mode.

| Notebook | Role | Original output location |
|:--|:--|:--|
| [`notebooks/pipeline.ipynb`](notebooks/pipeline.ipynb) | S1-mix and S1-iso model training and two-stage stacking | `test_data/runs/final/submissions/` |
| [`notebooks/benchmark2_colab.ipynb`](notebooks/benchmark2_colab.ipynb) | S4 / Benchmark 2 training and evaluation | `test_data/runs/bench2/submissions/` |

**Colab runtime setup**

1. Download the authorized repository and extract the two `.ipynb` files. Open [Google Colab](https://colab.research.google.com/) and choose **File → Upload notebook**. Upload the desired original notebook.
2. Select **Runtime → Change runtime type → GPU**. Connect and check GPU availability in a new cell:

```python
import torch
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

3. In the notebook configuration cell, set the path to the authorized Google Drive data folder:

```python
DATA_DIR = "/content/drive/MyDrive/test_data"
MOUNT_DRIVE = True
CACHE_TAG = "v1"
```

The setup cell mounts Google Drive and installs the original Colab dependencies. The code reads the data folder and reuses compatible artifacts in `DATA_DIR/runs/v1/cache/`. If using an existing team cache, ensure the instructor has permission to access the Drive folder and uses an authorized copy; the repository does not itself grant Drive access. The original hardware was an RTX PRO 6000 Blackwell server-class GPU (~96 GB VRAM), so available Colab GPUs may omit some heavy models. Colab resources vary by allocation and subscription ([Colab FAQ](https://research.google.com/colaboratory/faq.html)).

4. Before running all notebook cells, confirm the input provenance and configuration. The recovered original notebooks refer to an unverified test split; the official archive itself contains only train.csv, Test.csv and Submission.csv. Do not construct hidden partitions or run using unverified partition files. The GPU archive is provided for technical inspection and conditional rerunning with legitimate inputs. A complete verified raw-data-to-model GPU run is currently unavailable.
5. With the appropriate verified inputs and compatible environment, use **Runtime → Run all** to execute the original notebook. Expected output directories are listed above. The recovered B10/v8 predictors remain available as CSVs, while their original training code is missing.

For immediate grading, use the verified CPU ensemble route in Section 7.2. It reconstructs the actual selected submission without needing the GPU cache.

---

## 8. Hardware, Runtime & Reproducibility

| Stage | Hardware / environment | Runtime or status |
|:--|:--|:--|
| Verify all three submissions | CPU, Python standard library | ~0.07 s measured locally |
| Verify F318 from F337 | CPU, Python standard library | ~0.06 s measured locally |
| Rebuild F337 and F318 | CPU, pinned dependencies | ~1.3 s measured locally, after installation |
| Supplemental grouped CV | CPU; 15 labeled folds | Successfully rerun; wall time was not logged |
| Original S1 / S4 training (Google Colab) | NVIDIA RTX PRO 6000 Blackwell, ~96 GB VRAM; bf16 | Large cached run; full retraining time unavailable |
| Original B10 / v8 training | Source training artifacts incomplete | Original predictions recovered; full training unavailable |

The timings above are specific to the local verification environment and exclude installation.

### Reproduction scope and limitations

- **Verified:** all three selected submission files retain their exact hashes and official test IDs; the final F337/F318 ensemble is reproduced byte-for-byte from genuine team predictions. The supplementary labeled baseline is also reproducible.
- **Training archives:** S1 and S4 notebooks are stored for inspection, with the original dependency list. B10 and v8 are represented by their original prediction files. Full retraining requires additional code and a verified source for any external artifacts.
- **Fair evaluation:** Public leaderboard feedback informed blending and threshold selection. Historical synthetic selection analyses are decision-history experiments and are excluded from validation evidence. The team used AI assistance in analysis and blending code. No local command computes the official private score because the hidden test labels are unavailable.
- **Documentation:** [course rules excerpt](docs/assignment_rules_excerpt.md) and the team report explain the task and rubric. Preserve the final commit hash, repository URL and selected submission identifiers in the report.

---

**CO3029 Data Hiding — Semester 261.** Repository prepared for course assessment.
