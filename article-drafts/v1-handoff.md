# PKM-AI Draft v1 — Agent Handoff Document

This document captures the exact state, canonical data/results, formatting constraints, XML structure, and open items for `article-drafts/v1.docx` so any downstream agent can continue editing, upgrading to `v2.docx`, or finalizing submission with zero guesswork.

---

## 1. Project & Workspace Map

| Path | Role | Status |
| :--- | :--- | :--- |
| `article-drafts/v1.docx` | Current PKM-AI manuscript draft (Indonesian + English abstract + Lampiran 1–5) | **Renewed & aligned with `fix/v2.ipynb`** |
| `article-drafts/v1-handoff.md` | This agent handoff specification | Current |
| `article-template/namaketua_namaPT_PKM-AI (1).docx` | Official PKM-AI 2026 Word template | Source of truth for margins, headers/footers, styles, and Lampiran 1–5 |
| `fix/v2.ipynb` | **Canonical executed experiment notebook** (44 cells, complete outputs & figures) | **Current ground truth** |
| `fix/v1.ipynb` | Superseded notebook (had top 1–10 feature loop & `MaxAbsScaler`, cells 28–35 unexecuted) | Superseded |
| `Drafts/` & `Drafts_CUDA/` | Exploratory drafts (`john.ipynb`, `without_feature_select.ipynb`, etc.) | Historical only — do not cite in `v1.docx` |
| `introductory-paper/PhiUSIIL-...pdf` | Prasad & Chandra (2024), *Computers & Security* 136:103545 | Primary benchmark & literature source |
| `Group 2_Dataset Registration and Research Design Framework.pdf` | Team registration, Subtema 6 alignment, student names & NIMs | Source of truth for authorship & scope |

### Team Metadata (from Registration PDF)
- **Penulis 1 (Ketua Tim):** William Edric Harianto — NIM `1076012510036`
- **Penulis 2 (Anggota 1):** John Michael Dongalemba — NIM `1076012510031`
- **Penulis 3 (Anggota 2):** Albert Benedict Utama — NIM `1076012510002`
- **Penulis 4 (Terakhir & Korespondensi):** `[Nama Dosen Pendamping]` — `[email_dosen@univ.ac.id]` *(placeholder — PKM-AI requires advisor as last & corresponding author)*
- **Subtema:** Subtema 6 (Penguatan Pendidikan, Sains, dan Teknologi)

---

## 2. Canonical Experimental Ground Truth (`fix/v2.ipynb`)

Every number, table, and figure in `article-drafts/v1.docx` comes exclusively from `fix/v2.ipynb` (plus benchmark rows from Prasad & Chandra, 2024a).

### 2.1 Dataset & Cleaning (`fix/v2.ipynb` Cells 4–9)
- **Source:** UCI Machine Learning Repository ID `967` — PhiUSIIL Phishing URL (Website) Dataset (Prasad & Chandra, 2024a; 2024b).
- **Raw shape:** `235,795` rows × `55` columns (`54` features + `label`; `FILENAME` excluded by UCI as role `Other`).
- **Missing values:** `0`. **Exact full-row duplicates:** `0`.
- **Duplicate URLs:** `425` extra rows (`850` rows total, `0.18%` of dataset), **all labeled phishing (`0`)**, `0` conflicting labels, all `425` duplicate URLs have minor feature differences (re-scraped pages). Deduplicated via `drop_duplicates(subset='URL')` (`keep='first'`).
- **Cleaned unique URLs:** **`235,370`** rows:
  - Phishing (`0`): **`100,520`** (`42.71%`)
  - Legitimate (`1`): **`134,850`** (`57.29%`)
- **Dropped Columns:**
  - **4 string columns:** `URL` (`235,370` unique), `Domain` (`220,086` unique), `TLD` (`695` unique), `Title` (`197,782` unique) — high cardinality / non-numeric; structural properties already encoded numerically.
  - **3 external-data numeric features:** `URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb` — derived from external Open PageRank Top 10M legitimate list; `URLSimilarityIndex` causes near-perfect separation / target leakage.
- **Remaining numeric predictors:** **`47`** intrinsic features + `1` binary target (`df.shape == (235370, 48)`).

### 2.2 Feature Selection (`R² > 0.25`, Cell 13)
Pearson correlation $r$ and determination $R^2 = r^2$ against `label` across all 47 intrinsic numeric features selected **10 features**:

| Rank | Feature | Type | $r$ | $R^2$ |
|---:|---|---|---:|---:|
| 1 | `HasSocialNet` | Binary (0/1) | `0.783882` | `0.614470` |
| 2 | `HasCopyrightInfo` | Binary (0/1) | `0.743197` | `0.552342` |
| 3 | `HasDescription` | Binary (0/1) | `0.690011` | `0.476115` |
| 4 | `IsHTTPS` | Binary (0/1) | `0.610253` | `0.372409` |
| 5 | `DomainTitleMatchScore` | Continuous (0–100) | `0.584204` | `0.341294` |
| 6 | `HasSubmitButton` | Binary (0/1) | `0.578816` | `0.335028` |
| 7 | `IsResponsive` | Binary (0/1) | `0.548977` | `0.301376` |
| 8 | `URLTitleMatchScore` | Continuous (0–100) | `0.538844` | `0.290353` |
| 9 | `SpacialCharRatioInURL` | Continuous (0–1) | `-0.533003` | `0.284092` |
| 10 | `HasHiddenFields` | Binary (0/1) | `0.507715` | `0.257775` |

- Next features below cutoff: `HasFavicon` (`R² = 0.243648`), `CharContinuationRate` (`R² = 0.218240`).
- Key multicollinearity: `DomainTitleMatchScore` vs `URLTitleMatchScore` (`r = 0.96`, `R² = 0.92`).

### 2.3 Tuning & CV Design (Cells 23–30)
- **Sample:** Stratified `SAMPLE_PCT = 0.01` (`random_state=0`) → **`2,353` rows**, `X.shape = (2353, 10)` cast to `float32`. *(Note: Cell 2 code has a stale comment `# 5% sampling` next to `SAMPLE_PCT = 0.01` — actual execution is 1%.)*
- **CV:** `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)` → **`25` folds** (`1,882` train / `471` test per fold; `11,765` cumulative OOF predictions).
- **Pipeline:** `Pipeline([('scaler', ...), ('knn', KNeighborsClassifier(algorithm='brute', n_jobs=1))])` (prevents scaling leakage; brute-force on `float32` speeds vectorized distance on binary-heavy data).
- **Search Space (`252` combinations × `25` folds = `6,300` fits):**
  - **Scalers (3):** `MinMaxScaler`, `StandardScaler`, `RobustScaler` (`MaxAbsScaler` intentionally omitted because all 10 features are non-negative with minimum `0`, making it identical to `MinMaxScaler`).
  - **Metrics (2):** `manhattan`, `euclidean`.
  - **Weights (2):** `uniform`, `distance`.
  - **Odd $k$ (21 values):** `3, 5, ..., 43` (`max_k = floor(sqrt(1882)) = 43`).
- **Ranking Criterion:** Primary = **Phishing Recall (`pos_label=0`)**, tie-breaker = **Macro F1**.

### 2.4 Tuning Results — All 12 `(Scaler, Metric, Weights)` Best-$k$ Setups (Cell 34)

| Rank | Scaler | Metric | Weights | $k$ | Accuracy | Phishing Prec. | Phishing Recall (±SD) | Macro F1 (±SD) |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | **Standard** | **manhattan** | **uniform** | **9** | `0.973820` | `0.962879` | `0.976517 (±0.009389)` | `0.973300 (±0.005532)` |
| 2 | **Robust** | **manhattan** | **distance** | **19** | `0.976542` | `0.968904` | `0.976517 (±0.009067)` | `0.976056 (±0.005668)` |
| 3 | **Robust** | **euclidean** | **distance** | **19** | `0.976626` | `0.969300` | `0.976318 (±0.008706)` | `0.976141 (±0.005342)` |
| 4 | Standard | euclidean | distance | 13 | `0.975862` | `0.967577` | `0.976318 (±0.011282)` | `0.975363 (±0.006012)` |
| 5 | Standard | manhattan | distance | 19 | `0.975946` | `0.968320` | `0.975721 (±0.010929)` | `0.975445 (±0.005487)` |
| 6 | Robust | euclidean | uniform | 9 | `0.973991` | `0.964213` | `0.975522 (±0.009431)` | `0.973467 (±0.005048)` |
| 7 | MinMax | euclidean | uniform | 9 | `0.972971` | `0.961890` | `0.975522 (±0.009639)` | `0.972433 (±0.005527)` |
| 8 | MinMax | manhattan | uniform | 9 | `0.972971` | `0.961890` | `0.975522 (±0.009942)` | `0.972433 (±0.005495)` |
| 9 | Robust | manhattan | uniform | 9 | `0.973736` | `0.963992` | `0.975124 (±0.010244)` | `0.973206 (±0.005673)` |
| 10 | Standard | euclidean | uniform | 9 | `0.973225` | `0.963402` | `0.974527 (±0.010838)` | `0.972683 (±0.005378)` |
| 11 | MinMax | euclidean | distance | 43 | `0.973906` | `0.965573` | `0.973731 (±0.011477)` | `0.973364 (±0.005918)` |
| 12 | MinMax | manhattan | distance | 43 | `0.973991` | `0.966141` | `0.973333 (±0.011422)` | `0.973448 (±0.006096)` |

> **Important analytical nuance:** Rank 1 (`Standard + manhattan + uniform, k=9`) and Rank 2 (`Robust + manhattan + distance, k=19`) have identical Phishing Recall to 6 decimal places (`0.976517`), differing only at floating-point noise, while Rank 2/3 (`Robust + distance, k=19`) outperform Rank 1 on Accuracy (`+0.27%`/`+0.28%`), Phishing Precision (`+0.60%`/`+0.64%`), Macro F1 (`+0.28%`), and lower fold SD (`±0.0087`). Both are explicitly discussed in `v1.docx`.

### 2.5 Final Model Out-of-Fold Evaluation (`Standard + manhattan + uniform, k=9`, Cells 39–42)
- **Cumulative OOF Confusion Matrix (`11,765` predictions across 25 folds):**
  - `TP₀` (Actual Phishing → Pred Phishing): **`4,907`**
  - `FN₀` (Actual Phishing → Pred Legitimate / *missed phishing*): **`118`** (`2.35%` of `5,025`)
  - `FP₀` (Actual Legitimate → Pred Phishing / *false alarms*): **`190`** (`2.82%` of `6,740`)
  - `TN₀` (Actual Legitimate → Pred Legitimate): **`6,550`**
- **Aggregate Metrics:**
  - Accuracy: **`0.9738`** (`97.38%`)
  - Phishing (0): Precision **`0.9627`**, Recall **`0.9765`**, F1 **`0.9696`**
  - Legitimate (1): Precision **`0.9823`**, Recall **`0.9718`**, F1 **`0.9770`**
  - Macro avg: Precision **`0.9725`**, Recall **`0.9742`**, **Macro F1 = `0.9733`**

---

## 3. PhiUSIIL Paper Benchmark Context (Prasad & Chandra, 2024a)

- **Positive class difference:** Prasad & Chandra (2024a, Section 5.2) define **Legitimate (`1`) = Positive** and include `URLSimilarityIndex`, `TLDLegitimateProb`, and `URLCharProb`. Our study defines **Phishing (`0`) = Positive** and drops all three external-data features.
- **Key Table 3 & Table 7 numbers cited in `v1.docx` (Tabel 3):**
  - `XGBClassifier`: Acc `0.99993`, F1 `0.99994`, MCC `0.99985`, Time `12s`
  - `LightGBM`: Acc `0.99990`, F1 `0.99992`, MCC `0.99981`, Time `1s`
  - `CatBoost`: Acc `0.99987`, F1 `0.99989`, Recall `0.99996`, Time `35s`
  - `RandomForest`: Acc `0.99982`, F1 `0.99984`, Time `21s`
  - `DecisionTree`: Acc `0.99866`, F1 `0.99883`, Time `2s`
  - `PhiUSIIL Pre-trained 90:10`: Acc `0.99792`, F1 `0.99817`, Time `71s`
  - `LogisticRegression`: Acc `0.99654`, F1 `0.99698`, Time `2s`
  - `Kneighbors` (untuned baseline): Acc `0.99378`, Prec `0.99330`, Rec `0.99583`, F1 `0.99456`, MCC `0.98729`, Time `43s`

---

## 4. Structure & Formatting of `article-drafts/v1.docx`

- **Template compliance:** Built directly by patching `word/document.xml` and `word/_rels/document.xml.rels` of `article-template/namaketua_namaPT_PKM-AI (1).docx`. Preserves A4 (`11907×16840` twips), 4-3-3-3 cm margins (`left=2275`, `top/right/bottom=1699`), headers/footers, section break (`body[89]`), and **Lampiran 1–5** intact (including cloned **Anggota Kelompok 2** with fixed `A./B./C.` headings and pre-filled team names/NIMs).
- **Verified Limits:**
  - **Judul:** 18 words (limit ≤ 20, ALL CAPS, no abbreviations).
  - **ABSTRAK:** ≤ 250 words (single-spaced, TNR 12pt), 5 keywords.
  - **ABSTRACT:** ≤ 250 words (single-spaced, TNR 12pt), 5 keywords.
  - **Daftar Pustaka:** 12 verified references, all published 2021–2024 (≤ 5 years for PKM-AI 2026), Harvard style, alphabetical, **all author names written in full (zero `et al.`/`dkk.`)**, `dan` before last author, italicized journal names, hanging indent `540` twips, 1.15 spacing. Every citation in the text matches Daftar Pustaka 1-to-1.
- **Embedded Figures (extracted directly from `fix/v2.ipynb`):**
  - `rId101` (`word/media/gambar1_class_dist.png`): **Gambar 1** — Target class distribution (`Cell 11`).
  - `rId102` (`word/media/gambar2_heatmaps.png`): **Gambar 2** — Side-by-side Pearson $r$ & $R^2$ heatmaps (`Cell 16`).
  - `rId103` (`word/media/gambar3_tuning_curves.png`): **Gambar 3** — 5×5 CV Phishing Recall & Macro F1 vs odd $k$ across 12 configs (`Cell 36`).
  - `rId104` (`word/media/gambar4_confusion_matrix.png`): **Gambar 4** — Cumulative OOF Confusion Matrix (`Cell 42`).
- **Tables (PKM-AI horizontal-only borders, TNR 11pt bold caption above):**
  - **Tabel 1:** Top-10 $R^2$-selected features from 47 intrinsic predictors.
  - **Tabel 2:** Best-$k$ summary for all 12 `(Scaler, Metric, Weights)` configurations (5×5-Fold CV).
  - **Tabel 3:** Benchmark comparison of our leak-free KNN vs Prasad & Chandra (2024a).

---

## 5. Technical Note for Agents Editing `v1.docx`

- `python-docx` is **not** installed in the default Python environment (only stdlib `zipfile`, `xml.etree.ElementTree`, and `PIL` are required).
- When modifying `v1.docx` via XML:
  - Keep `body` elements starting from the section-break paragraph right before `LAMPIRAN` untouched (so Lampiran 1–5 tables, headers, footers, and page numbering remain valid).
  - Register `w`, `r`, `wp`, `a`, `pic` namespaces before `ET.tostring`.
  - Printable text width is **`7933` dxa** (~`5.51 in` / `5,037,000 EMU`). Keep table `sum(col_widths) <= 7933` and image widths `<= 5,020,000 EMU`.
  - Always visually verify rendered pages with `read_file(..., DocumentOptions={ContentLayers: ["page_image"]})` after regenerating to catch word-wrapping or pagination splits.

---

## 6. Open Items / Next Steps for `v2.docx` or Final Submission

1. **Fill institutional & personal placeholders in `v1.docx`:**
   - Author block: `[Nama Dosen Pendamping]`, `[Program Studi/Fakultas]`, `[Nama Perguruan Tinggi]`, `[Kota/Kabupaten, Provinsi]`, `[email_dosen@univ.ac.id]`.
   - Ucapan Terima Kasih & Kontribusi Penulis: replace bracketed placeholders.
   - Lampiran 1: complete Jenis Kelamin, Program Studi, TTL, Email, HP, Kegiatan Kemahasiswaan, Penghargaan, Dosen Pendamping biodata, dates, and wet signatures.
   - Lampiran 2: fill `[Program Studi]` / `[Bidang Ilmu]` and advisor name.
   - Lampiran 3–5: fill institutional fields, materai Rp10.000, signatures, and attach similarity check result (Turnitin/iThenticate).
2. **Optional scientific upgrades (if revising `fix/v2.ipynb` → `v3.ipynb`):**
   - Fix the minor comment typo in `fix/v2.ipynb` Cell 2 (`SAMPLE_PCT = 0.01 # 5% sampling` → `# 1% sampling`).
   - Consider evaluating the winning `Standard+manhattan+uniform (k=9)` and runner-up `Robust+euclidean/manhattan+distance (k=19)` on a **larger stratified sample (e.g., 5–10%) or full 235,370-row 5-fold CV**, since KNN accuracy increases with training-set density.
   - Consider **nested CV** (computing $R^2$ inside each training fold and using a held-out test split) to eliminate the slight optimism noted in `fix/v2.ipynb` Cell 43.
   - Consider running **LightGBM / XGBoost without the 3 external-data features** for an apples-to-apples leak-free benchmark against KNN.
   - Check whether the team wants `RobustScaler + manhattan + distance (k=19)` selected as `final_model` if tie-breaking tolerance (e.g. rounding recall to 4 decimals) is applied, since it ties Rank 1 at `0.9765` Phishing Recall while gaining `+0.28%` Macro F1 and `+0.60%` Phishing Precision.
