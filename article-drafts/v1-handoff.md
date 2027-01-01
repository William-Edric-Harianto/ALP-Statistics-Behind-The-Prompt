# PKM-AI Draft v1 (10% Stratified Sample) — Agent Handoff Document

This document captures the exact state, canonical data/results, formatting constraints, XML structure, and open items for `article-drafts/v1.docx` (renewed from the completed **10% stratified sample run** saved in `fix/v2-10pct.ipynb`) so any downstream agent can continue editing or finalizing submission with zero guesswork.

---

## 1. Project & Workspace Map

| Path | Role | Status |
| :--- | :--- | :--- |
| `article-drafts/v1.docx` | Current PKM-AI manuscript draft (Indonesian + English abstract + Lampiran 1–5) | **Renewed & aligned with `fix/v2-10pct.ipynb` (10% run)** |
| `article-drafts/v1-handoff.md` | This agent handoff specification | Current |
| `article-template/namaketua_namaPT_PKM-AI (1).docx` | Official PKM-AI 2026 Word template | Source of truth for margins, headers/footers, styles, and Lampiran 1–5 |
| `fix/v2-10pct.ipynb` | **Canonical executed 10% notebook** (`23,537` rows, `20,400` fits, complete outputs & figures) | **Current ground truth (frozen copy of `fix/v2.ipynb`)** |
| `fix/v2.ipynb` | Active working notebook (identical to `fix/v2-10pct.ipynb` at commit time) | Completed 10% run |
| `fix/v1.ipynb` | Superseded notebook (had top 1–10 feature loop & `MaxAbsScaler`, unexecuted) | Superseded |
| `Drafts/` & `Drafts_CUDA/` | Exploratory drafts (`john.ipynb`, `without_feature_select.ipynb`, CUDA engine) | Historical only — do not cite in `v1.docx` |
| `introductory-paper/PhiUSIIL-...pdf` | Prasad & Chandra (2024), *Computers & Security* 136:103545 | Primary benchmark & literature source |
| `Group 2_Dataset Registration and Research Design Framework.pdf` | Team registration, Subtema 6 alignment, student names & NIMs | Source of truth for authorship & scope |

### Team Metadata (from Registration PDF)
- **Penulis 1 (Ketua Tim):** William Edric Harianto — NIM `1076012510036`
- **Penulis 2 (Anggota 1):** John Michael Dongalemba — NIM `1076012510031`
- **Penulis 3 (Anggota 2):** Albert Benedict Utama — NIM `1076012510002`
- **Penulis 4 (Terakhir & Korespondensi):** `[Nama Dosen Pendamping]` — `[email_dosen@univ.ac.id]` *(placeholder — PKM-AI requires advisor as last & corresponding author)*
- **Subtema:** Subtema 6 (Penguatan Pendidikan, Sains, dan Teknologi)

---

## 2. Canonical Experimental Ground Truth (`fix/v2-10pct.ipynb`)

Every number, table, and figure in `article-drafts/v1.docx` comes exclusively from `fix/v2-10pct.ipynb` (plus benchmark rows from Prasad & Chandra, 2024a).

### 2.1 Dataset & Cleaning (Cells 4–9)
- **Source:** UCI Machine Learning Repository ID `967` — PhiUSIIL Phishing URL (Website) Dataset (Prasad & Chandra, 2024a; 2024b).
- **Raw shape:** `235,795` rows × `55` columns (`54` features + `label`; `FILENAME` excluded by UCI as role `Other`).
- **Missing values:** `0`. **Exact full-row duplicates:** `0`.
- **Duplicate URLs:** `425` extra rows (`850` rows total, `0.18%` of dataset), **all labeled phishing (`0`)**, `0` conflicting labels, all `425` duplicate URLs have minor feature differences (re-scraped pages). Deduplicated via `drop_duplicates(subset='URL')` (`keep='first'`).
- **Cleaned unique URLs:** **`235,370`** rows:
  - Phishing (`0`): **`100,520`** (`42.71%`)
  - Legitimate (`1`): **`134,850`** (`57.29%`)
- **Dropped Columns:**
  - **4 string columns:** `URL` (`235,370` unique), `Domain` (`220,086` unique), `TLD` (`695` unique), `Title` (`197,782` unique).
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
- **Sample:** Stratified `SAMPLE_PCT = 0.1` (`random_state=0`) → **`23,537` rows**, `X.shape = (23537, 10)` cast to `float32`.
- **CV:** `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)` → **`25` folds** (`18,829` train / `4,708` test per fold; `117,685` cumulative OOF predictions).
- **Pipeline:** `Pipeline([('scaler', ...), ('knn', KNeighborsClassifier(algorithm='brute', n_jobs=1))])` with `GridSearchCV(..., n_jobs=8, pre_dispatch='n_jobs')` under `threadpool_limits(1)` + `parallel_backend('threading')`.
- **Search Space (`816` combinations × `25` folds = `20,400` fits):**
  - **Scalers (3):** `MinMaxScaler`, `StandardScaler`, `RobustScaler` (`MaxAbsScaler` omitted because all 10 features are non-negative with minimum `0`, making it identical to `MinMaxScaler`).
  - **Metrics (2):** `manhattan`, `euclidean`.
  - **Weights (2):** `uniform`, `distance`.
  - **Odd $k$ (68 values):** `3, 5, ..., 137` (`max_k = floor(sqrt(18,829)) = 137`).
- **Total Tuning Runtime (Cell 30):** **`121m 33.02s` (`7,293.02` seconds)**.
- **Ranking Criterion:** Primary = **Phishing Recall (`pos_label=0`)**, tie-breaker = **Macro F1**.

### 2.4 Tuning Results — All 12 `(Scaler, Metric, Weights)` Best-$k$ Setups (Cell 34)

| Rank | Scaler | Metric | Weights | $k$ | Accuracy | Phishing Prec. | Phishing Recall (±SD) | Macro F1 (±SD) |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | **Standard** | **euclidean** | **uniform** | **7** | `0.981501` | `0.978078` | `0.978631 (±0.004445)` | `0.981100 (±0.001834)` |
| 2 | **Standard** | **euclidean** | **distance** | **25** | `0.981425` | `0.977943` | `0.978591 (±0.003452)` | `0.981023 (±0.001461)` |
| 3 | **Standard** | **manhattan** | **uniform** | **7** | `0.981527` | `0.978269` | `0.978492 (±0.004370)` | `0.981125 (±0.001731)` |
| 4 | Standard | manhattan | distance | 27 | `0.981221` | `0.977801` | `0.978253 (±0.003431)` | `0.980814 (±0.001358)` |
| 5 | Robust | manhattan | distance | 11 | `0.981111` | `0.977891` | `0.977895 (±0.004029)` | `0.980699 (±0.001494)` |
| 6 | Robust | euclidean | distance | 9 | `0.980975` | `0.977636` | `0.977835 (±0.004141)` | `0.980561 (±0.001501)` |
| 7 | Robust | manhattan | uniform | 5 | `0.980915` | `0.977552` | `0.977775 (±0.003869)` | `0.980500 (±0.001627)` |
| 8 | Robust | euclidean | uniform | 5 | `0.980856` | `0.977435` | `0.977756 (±0.003644)` | `0.980440 (±0.001600)` |
| 9 | MinMax | manhattan | distance | 11 | `0.980941` | `0.977921` | `0.977457 (±0.004077)` | `0.980525 (±0.001490)` |
| 10 | MinMax | euclidean | distance | 11 | `0.980873` | `0.977898` | `0.977318 (±0.004049)` | `0.980455 (±0.001500)` |
| 11 | MinMax | manhattan | uniform | 5 | `0.980677` | `0.977711` | `0.977039 (±0.004174)` | `0.980255 (±0.001782)` |
| 12 | MinMax | euclidean | uniform | 5 | `0.980465` | `0.977567` | `0.976681 (±0.004108)` | `0.980037 (±0.001787)` |

> **Key empirical findings at 10% (`23,537` rows):**
> - **Strict scaler hierarchy:** `StandardScaler` swept Ranks 1–4, `RobustScaler` Ranks 5–8, and `MinMaxScaler` Ranks 9–12 across all metrics and weights.
> - **Weights × $k$ behavior:** `uniform` peaks sharply at small $k$ (`5–7`) and degrades significantly as $k$ grows, whereas `distance` stays stable across larger $k$ (`9–27` optimal, remaining strong up to `k=137`) with ~22% lower fold-to-fold recall SD (`±0.0034–0.0035` vs `±0.0044`).
> - **Top-3 comparison:** Rank 1 (`Standard + euclidean + uniform, k=7`) wins Phishing Recall (`0.978631`), Rank 2 (`Standard + euclidean + distance, k=25`) nearly ties Recall (`0.978591`) with lower variance (`±0.003452`), and Rank 3 (`Standard + manhattan + uniform, k=7`) edges out Accuracy (`0.981527`), Precision (`0.978269`), and Macro F1 (`0.981125`).

### 2.5 Final Model Out-of-Fold Evaluation (`Standard + euclidean + uniform, k=7`, Cells 39–42)
- **Cumulative OOF Confusion Matrix (`117,685` predictions across 25 folds):**
  - `TP₀` (Actual Phishing → Pred Phishing): **`49,189`**
  - `FN₀` (Actual Phishing → Pred Legitimate / *missed phishing*): **`1,071`** (`2.13%` of `50,260`)
  - `FP₀` (Actual Legitimate → Pred Phishing / *false alarms*): **`1,104`** (`1.64%` of `67,425`)
  - `TN₀` (Actual Legitimate → Pred Legitimate): **`66,321`**
- **Aggregate Metrics:**
  - Accuracy: **`0.9815`** (`98.15%`)
  - Phishing (0): Precision **`0.9780`**, Recall **`0.9787`**, F1 **`0.9784`** (support `50,260`)
  - Legitimate (1): Precision **`0.9841`**, Recall **`0.9836`**, F1 **`0.9839`** (support `67,425`)
  - Macro avg: Precision **`0.9811`**, Recall **`0.9812`**, **Macro F1 = `0.9811`**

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
- **Embedded Figures (extracted directly from `fix/v2-10pct.ipynb`):**
  - `rId101` (`word/media/gambar1_class_dist.png`): **Gambar 1** — Target class distribution (`Cell 11`).
  - `rId102` (`word/media/gambar2_heatmaps.png`): **Gambar 2** — Side-by-side Pearson $r$ & $R^2$ heatmaps (`Cell 16`).
  - `rId103` (`word/media/gambar3_tuning_curves.png`): **Gambar 3** — 5×5 CV Phishing Recall & Macro F1 vs odd $k$ (`3–137`) across 12 configs (`Cell 36`).
  - `rId104` (`word/media/gambar4_confusion_matrix.png`): **Gambar 4** — Cumulative OOF Confusion Matrix (`117,685` evaluations, `Cell 42`).
- **Tables (PKM-AI horizontal-only borders, TNR 11pt bold caption above):**
  - **Tabel 1:** Top-10 $R^2$-selected features from 47 intrinsic predictors.
  - **Tabel 2:** Best-$k$ summary for all 12 `(Scaler, Metric, Weights)` configurations (5×5-Fold CV, 10% sample).
  - **Tabel 3:** Benchmark comparison of our 10% leak-free KNN vs Prasad & Chandra (2024a).

---

## 5. Technical Note for Agents Editing `v1.docx`

- `python-docx` is **not** installed in the default Python environment (only stdlib `zipfile`, `xml.etree.ElementTree`, and `PIL` are required).
- When modifying `v1.docx` via XML:
  - Keep `body` elements starting from the section-break paragraph right before `LAMPIRAN` untouched (so Lampiran 1–5 tables, headers, footers, and page numbering remain valid).
  - Register `w`, `r`, `wp`, `a`, `pic` namespaces before `ET.tostring`.
  - Printable text width is **`7933` dxa** (~`5.51 in` / `5,037,000 EMU`). Keep table `sum(col_widths) <= 7933` and image widths `<= 5,020,000 EMU`.
  - Always visually verify rendered pages with `read_file(..., DocumentOptions={ContentLayers: ["page_image"]})` after regenerating to catch word-wrapping or pagination splits.

---

## 6. Remaining Open Items Before Submission

1. **Fill institutional & personal placeholders in `article-drafts/v1.docx`:**
   - Author block: `[Nama Dosen Pendamping]`, `[Program Studi/Fakultas]`, `[Nama Perguruan Tinggi]`, `[Kota/Kabupaten, Provinsi]`, `[email_dosen@univ.ac.id]`.
   - Ucapan Terima Kasih & Kontribusi Penulis: replace bracketed placeholders.
   - Lampiran 1: complete Jenis Kelamin, Program Studi, TTL, Email, HP, Kegiatan Kemahasiswaan, Penghargaan, Dosen Pendamping biodata, dates, and wet signatures.
   - Lampiran 2: fill `[Program Studi]` / `[Bidang Ilmu]` and advisor name.
   - Lampiran 3–5: fill institutional fields, materai Rp10.000, signatures, and attach similarity check result (Turnitin/iThenticate).
2. **Optional future-work extensions (out of scope for current v1, stopped at 10% per user instruction):**
   - Nested CV (computing $R^2$ inside each training fold) + leak-free LightGBM/XGBoost comparison without the 3 external-data features.
