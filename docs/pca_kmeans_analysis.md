# Part 4: numeric-only PCA and K-means

Unsupervised analysis of the seven engineered numeric measurements. This is
**descriptive work**: nothing here feeds a model, and nothing here supports a
predictive-performance claim.

Reproduce (needs the verified dataset; see `data/README.md`):

```bash
python -m scripts.run_pca_kmeans
```

Code: `src/unsupervised.py` (analysis functions), `scripts/run_pca_kmeans.py`
(protocol, figures, outputs). Tests: `tests/test_unsupervised.py`. All outputs
are in `reports/pca_kmeans/`; every number below is taken from those files.

## 1. Protocol

| Item | Setting |
|---|---|
| Cohort | 10,207 visits, 147 hospitals (the Part 1 modelling population) |
| Inputs | 7 engineered numeric measurements: `arrival_minutes`, `temp_f`, `pulse_bpm`, `resp_rate`, `bp_systolic`, `bp_diastolic`, `spo2_pct` |
| Not used | method flags, categorical codes, reason-for-visit, hospital identifiers, **`IMMEDR`** |
| Primary preprocessing | Median imputation, then standardisation (the Part 1 numeric block, without binary missingness indicators), fitted on primary training rows |
| Complete-case preprocessing | Select rows with all seven original training measurements observed, then independently fit a scaler and full-rank PCA on those rows; no imputer is needed |
| Fit partition | Training hospitals of outer fold 0 of the shared `StratifiedGroupKFold` split (seed 42): **8,167 visits, 116 hospitals**. The **2,040 visits from 31 held-out hospitals** are transformed only. |
| PCA | full rank (7 components), `random_state=42` |
| K-means | k grid **2–8**, `n_init=10`, `random_state=42`, Euclidean distance on the standardised matrix |
| k selection rule | Highest mean silhouette on the training partition, computed on all rows with no subsampling. Ties at 4 decimal places go to the smaller k. Inertia and Davies–Bouldin are reported as diagnostics only. |
| Stability checks | PCA and the k search are repeated on all five outer-fold training partitions. At the chosen k, the clustering is refitted per fold and per seed (0–9). The complete-case sensitivity independently fits scaling, PCA and K-means using only complete rows from fold 0 training hospitals. |

**Why a training partition, and not the full data?** The outputs do not feed a
model, so a full-data fit would also have been defensible as descriptive work.
Fitting on training hospitals only and projecting held-out hospitals lets us
check whether the structure carries over to hospitals the fit never saw. It
also guarantees that nothing learned here could leak if the transform were
ever reused alongside the Part 2/3 models, which use the same split.

**Target isolation.** The fitting functions take no `y` argument.
`numeric_matrix` rejects `IMMEDR` and the hospital identifiers if they are
passed in, and a test checks every fitting signature. `IMMEDR` is used in only
two places, both after the clusters are fixed:
`cluster_target_distribution_posthoc.csv` and the overlay figure
`pca_two_component_immedr_posthoc.png`. One indirect contact is disclosed:
`StratifiedGroupKFold` balances `IMMEDR` across folds, so the target affects
*which hospitals* are held out. It never affects any fitted parameter.

**Clustering space.** K-means runs on the standardised 7-feature matrix.
Because a full-rank PCA is a rotation, which preserves Euclidean distances,
this is the same as clustering all seven PC scores. The PC1/PC2 figure is a
2-D view of a 7-D clustering.

## 2. PCA results

Figure: `pca_scree.png`. Tables: `pca_explained_variance.csv`, `pca_loadings.csv`.

| Component | Share (train) | Cumulative (train) | Share (held-out, train axes) |
|---|---|---|---|
| PC1 | 25.5% | 25.5% | 21.3% |
| PC2 | 21.8% | 47.3% | 23.2% |
| PC3 | 14.7% | 62.0% | 15.4% |
| PC4 | 13.9% | 75.9% | 14.9% |
| PC5 | 11.1% | 87.0% | 11.4% |
| PC6 | 7.8% | 94.8% | 8.0% |
| PC7 | 5.2% | 100% | 5.9% |

**The spectrum is flat.** If the seven features were uncorrelated, each
component would carry 1/7 = 14.3%. PC1 carries 25.5%, two components reach
only 47%, and five are needed to pass 85%. The numeric measurements share
little variance, which fits the Part 1 audit finding that the vital signs are
weakly structured. Two components cannot summarise this block.

**Loadings, read as weights on standardised features only.** The sign of each
component is arbitrary.

- **PC1** weights `pulse_bpm` (+0.51), `resp_rate` (+0.47) and `temp_f`
  (+0.42) against `bp_systolic` (−0.45) and `bp_diastolic` (−0.37).
- **PC2** weights all five of those features in the same direction, mostly
  `bp_diastolic` (+0.61) and `bp_systolic` (+0.54).
- **PC3 and PC4** are almost entirely `arrival_minutes` and `spo2_pct`. Their
  eigenvalues (1.03 and 0.97) are close to 1, the value for a feature that
  shares no variance with the others. Because the two eigenvalues are nearly
  equal, the split between PC3 and PC4 is not identifiable: any rotation
  within that plane fits about as well. Neither component should be read
  individually.

**The structure carries over to held-out hospitals.** Train axes capture
similar shares of held-out variance (PC1+PC2: 44.5% vs 47.3%). Across the
five training partitions, PC1 ranges 24.6–25.5% and PC1+PC2 ranges 46.3–47.3%
(`stability_across_folds.csv`).

**The complete-case comparison is an independent fit.** Complete cases are
selected from the original fold 0 training measurements before any
transformation; their scaler and PCA are fitted from that subset only.
Held-out hospitals and target values do not enter this sensitivity pipeline.
Of 8,167 training visits, 6,975 are complete. Independently refitted axes have
absolute cosines 0.91, 0.91, and 0.97–1.00 with the primary axes; PC1 and PC2
explain 24.2% and 20.2% of complete-case variance, respectively
(`pca_complete_case_sensitivity.csv`). These axes and variance shares
describe separately fitted transformations.

## 3. K-means results

### k selection

Figure: `kmeans_k_selection.png`. Tables: `kmeans_k_search.csv`,
`kmeans_k_selection.csv`, `kmeans_k_search_all_folds.csv`.

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Silhouette (fold 0 train) | **0.364** | 0.198 | 0.202 | 0.168 | 0.176 | 0.156 | 0.157 |
| Smallest cluster share | 14.0% | 10.3% | 0.3% | 0.3% | 0.3% | 0.3% | 0.3% |

Under the pre-declared rule, **k = 2** (training silhouette 0.364; held-out
silhouette 0.364). Silhouettes for k ≥ 3 lie between 0.16 and 0.20, which is
weak structure. From k = 4 upward, one cluster of about 26 visits (0.3%) is
split off around extreme `spo2_pct` values. This is an outlier artifact, not a
group.

### Cluster profiles (primary fit, k = 2)

Figure: `kmeans_centroid_heatmap.png`. Tables: `kmeans_centroids_z.csv`,
`cluster_profiles.csv`. Medians and IQRs below use **observed values only**.
Imputed cells are excluded, and each feature's missing share is listed
separately in the CSV.

| | Cluster 0 (train) | Cluster 1 (train) | Cluster 1 (held-out) |
|---|---|---|---|
| Visits (share) | 7,027 (86.0%) | 1,140 (14.0%) | 204 (10.0%) |
| Centroid (SD from training mean) | all within ±0.3 | `pulse_bpm` +1.6, `resp_rate` +1.4, `temp_f` +1.2, `bp_systolic` −0.5 | same centroid (assigned, not refitted) |
| `pulse_bpm` median [IQR] | 86 [75–98] | 129 [115–145] | 121 [108–135] |
| `resp_rate` median [IQR] | 18 [16–20] | 26 [22–32] | 24 [20–28] |
| `temp_f` median [IQR] | 98.1 [97.6–98.4] | 98.9 [98.2–100.2] | 99.1 [98.4–100.6] |
| `bp_systolic` median [IQR] | 134 [120–151] | 117 [105–131] | 121 [109–138] |
| `bp_systolic` missing share | 4.2% | **37.9%** | 22.1% |

The clusters are labelled only by these feature values. They are not
patient types, presentations or acuity groups. Two features a clinical
reading would need are absent by design: age (excluded as target-leaking)
and the presenting complaint (not used in this numeric-only analysis).
Without them, no clinical entity can be named.

### The k = 2 result is largely an imputation artifact

`pca_two_component_bp_imputation.png` and `cluster_by_missingness.csv` show
this directly:

- Visits with imputed blood pressure share one standardised BP value, so in
  PC1/PC2 they lie on a straight line (correlation 0.98 between their PC1 and
  PC2 scores). The thin diagonal arm in the cluster scatter is these visits.
- **59.2%** of training visits with imputed BP fall in cluster 1, against
  **9.4%** of visits with observed BP. Across all seven measurements, 42.4%
  of visits with any imputed value fall in cluster 1, against 9.1% of visits
  with none. As a result, 37.9% of cluster 1 has imputed systolic BP, against
  4.2% of cluster 0.
- **Independent complete-case refit** (`kmeans_complete_case_sensitivity.csv`):
  the complete-case rows use their own scaler and PCA, both fitted only on
  complete fold 0 training visits. The K-means grid and selection rule are
  rerun in that independently transformed space. The rule selects **k = 4**
  (silhouette **0.181**); cluster shares are 53.7%, 36.8%, 9.1%, and 0.3%.
  At k = 2, silhouette is 0.168 and the adjusted Rand index against the
  primary assignments on those same visits is −0.019. The tiny fourth cluster
  consists of extreme `spo2_pct` values (−16.1 SD). The earlier reported
  complete-case k = 3 and silhouette 0.195870 are withdrawn: those results
  reused the imputed-data transformation and were not a valid complete-case
  sensitivity. The corrected results do not replace the primary imputed-data
  analysis.

### Stability

- **Across hospital subsets** (`stability_across_folds.csv`): the rule picks
  k = 2 in 3 of 5 training partitions and k = 4 in the other 2. At k = 2, the
  partitions fitted on folds 3 and 4 agree with the primary fit when applied
  to the full cohort (ARI 0.98 and 0.97). Folds 1 and 2 instead produce the
  BP high/low split (ARI −0.01 for both).
- **Across seeds** within fold 0 (`kmeans_seed_sensitivity.csv`): 9 of 10
  seeds reproduce the primary partition (ARI ≥ 0.91). Seed 1 finds the BP
  split, with inertia only **0.51% higher**.

The two k = 2 solutions are almost tied on K-means' own objective. Which one
is returned depends on which hospitals are in the training set and on the
initialisation. This is what clustering an unclustered point cloud looks like.

### Target distribution by cluster (post-hoc, descriptive only)

`cluster_target_distribution_posthoc.csv` and
`pca_two_component_immedr_posthoc.png`. **`IMMEDR` was not used to fit PCA,
choose k, or fit K-means.** These tables were computed after the clusters
were fixed.

| `IMMEDR` | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Cluster 0, train (n = 7,027) | 1.4% | 15.2% | 53.3% | 27.2% | 3.0% |
| Cluster 1, train (n = 1,140) | 1.7% | 18.3% | 45.1% | 31.9% | 3.0% |
| Cluster 0, held-out (n = 1,836) | 1.1% | 15.6% | 54.0% | 26.6% | 2.7% |
| Cluster 1, held-out (n = 204) | 2.5% | 16.2% | 44.1% | 31.9% | 5.4% |

Both clusters contain every triage level in proportions close to the cohort
distribution. The largest gap is in level 3, a few percentage points. Held-out
cluster 1 has only 5 level-1 visits and 11 level-5 visits, so its level 1 and
5 percentages are unstable. The overlay figure shows all five levels spread
across the same PC1/PC2 cloud. These are descriptions of the clusters. They
do not show that the clusters separate or predict triage level, and no
accuracy, F1 or other performance figure is derived from them.

## 4. Limitations

### Euclidean K-means on mixed feature types

This dataset's feature register is mixed: 7 measurements, 2 binary method
flags, 6 low-cardinality categoricals and 5 high-cardinality reason-for-visit
codes. K-means assumes every column is continuous and that squared Euclidean
distance is a meaningful dissimilarity. That fails for the non-numeric blocks:

- **One-hot categoricals have no geometry.** Any two different categories are
  the same distance apart (√2), whatever their meaning, and a centroid of
  one-hot columns is a vector of proportions, not a category.
- **Weighting is arbitrary.** A categorical with *m* levels contributes up
  to *m* columns, so its weight in the distance grows with its cardinality.
  Reason-for-visit, encoded with hundreds of columns, would swamp seven
  standardised measurements. Any relative weighting of the blocks is a choice
  with no principled default.
- **Binary flags with rare positives become outliers.** The Doppler flag
  (0.37% positive) would put a few visits several SD from the mean after
  scaling, and K-means would spend a cluster on them, as it already does for
  extreme SpO2.

The numeric-only design avoids these problems by excluding those features,
so the clusters ignore the strongest signal in the file (reason for visit).
Mixed-type alternatives were not run: k-prototypes, Gower distance with
k-medoids or hierarchical clustering, or latent-class models.

### Within the numeric block

- **Imputation creates structure.** As shown in section 3, median imputation
  places visits with missing BP on a lower-dimensional line, and K-means
  partly clusters that line. Imputation was pre-declared to match the Part 1
  pipeline. The complete-case refit is the evidence that the primary k = 2
  cluster is not a robust feature of the measurements. Complete-case
  analysis has its own bias: the 13.8% of the cohort with a missing
  measurement are not missing at random (Part 1 found missingness associated
  with the target).
- **Outliers and scaling.** Standardisation uses the mean and SD, which are
  sensitive to extremes (e.g. `resp_rate` 150, SpO2 values flagged as
  implausible in Part 1). K-means minimises squared distance, so a handful of
  extreme rows can claim a whole cluster (the 0.3% SpO2 cluster at k ≥ 4).
  No robust scaling or trimming was applied.
- **Circular time.** `arrival_minutes` runs from 0 to 1439, so 23:59 and
  00:00 are treated as maximally far apart. A sine/cosine encoding would fix
  this, but it is not part of the approved register.
- **Spherical, equal-variance clusters.** K-means assumes compact, roughly
  equal-sized convex groups. The flat PCA spectrum and silhouettes of
  0.16–0.20 for k ≥ 3 suggest the data have no such groups.
- **Silhouette favours k = 2** when one direction is elongated, as the
  imputation line is here. Choosing by silhouette alone is a known weakness,
  which is why stability and sensitivity are reported alongside it.

### Scope

- This analysis comes from one survey year and 116 training hospitals. Its
  clusters and loadings are not validated against any external criterion.
- No clinical interpretation is offered, and none is supported.
- PCA scores and cluster labels were **not** used as model features. Any later
  use would have to refit them inside each training fold, as the Part 1
  pipeline does.
- The optional full-matrix (one-hot + SVD) variant was not run.
