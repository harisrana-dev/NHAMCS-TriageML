#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Structured content for the final NHAMCS-TriageML report.

Every numeric value here was re-verified against the committed experiment
artifacts by scripts/make_report.py before the document is written. No model
training is performed and no value is invented.
"""


def build_content(FIG, REPO, refs):
    """Return an ordered list of content operations for the DOCX/PDF builder."""
    O = []
    h1 = lambda t: O.append(('h1', t))
    h2 = lambda t: O.append(('h2', t))
    p = lambda t: O.append(('p', t))
    b = lambda t: O.append(('b', t))
    fig = lambda path, cap, w=6.4: O.append(('fig', path, cap, w))
    tab = lambda key, cap: O.append(('tab', key, cap))

    # ------------------------------------------------------------------ ABSTRACT
    h1('Abstract')
    p('This report presents the final integrated machine-learning study of emergency-department (ED) triage '
      'urgency using the 2022 National Hospital Ambulatory Medical Care Survey Emergency Department public-use '
      'dataset. The modelling cohort is 10,207 eligible visits from 147 hospitals, with a five-class target, '
      'IMMEDR (1–5). Preprocessing is a single scikit-learn Pipeline wrapping a four-block ColumnTransformer; '
      'every learned parameter is fitted on training folds only, and the notebook demonstrates that boundary '
      'rather than asserting it. Supervised models are evaluated under a hospital-grouped nested cross-validation '
      'protocol: five outer and three inner StratifiedGroupKFold folds grouped by HOSPCODE, seed 42, with '
      'macro-averaged F1 on fixed labels [1,2,3,4,5]. Elastic Net logistic regression is the descriptive leader '
      '(mean outer-fold Macro-F1 0.348945 ± 0.018491; pooled out-of-fold 0.349476), with Ridge and Lasso '
      'effectively tied. A three-seed PyTorch CPU multilayer perceptron (256/128 units) reaches 0.316808 ± '
      '0.007299 at its best seed and is lower than Elastic Net on all fifteen paired fold comparisons, with zero '
      'recall for classes 1 and 5 across all seeds. An exploratory PCA and K-means analysis of the seven numeric '
      'measurements finds a flat variance spectrum and a k = 2 solution (silhouette 0.364289) that is largely an '
      'imputation artifact; the independent complete-case sensitivity (6,975 rows, k = 4, silhouette 0.180977, '
      'k = 2 ARI −0.018703) shows the structure is not robust. Permutation importance and XGBoost TreeSHAP identify '
      'RFV13D as the dominant predictive source, but model explanations are explicitly distinguished from causal '
      'or clinical claims. The work is a research and educational prototype: no clinical validity, diagnostic '
      'accuracy, demographic fairness or statistical-significance claim is made.')
    p('Keywords: emergency department triage; NHAMCS; multiclass classification; hospital-grouped '
      'cross-validation; macro-F1; Elastic Net logistic regression; multilayer perceptron; PCA; K-means; '
      'interpretability; responsible use.')

    # --------------------------------------------------------------- 1 INTRODUCTION
    h1('1. Introduction')
    p('Emergency departments operate under sustained pressure. Arrivals are unpredictable, presenting complaints '
      'are heterogeneous, and clinicians must assign an urgency level quickly, usually from information available '
      'at the moment of triage rather than after a full workup. The immediacy-with-which-a-patient-should-be-seen '
      'designation, captured in NHAMCS by IMMEDR, summarises that decision. How much of the assigned acuity can be '
      'recovered from arrival-time, vital-sign and reason-for-visit information — and how much of that signal '
      'disappears once evaluation is forced to generalise across hospitals — is a concrete and cautionary '
      'machine-learning question.')
    p('The project uses the 2022 NHAMCS Emergency Department public-use dataset. The raw file has 16,025 rows and '
      '913 columns; after documented cohort criteria the modelling population is 10,207 visits from 147 hospitals, '
      'with IMMEDR as a five-class ordinal target evaluated by macro-averaged F1 on fixed labels [1,2,3,4,5]. The '
      'research question is deliberately two-part: not only how well acuity can be predicted, but how much of that '
      'performance survives when whole hospitals are held out, because hospital identity is itself associated with '
      'triage level and the file spans facilities with different triage practices.')
    p('The scope follows the semester brief across five parts. Part 1 established the cohort, the target and feature '
      'register, and a leakage-free preprocessing pipeline. Part 2 evaluated baseline supervised models (Dummy, '
      'Gaussian Naive Bayes and a Gini decision tree) on shared hospital-grouped folds. Part 3 added ensembles and '
      'regularised linear models with nested grouped tuning and a consolidated comparison. Part 4 added a corrected '
      'three-seed MLP benchmark, a numeric-only PCA and K-means analysis, an interpretability and responsible-use '
      'assessment, and a final comparison of the MLP against the Part 3 leader. Part 5 integrates all four parts '
      'into one validated notebook, this report and the viva preparation.')
    p('One design choice governs everything that follows: IMMEDR is a documentation label reflecting triage '
      'protocols and local practice across 147 hospitals, not a clinical outcome or a ground truth for patient '
      'need. No clinical validity, diagnostic accuracy, patient benefit, safety, operational readiness or '
      'fitness-for-triage claim is made anywhere in this report; the work is a research and educational prototype. '
      'Figure 1 shows the target distribution that shapes every later design decision.')
    fig(REPO / 'reports/figures/fig01_target_distribution.png',
        'Figure 1. IMMEDR class distribution in the modelling population (10,207 visits). Class 3 supplies 5,340 '
        'visits (52.32%) while classes 1 and 5 supply only 139 (1.36%) and 307 (3.01%). The imbalance motivates '
        'macro-averaged F1 over accuracy, because accuracy is dominated by the common class.')

    # --------------------------------------------------- 2 DATASET AND PREPROCESSING
    h1('2. Dataset and preprocessing')
    h2('2.1 Source, cohort and target')
    p('The dataset is the 2022 NHAMCS Emergency Department public-use file (CDC/NCHS). The raw file '
      'ed2022-stata.dta is 37,720,094 bytes; its SHA-256 digest is recorded below, and the loader verifies both '
      'size and digest before use and refuses to proceed otherwise. The file is git-ignored and excluded from '
      'every branch, so no '
      'patient-level record is redistributed; only derived aggregate metrics, figures and metadata are committed. '
      'Table 1 records the verified dataset identity and problem framing.')
    O.append(('sha', 'SHA-256: 0E00CD5AEA4511CD619F7AF1E0DC2F6825F111B7C87D3EBBB1358410A4C881C2'))
    tab('t1', 'Table 1. Dataset and problem framing. The raw file is obtained separately from the '
                                'official CDC/NCHS source and verified by size and SHA-256 before use; it is not '
                                'redistributed in this repository.')
    p('Of the 16,025 raw rows, 10,207 visits (63.68%) form the eligible cohort across 147 hospitals. The 5,818 '
      'excluded rows are documentation states rather than urgency levels: codes 0 and 7 are excluded by design and '
      'not imputed. The class distribution is strongly imbalanced — class 3 accounts for 52.32% of the cohort, '
      'class 1 for 1.36% and class 5 for 3.01% — so the majority-class macro-F1 floor is 0.1374 while the '
      'majority-class accuracy floor is 0.5232. HOSPCODE is used only for grouped splitting and is never a '
      'predictive feature.')
    h2('2.2 Feature register and the RFV assumption')
    p('Eighteen raw NHAMCS source variables are mapped to 20 engineered columns, selected by collection timing '
      'rather than by correlation with the target. They comprise seven numeric measurements (arrival_minutes, '
      'temp_f, pulse_bpm, resp_rate, bp_systolic, bp_diastolic, spo2_pct), two binary measurement-provenance flags '
      '(pulse measured by Doppler or palpation; diastolic BP palpated or obtained by Doppler), six low-cardinality '
      'categoricals (visit month, day of week, patient residence, arrival by ambulance, interfacility transfer, '
      'seen in this ED within 72 hours) and five four-digit reason-for-visit (RFV) codes. Descriptive demographic '
      'fields — AGE, SEX, RACER, RACERETH, RACEUN, ETHIM and ETHUN — are excluded because NCHS imputed them using a '
      'model whose inputs included triage level; including them would introduce target-linked leakage, and the same '
      'exclusion is why no demographic fairness audit is possible from these data (Section 6). Two health-history '
      'flags (DIABFLAG, HLTHYR) are excluded as leakage-suspect, and survey administration fields are excluded as '
      'structural.')
    p('The RFV codes are the single most consequential judgement in the project. They reach Cramer\'s V of 0.41–0.51, '
      'the strongest association in the file, but the released code was assigned retrospectively by the data '
      'contractor with a documented 2.4% recoding error rate. RFV is retained under a disclosed assumption, with the '
      'counter-evidence recorded in the feature register. Strong model importance for RFV does not resolve that '
      'timing uncertainty, and Section 4.6 treats the distinction explicitly.')
    h2('2.3 Pipeline and leakage prevention')
    p('Preprocessing is a single scikit-learn Pipeline over a four-block ColumnTransformer with remainder set to '
      'drop. The numeric block applies median imputation plus an explicit missingness indicator, then a standard '
      'scaler. The binary-flag block is passed through unscaled so a rare provenance flag does not become an outlier '
      'after scaling. The low-cardinality categorical block applies a constant imputer then one-hot encoding. The '
      'RFV block applies a constant imputer then one-hot encoding with min_frequency=10 and '
      'handle_unknown="infrequent_if_exist". Every learned parameter — imputation medians, category vocabularies, '
      'rare-category thresholds and scaling moments — is fitted inside Pipeline.fit on training rows only, and the '
      'pipeline is refitted inside each training fold.')
    p('Unknown values are never silently treated as zero. Missing numerics are median-imputed with a companion '
      'indicator; structurally absent categorical codes receive a constant; sentinel codes are resolved per variable '
      'rather than by a global rule, because 998 is a Doppler/palpation method code in PULSE and BPDIAS but a '
      'genuine 99.8 °F reading in TEMPF, AMBTRANSFER = −7 is structural absence rather than missingness, and RFV*D = 0 '
      'means "no complaint recorded". Nothing is clipped, winsorised or deleted by an IQR or z-score rule. The '
      'notebook demonstrates the leakage boundary instead of asserting it: scoring before fit raises '
      'NotFittedError, a train-only fit produces different scaler means and category counts than a full-data fit, '
      'and the holdout matrix is finite and was never fitted on.')

    # ---------------------------------------------------------------- 3 METHODOLOGY
    h1('3. Methodology')
    h2('3.1 Evaluation protocol')
    p('Every model is evaluated under one shared, hospital-grouped protocol. The outer loop is a five-fold '
      'StratifiedGroupKFold grouped by HOSPCODE with seed 42; these same folds are used by the Part 2 baselines, the '
      'Part 3 models and the MLP. The inner loop is a three-fold StratifiedGroupKFold drawn only from each '
      'outer-training partition, used for hyperparameter tuning and, for the MLP, early stopping. Each model is '
      'refitted on the outer-training partition with the inner-loop choices and scored exactly once on the held-out '
      'outer fold. There is no separate frozen test set and no model selection outside the nested structure.')
    p('The primary metric is macro-averaged F1 on fixed labels [1,2,3,4,5], so every class is weighted equally '
      'regardless of prevalence. Fold summaries report the mean and the sample standard deviation across the five '
      'outer folds (ddof = 1). Pooled out-of-fold (OOF) metrics are computed over all 10,207 visits and reported '
      'separately; they are a held-out estimate over the full cohort, not an additional fold. Part 3 fold metrics '
      'come from committed CSVs, whereas Part 2 fold metrics were recovered from saved notebook output rounded to '
      'four decimals and are not full-precision exports.')
    p('Hospital grouping is the point of the project, not a technical detail. Hospital identity is associated with '
      'the target at Cramer\'s V = 0.303, so a random row split can measure memorisation of hospital-specific '
      'patterns as much as generalisation. Holding out whole hospitals tests whether a model trained on one set of '
      'hospitals transfers to hospitals it has never seen. What this establishes is conditional transfer across the '
      'specific hospitals in this survey year under this target definition. It does not establish universal external '
      'validity, because the 147 hospitals are a sample from one year and one country and IMMEDR itself is a '
      'documentation label that varies with local triage practice.')
    h2('3.2 Supervised model families')
    p('The models evaluated across Parts 2–4 are a Dummy (most-frequent) baseline, Gaussian Naive Bayes, a Gini '
      'decision tree, Random Forest, AdaBoost, XGBoost, Ridge, Lasso and Elastic Net logistic regression, and a '
      'PyTorch MLP. The three linear models are logistic regressions with L2, L1 and combined L1/L2 penalties. For '
      'the multiclass case scikit-learn fits one-vs-rest binary classifiers and selects the class with the largest '
      'decision value, so the classification interpretation is a set of regularised linear binary classifiers '
      'combined by argmax rather than a single linear probability model. Regularisation matters here because the '
      'representation is modest in width (20 engineered columns) but contains correlated numeric measurements and a '
      'high-cardinality one-hot RFV block: Ridge shrinks smoothly, Lasso selects, Elastic Net does both.')
    p('Random Forest is the only Part 3 model evaluated in both the full and no-RFV conditions. A pre-declared '
      'Random Forest/AdaBoost family rule selected Random Forest by mean best inner-CV Macro-F1, with ties resolved '
      'in the documented RF-then-AdaBoost order. AdaBoost, XGBoost and the three logistic variants have no no-RFV '
      'results; those absences are recorded explicitly rather than imputed. Historical runtime environments differ '
      'across model families and are recorded per model in the comparison artifact.')
    h2('3.3 Multilayer perceptron benchmark')
    p('The corrected MLP is a CPU-only network with two hidden layers of 256 and 128 units, each followed by ReLU and '
      '0.30 dropout, and a five-logit output layer. Training uses cross-entropy loss, AdamW (learning rate 0.001, '
      'weight decay 0.0001), batch size 256, at most 100 epochs, early-stopping patience 12 and a minimum '
      'validation-loss improvement of 0.0001, with seed 42 for data splitting; labels 1–5 are mapped to indices 0–4 '
      'for training only. The benchmark runs three model-training seeds (42, 43, 44) on the same five outer hospital '
      'folds used in Part 3.')
    p('Early stopping is conducted entirely inside the outer-training partition. For each of the three grouped inner '
      'folds an independently fitted preprocessor and early-stopping model are trained, and the validation loss '
      'determines that inner model\'s best epoch; the median of the three best epochs is then selected for the outer '
      'fold, a fresh preprocessor is fitted to all outer-training rows, and a new MLP is trained for exactly that '
      'number of epochs. Outer-test rows and labels are never used for preprocessing, early stopping or epoch '
      'selection. The benchmark estimates seed sensitivity only: it uses one splitting seed and one survey year, it '
      'does not exhaust model or dataset uncertainty, and it produces no dedicated interpretability results.')

    # -------------------------------------------------------------------- 4 RESULTS
    h1('4. Experimental results')
    h2('4.1 Part 2 baselines')
    p('Part 2 evaluated three untuned models on one shared set of five hospital-grouped folds in two feature '
      'conditions. The Dummy baseline reproduces the majority-class floor exactly (Macro-F1 0.1374 ± 0.0008; '
      'accuracy 0.5232). Gaussian Naive Bayes reaches 0.1585 ± 0.0069 with accuracy 0.1626 and is strongly '
      'RFV-sensitive: without RFV it collapses to 0.0987 ± 0.0507 with accuracy 0.1151, which is unstable and not a '
      'robust baseline. The Gini decision tree reaches 0.2799 ± 0.0198 with accuracy 0.4627 and falls to 0.2456 ± '
      '0.0151 (accuracy 0.4013) without RFV. The tree\'s accuracy is below the 0.5232 majority-class accuracy floor, '
      'a useful reminder that accuracy alone is misleading on imbalanced multiclass targets. Part 2 uses no nested '
      'tuning, so these numbers are context rather than a like-for-like comparison with Part 3.')
    h2('4.2 Part 3 supervised comparison')
    p('Table 2 gives the full-condition ranking by mean outer-fold Macro-F1, with pooled OOF Macro-F1 reported '
      'separately. Elastic Net logistic regression is the descriptive leader at 0.348945 ± 0.018491 (pooled OOF '
      '0.349476), followed by Lasso at 0.348666 ± 0.018398 (0.349179) and Ridge at 0.348532 ± 0.018312 (0.349065). '
      'The three regularised linear models are separated by less than 0.0005 on both statistics; the pre-declared '
      'tie-breaker is pooled OOF Macro-F1 and no tie occurs at stored precision, so Elastic Net is declared first. '
      'In practical terms the three are tied.')
    tab('t2', 'Table 2. Part 3 full-condition ranking by mean outer-fold Macro-F1, with pooled '
                                   'OOF Macro-F1 shown separately. The leader is fixed by mean outer-fold Macro-F1 '
                                   'with pooled OOF as the pre-declared tie-breaker; no tie occurs at stored '
                                   'precision. Fold SD is a within-partition descriptive spread, not a multi-seed '
                                   'confidence interval, and historical environments differ across model families.')
    p('Random Forest is the strongest non-linear model at 0.333522 ± 0.011481 (pooled 0.338361), ahead of XGBoost at '
      '0.325958 ± 0.013313 (0.326150). The single Gini tree reaches 0.279900 ± 0.019800 (0.280000) and AdaBoost is '
      'weaker still at 0.239003 ± 0.012432 (0.247600). Gaussian Naive Bayes (0.158500 ± 0.006900) and the Dummy '
      'baseline (0.137400 ± 0.000800) remain at the bottom. The pattern — a tight regularised-linear top cluster '
      'clearly separated from the strongest ensemble — is consistent with a structured, modest-width representation '
      'containing a high-cardinality one-hot block, where well-regularised linear models are competitive with tree '
      'ensembles. That is a plausible reading, not a causal finding. Figure 2 shows the fold means with '
      'their sample-SD error bars.')
    fig(FIG / 'fig_part3_comparison.png',
        'Figure 2. Part 3 Macro-F1 by model (outer-fold mean with sample-SD error bars). The three regularised '
        'logistic models form a tight leading cluster, separated from Random Forest and XGBoost.', 6.1)
    p('Because RFV is the strongest signal in the file, the no-RFV condition is the honest test of how much '
      'performance depends on it. Only Random Forest has an evaluated no-RFV run, at 0.2778 ± 0.0130 (pooled 0.2795), '
      'which is 0.0557 below its full-condition mean — the removal penalty is substantial. AdaBoost, XGBoost and the '
      'three logistic variants have no no-RFV results; the no-RFV evidence is therefore sparse and this is recorded '
      'as a limitation rather than filled in.')
    h2('4.3 MLP benchmark')
    p('Table 3 reports the corrected three-seed benchmark. Seed 44 is the strongest MLP seed (0.316808 ± 0.007299; '
      'pooled OOF 0.317470), then seed 43 (0.305666 ± 0.005558; 0.306855) and seed 42 (0.304151 ± 0.008891; '
      '0.305640). Across the three seed-level five-fold means, Macro-F1 is 0.308875 (sample SD 0.006912), accuracy '
      '0.579065 (SD 0.003454), balanced accuracy 0.308992 (SD 0.008261) and ROC-AUC 0.751943 (SD 0.000340).')
    tab('t3', 'Table 3. Corrected three-seed PyTorch MLP benchmark (CPU, 256/128 hidden units, '
                                   'ReLU, dropout 0.30, AdamW, batch size 256, at most 100 epochs, early-stopping '
                                   'patience 12). The same five outer hospital-grouped folds as Part 3 are used; '
                                   'early stopping and epoch selection use three inner grouped folds from each '
                                   'outer-training partition only. Fold SD is sample SD across the five outer folds. Figure 3 shows the '
                                   'per-fold spread for each seed.')
    fig(FIG / 'fig_mlp_seeds.png',
        "Figure 3. Each MLP seed's five outer-fold Macro-F1 scores with mean ± sample SD. Seed 44 is highest, "
        "the three seeds are close, and all three sit below the Elastic Net mean.", 6.0)
    p('The MLP does not close the gap to the Part 3 leader. Pairing on outer fold, all fifteen observed differences '
      '(MLP minus Elastic Net) are negative: the MLP is lower in all five folds for every seed. The mean paired '
      'difference is −0.044794 (SD 0.017931) for seed 42, −0.043279 (SD 0.013382) for seed 43 and −0.032137 '
      '(SD 0.016165) for seed 44; the descriptive mean of the three seed-specific paired means is −0.040070 '
      '(SD 0.006912 across three seed means, not fifteen independent observations). This is a descriptive '
      'comparison: five grouped folds are far too few to support a significance claim.')
    p('The MLP also has a sharp class-specific weakness: pooled recall is zero for classes 1 and 5 across all three '
      'seeds, so the network never correctly identifies an Immediate or a Non-urgent visit in these runs. Elastic '
      'Net recall for those classes is weak but non-zero (0.0719 and 0.0521). Because macro-F1 weights all five '
      'classes equally, that failure materially lowers the MLP score. The MLP\'s marginally higher ROC-AUC '
      '(0.7519 against Elastic Net\'s 0.7354) does not make it the winner: macro-F1 was the declared primary metric, '
      'ROC-AUC measures ranking rather than argmax decisions at the selected operating rule, and the MLP is '
      'materially lower on the primary metric.')
    h2('4.4 Per-class performance')
    p('Per-class results make the imbalance concrete. For Elastic Net the pooled per-class F1 is 0.1183 (class 1), '
      '0.3399 (class 2), 0.6748 (class 3), 0.5207 (class 4) and 0.0936 (class 5), with recall of 0.0719, 0.2646, '
      '0.7532, 0.5067 and 0.0521. Class 3, more than half the cohort, is predicted well; classes 1 and 5 remain weak '
      'even for the leader. For the MLP, classes 1 and 5 have zero recall across all seeds and class 2 recall is '
      'roughly 0.25–0.31. Confusion matrices reinforce this: predictions concentrate in classes 3 and 4 and the rarest '
      'classes are largely missed. No accuracy figure is reported anywhere without this class-level context.')
    h2('4.5 PCA and K-means')
    p('The PCA and K-means analysis is exploratory and descriptive. It uses only the seven engineered numeric '
      'measurements — not the method flags, categorical codes, RFV, HOSPCODE or IMMEDR — and nothing from it feeds a '
      'model or supports a predictive claim. The primary analysis median-imputes and standardises on the training '
      'partition of outer fold 0 (8,167 visits, 116 hospitals) and transforms the 2,040 held-out visits from 31 '
      'hospitals. A complete-case analysis instead keeps only rows with all seven measurements observed and fits a '
      'scaler and full-rank PCA independently on those 6,975 rows. The two analyses use different preprocessing '
      'populations and are not interchangeable. Table 4 records the protocol and the headline results.')
    tab('t4', 'Table 4. PCA and K-means protocol and results. The primary imputed analysis and the '
                                'complete-case sensitivity use different preprocessing populations and are not '
                                'interchangeable. IMMEDR appears only in two post-hoc descriptions and never affects '
                                'a fitted parameter.')
    p('The PCA spectrum is flat: PC1 explains 25.5% and PC2 21.8% of training variance (47.3% cumulative), well below '
      'what a two-component summary would imply for strongly correlated measurements, and five components are needed '
      'to pass 85%. PC1 weights pulse_bpm (+0.51), resp_rate (+0.47) and temp_f (+0.42) against bp_systolic (−0.45) '
      'and bp_diastolic (−0.37). The structure carries over to held-out hospitals (44.5% for PC1+PC2 against 47.3%), '
      'and PC1 captures 24.6–25.5% across the five training partitions.')
    p('Under the pre-declared rule (highest mean silhouette on the training partition, ties at four decimals to the '
      'smaller k) the primary fit selects k = 2 with silhouette 0.364289 and held-out silhouette 0.363891. For '
      'k ≥ 3 silhouettes lie between 0.16 and 0.20 — weak structure — and from k = 4 upward a cluster of about 26 '
      'visits (0.3%) splits off around extreme spo2_pct values, which is an outlier artifact rather than a group. '
      'Cluster 0 (86.0% of training visits) has every centroid component within ±0.3 SD of the training mean, while '
      'cluster 1 (14.0%) shows elevated pulse_bpm (+1.6 SD), resp_rate (+1.4 SD) and temp_f (+1.2 SD) with lower '
      'bp_systolic (−0.5 SD). Both clusters contain every triage level in proportions close to the cohort '
      'distribution, so these are descriptions of clusters, not evidence that they separate acuity.')
    p('The k = 2 result is largely an imputation artifact, and the artifact is demonstrated rather than asserted. '
      'Visits with imputed blood pressure share one standardised BP value, so they lie on a straight line in the '
      'PC1/PC2 plane (correlation 0.98 between their PC1 and PC2 scores) and form the thin diagonal arm of the '
      'scatter. 59.2% of training visits with imputed BP fall in cluster 1 against 9.4% of visits with observed BP; '
      'across all seven measurements, 42.4% of visits with any imputed value fall in cluster 1 against 9.1% of '
      'visits with none. The independent complete-case refit confirms this: on the 6,975 complete rows the same rule '
      'selects k = 4 (silhouette 0.180977) with cluster shares of 53.7%, 36.8%, 9.1% and 0.3%, and at k = 2 the '
      'complete-case silhouette is 0.168383 with an adjusted Rand index of −0.018703 against the primary '
      'assignments on those same rows — the small negative value indicating the two partitions are essentially '
      'uncorrelated.')
    p('Stability checks tell the same story. Across five training partitions the rule selects k = 2 three times and '
      'k = 4 twice; at k = 2 the partitions fitted on folds 3 and 4 agree with the primary fit (ARI 0.98 and 0.97) '
      'while folds 1 and 2 produce instead the BP high/low split (ARI −0.01 for both). Across ten seeds on fold 0, '
      'nine reproduce the primary partition (ARI ≥ 0.91) and seed 1 finds the BP split with inertia only 0.51% '
      'higher. Two almost-tied k = 2 solutions exist, and which one is returned depends on which hospitals are in the '
      'training set and on the initialisation. That is what clustering an unclustered point cloud looks like, and it '
      'is reported as such.')
    h2('4.6 Interpretability')
    p('Interpretability artifacts cover the six completed full-condition models — Random Forest, AdaBoost, XGBoost, '
      'Ridge, Lasso and Elastic Net. The MLP has no completed interpretability artifacts and is therefore absent '
      'here; that is a scoped deliverable, not evidence that the MLP is interpretable. Permutation importance is the '
      'decrease in fixed-label Macro-F1 on the held-out outer fold after permuting one raw NHAMCS source variable, '
      'with all engineered columns derived from that source shuffled together. TreeSHAP uses XGBoost\'s native '
      'pred_contribs and is grouped from transformed columns back to raw sources; these are grouped raw-margin '
      'contributions, not probabilities, and are not numerically comparable with Macro-F1 permutation importance. '
      'Figure 4 shows the leading source groups across the six completed models.')
    p('Across all six completed models RFV13D has the largest mean grouped permutation decrease. For the linear '
      'models the effect is large and stable (Elastic Net 0.1076 ± 0.0048, Lasso 0.1074 ± 0.0045, Ridge 0.1071 ± '
      '0.0047); for the ensembles it is smaller and more variable (XGBoost 0.0755 ± 0.0071, Random Forest 0.0630 ± '
      '0.0079, AdaBoost 0.0586 ± 0.0142). Table 5 records these values. XGBoost TreeSHAP agrees on the leading '
      'source (RFV13D 0.1779 ± 0.0093), followed by arrival mode (ARREMS 0.1451 ± 0.0533) and visit month (VMONTH '
      '0.0746 ± 0.0106).')
    tab('t5', 'Table 5. RFV13D mean grouped permutation decrease in Macro-F1 and its sample SD '
                                'across the five outer folds, for each completed model. Descriptive summaries, not '
                                'tests of differences between models.')
    fig(FIG / 'fig_permutation_importance.png',
        'Figure 4. Top raw NHAMCS source groups by mean grouped permutation importance across the six completed '
        'models. RFV13D dominates for every model.')
    p('These are descriptive fold summaries, not tests of differences. Large RFV13D importance does not establish that '
      'the retrospective reason code was available at triage, does not resolve the disclosed RFV timing assumption, '
      'and does not make RFV a clinically justified triage input. Correlated features can share or mask permutation '
      'importance, values can be negative and can vary across held-out hospitals, and the reported fold SD describes '
      'one five-fold partition rather than multi-seed or population uncertainty. A parallel descriptive subgroup '
      'analysis over two operational/context proxies available in the approved register — patient residence '
      '(RESIDNCE) and arrival by ambulance (ARREMS) — reports no significance tests, confidence intervals or '
      'fairness metrics; categories with fewer than 30 observations are omitted. For Elastic Net, pooled OOF '
      'Macro-F1 ranges roughly 0.30–0.43 across residence categories and 0.30–0.49 across arrival-mode categories. '
      'Those variations are descriptive and are not demographic fairness evidence.')

    # ------------------------------------------------------------------ 5 DISCUSSION
    h1('5. Discussion')
    h2('5.1 Why Elastic Net led')
    p('Several non-causal explanations are consistent with the recorded evidence. The representation is structured '
      'and modest in width but includes a high-cardinality one-hot RFV block, and the numeric measurements are only '
      'weakly structured (the flat PCA spectrum shows this directly); on such a representation regularised linear '
      'models can be competitive with ensembles. Elastic Net combines L1 and L2 penalties, so it shrinks correlated '
      'coefficients smoothly while performing modest selection, which is a reasonable default when several features '
      'share information. The logistic models are also trained and tuned under the same nested grouped protocol as '
      'the ensembles, so the within-protocol ranking is fair even though historical environments differ across '
      'families. What cannot be claimed is that Elastic Net is universally best or that its lead over Ridge and Lasso '
      'is significant: the three are separated by less than 0.0005 on both statistics, and naming a single winner is '
      'a selection convention rather than a proof of superiority.')
    h2('5.2 MLP performance and class-specific failure')
    p('The MLP is lower than Elastic Net on all five paired folds for each seed, with descriptive mean differences of '
      '−0.044794, −0.043279 and −0.032137. It is a full-feature benchmark — 256/128 units, ReLU, dropout and early '
      'stopping — not a heavily tuned production network, and the benchmark estimates seed sensitivity only. Even so '
      'the gap is consistent and one-sided, which is informative: on this dataset and protocol a regularised linear '
      'model currently outperforms the network. The class-specific result matters more. Zero recall for classes 1 '
      'and 5 across all three seeds is a serious limitation for any triage application, because those are precisely '
      'the most and least urgent classes. The slightly higher ROC-AUC does not rescue the MLP, since ROC-AUC measures '
      'ranking rather than argmax decisions at the operating rule actually used.')
    h2('5.3 Imbalance, generalisation and scope')
    p('Class imbalance is the dominant structural feature of the problem: class 3 is 52.32% of the cohort while '
      'classes 1 and 5 are 1.36% and 3.01%. Accuracy is therefore dominated by class 3 and is a poor summary of '
      'minority-class behaviour, which is why macro-F1 is primary. Even under macro-F1 the rarest classes stay weak '
      'for every model, including the leader. Any future triage-relevant use must confront this directly, because '
      'weak minority-class recall is not a cosmetic blemish — it is the central failure mode.')
    p('Hospital grouping is simultaneously a requirement and a limitation. It is required because hospital identity '
      'predicts the target, and it is a limitation because it tests transfer across the specific hospitals of one '
      'survey year under one target definition. The 147 hospitals are a sample from one year and one country, IMMEDR '
      'varies with local practice, and the protocol uses one splitting seed and one outer-fold partition, so fold SD '
      'is a within-partition descriptive spread rather than a multi-seed or population uncertainty estimate. '
      'Generalisability claims would need additional survey years, additional geographies and a pre-declared '
      'evaluation, none of which exist here.')
    p('The PCA and K-means work is exploratory and makes no triage claim. The flat spectrum, the weak silhouettes for '
      'k ≥ 3, the imputation-driven structure and the non-robust complete-case result together indicate that this '
      'numeric block contains no strong, interpretable clusters, so k = 2 should not be read as a discovered patient '
      'typology. Euclidean K-means on seven numeric columns also ignores reason for visit, the strongest signal in the '
      'file, and mixed-type alternatives such as k-prototypes or Gower-based clustering were not run.')
    p('Finally, discrimination metrics are not clinical usefulness. Macro-F1, accuracy, balanced accuracy and ROC-AUC '
      'describe how well a model recovers the IMMEDR documentation label on held-out hospitals. None measures whether '
      'a prediction would be correct in a real triage encounter, improve flow or outcomes, or be safe to act on. No '
      'calibration analysis was performed, so predicted class probabilities must not be described as calibrated '
      'risks or as probabilities of clinical correctness.')

    # --------------------------------------------- 6 RESPONSIBLE USE AND LIMITATIONS
    h1('6. Responsible use and limitations')
    p('This is a research and educational prototype, not a clinically validated decision system. No clinical '
      'validity, diagnostic accuracy, patient benefit, safety, operational readiness or fitness-for-triage claim is '
      'made, and the analyses must not be used to prioritise, delay or deny real-world care.')
    p('No demographic fairness conclusion can be made from these data. AGE, SEX, RACER, RACERETH, RACEUN, ETHIM and '
      'ETHUN are excluded from the model inputs because NCHS imputed them with a model that used triage level as an '
      'input; including them would introduce target-linked leakage, and the same exclusion makes a demographic '
      'fairness audit impossible here. The project therefore makes no fairness, equity or absence-of-bias claim. '
      'Residence and arrival mode are not substitutes for age, sex, race or ethnicity, and the descriptive proxy '
      'results cannot establish demographic fairness. A valid audit would require appropriately collected, '
      'non-target-imputed attributes, governance and privacy review, and a pre-declared analysis.')
    p('Weak minority-class recall is a serious limitation. The MLP has zero recall for classes 1 and 5 across all '
      'three seeds, and even the leader reaches only 0.0719 and 0.0521 for those classes. Any use that depends on '
      'identifying urgent or non-urgent visits would be directly affected by this failure mode.')
    p('Hospital-grouped validation does not establish universal external validity: it tests transfer across the 147 '
      'hospitals of one survey year under one target definition, with one splitting seed and one partition. Model '
      'explanations do not establish causality — permutation importance and TreeSHAP explain a fitted model on a '
      'specific evaluation set, not why a variable matters clinically, whether the retrospective RFV code was '
      'available at triage, or whether a prediction would be right in practice. Data provenance limits apply '
      'throughout: one survey year, one country, a raw file that is obtained separately and verified but never '
      'redistributed, and RFV codes assigned retrospectively with the disclosed timing and recoding uncertainty. '
      'Human oversight would be essential in any hypothetical future use.')

    # ---------------------------------------------- 7 DEPLOYMENT AND MONITORING
    h1('7. Deployment and monitoring considerations')
    p('The following are conceptual considerations for a hypothetical future deployment. None is implemented in this '
      'project, and no operational readiness is claimed.')
    b('Arrival-time-only inputs. A deployed system would need an explicit, audited feature gate that admits only '
      'information available at or before the triage decision, preventing any post-outcome leakage including fields '
      'that only become available later in the workflow. This project already excludes post-outcome and '
      'target-imputed fields for that reason.')
    b('Human-in-the-loop review. Predictions would be advisory only and reviewed by trained triage staff; they would '
      'never be used to prioritise, delay or deny care. Because minority-class recall is weak, the most and least '
      'urgent visits are exactly those most likely to be misclassified, so review of urgent and borderline cases '
      'would be essential.')
    b('Abstention and escalation. A practical system would need an operating rule that can abstain or escalate rather '
      'than forcing a class decision on every visit. This project reports argmax decisions only and implements no '
      'abstention policy; no calibration analysis exists to support one.')
    b('Drift monitoring. Arrival patterns, measurement practice, reason-for-visit coding and triage protocols all '
      'change over time, so input drift (feature distributions) and prediction drift (output distributions) would '
      'need monitoring, since the model was trained on a single survey year.')
    b('Class-specific and calibration monitoring. Aggregate metrics hide minority-class failure, so monitoring would '
      'have to track per-class recall and precision, especially for classes 1 and 5, and would require a calibration '
      'assessment before any probability or confidence value could be read as a risk.')
    b('Hospital-level monitoring. Because evaluation is hospital-grouped, performance may differ by site; hospital-level '
      'monitoring would be needed to detect degradation and no assumption of uniform performance would be safe.')
    b('Periodic review and retraining. Retraining would require a fresh validated dataset and a pre-declared '
      'evaluation protocol rather than aggregate drift alone, and the RFV timing assumption and demographic-exclusion '
      'policy would have to be revisited as part of that review.')
    b('Governance, privacy and clinical validation. Any real deployment would require governance approval, privacy '
      'review and clinical validation as prerequisites; none exists here, and the educational project satisfies none '
      'of these requirements.')

    # ------------------------------------------------------------------ 8 CONCLUSION
    h1('8. Conclusion')
    p('This project built and evaluated a complete machine-learning study of five-class emergency-department triage '
      'acuity from the 2022 NHAMCS ED dataset, using a verified 10,207-visit cohort from 147 hospitals. A '
      'leakage-free preprocessing pipeline was implemented as one scikit-learn Pipeline with a four-block '
      'ColumnTransformer, every learned parameter fitted on training folds only and the boundary demonstrated in the '
      'notebook. Models were evaluated under a shared hospital-grouped nested protocol with five outer and three '
      'inner StratifiedGroupKFold folds grouped by HOSPCODE, seed 42, and macro-F1 on fixed labels [1,2,3,4,5].')
    p('The experiments found that the three regularised logistic models form a tight descriptive top cluster, with '
      'Elastic Net as the declared leader at 0.348945 ± 0.018491 (pooled OOF 0.349476) and effectively tied with '
      'Ridge and Lasso. Random Forest (0.333522 ± 0.011481) and XGBoost (0.325958 ± 0.013313) sit clearly below them. '
      'The corrected three-seed MLP (seed 44 best at 0.316808 ± 0.007299; pooled 0.317470) is lower than Elastic Net '
      'on all fifteen paired fold comparisons and has zero recall for classes 1 and 5 across all seeds.')
    p('The exploratory analysis found a flat PCA spectrum, a primary k = 2 clustering (silhouette 0.364289) that is '
      'largely an imputation artifact, and a complete-case sensitivity (6,975 rows, k = 4, silhouette 0.180977; '
      'k = 2 ARI −0.018703) showing the structure is not robust. Interpretability analysis identified RFV13D as the '
      'dominant predictive source across the six completed models while keeping model explanations distinct from '
      'causal or clinical claims and leaving the RFV timing assumption unresolved.')
    p('The key limitations stand: this is a research and educational prototype rather than a validated decision '
      'system; weak minority-class recall is a serious deficiency; hospital-grouped validation does not establish '
      'universal external validity; no demographic fairness claim is made and none can be made from these data; '
      'model explanations are not causal explanations; and the comparison is descriptive rather than inferential. '
      'The strongest model is a regularised logistic regression on a structured, modest-width feature set, and its '
      'practical value for triage remains an open and unvalidated question.')

    # ------------------------------------------------------------ AI USE DISCLOSURE
    h1('9. AI Use Disclosure')
    p('AI assistance was used during development of Parts 1–4 for code review, debugging, methodological '
      'discussion, documentation refinement, and reproducibility checks. For Part 2, this included drafting and '
      'integrating the notebook comparison section, figure code, and interpretation. For Part 3, it included '
      'documenting the existing experiment workflow, consolidating saved results, and refining the progress report '
      'and notebook explanation. For Part 4, it included assembling the PCA/K-means, interpretability and MLP '
      'sections, verifying the reported values against the committed artifacts, and drafting the responsible-use '
      'discussion. The model experiments were not rerun for the Part 5 integration; only their saved artifacts were '
      'read. The project team reviewed, tested, and validated the submitted implementation and is responsible for '
      'the analysis, code, interpretations, and conclusions.')

    # ------------------------------------------------------------------ REFERENCES
    O.append(('pb',))
    h1('10. References')
    O.append(('ref', refs))
    return O
