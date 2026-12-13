# Road or building? Hand-built features on satellite images

Can simple, hand-made image features tell **road** patches from **building** patches in satellite imagery, without deep learning? Every feature here is coded by hand in MATLAB (no toolbox maths), from median and Gaussian filters, morphology and Otsu and Kapur thresholds up to edge and gradient histograms. A white-box model then has to explain its answers.

Dataset: [Multi-Source Satellite Imagery for Segmentation](https://www.kaggle.com/datasets/hammadjavaid/multi-source-satellite-imagery-for-segmentation) (CC0), 203 images with masks. Roads are only 0.6% of pixels, so the pipeline cuts 64 × 64 patches, keeps the pure ones and balances the classes.

## Results (400 road + 400 building patches, 10-fold CV by image)

| Model | Accuracy | F1 | AUC |
|---|---|---|---|
| **Random forest** | **95.1%** | 0.952 | 0.986 |
| RBF-kernel SVM | 93.6% | 0.935 | 0.989 |
| Gaussian naive Bayes | 92.8% | 0.929 | 0.963 |
| k-NN | 92.5% | 0.923 | 0.976 |
| Linear SVM | 91.9% | 0.915 | 0.978 |
| Logistic regression (the explainable one) | 91.6% | 0.913 | 0.980 |
| Decision tree | 91.1% | 0.911 | 0.975 |
| LDA | 90.4% | 0.900 | 0.970 |

Folds are split by image, so a model never sees a patch from an image it is tested on. The logistic regression is explained with feature importance and counterfactuals; its accuracy 95% CI is 89.5–93.4%.

![Model comparison](results/fig13_model_comparison.png)
![PCA of the 34 features](results/fig8_pca_2d.png)
![ROC curve](results/fig12_roc.png)
![Explanations](results/fig10_xai_explanations.png)

## Run

Open MATLAB in `code/` and run `ADS_midterm` (about 3 minutes). If the dataset folder `all/` is missing, the script downloads it from Kaggle first. It writes the figures, CSV tables, `features.mat` and `refined_dataset/` into `results/`.

Settings at the top of the script: `P = 64` (patch size), `PURITY = 0.60`, `N_PER_CLASS = 400`, `SEED = 2026`.

## Layout

| Folder | What is in it |
|---|---|
| `code/ADS_midterm.m` | the whole analysis in one script |
| `results/` | figures 1–13, tables (descriptive, inferential, model comparison, XAI), the 800-patch dataset |



## Final stage (main): finishing the mid-term plan on the same Kaggle data (`final/code/ADS_final.m`)

Report: [`final/report/ADS_Final_Report_A00091352.pdf`](final/report/ADS_Final_Report_A00091352.pdf). One self-contained file (downloads the dataset if missing, no MATLAB built-in maths). Same 800 patches and image-grouped folds as the mid-term, plus the steps the mid-term planned:

| Model (5-fold CV by image, nested tuning) | Accuracy [95% CI] | F1 | AUC |
|---|---|---|---|
| Logistic regression | 0.916 [0.895, 0.934] | 0.913 | 0.980 |
| Linear SVM + Fisher selection, tuned | 0.910 [0.888, 0.928] | 0.908 | 0.959 |
| RBF SVM (mid-term) | 0.936 [0.917, 0.951] | 0.935 | 0.989 |
| **RBF SVM, tuned** | **0.971 [0.957, 0.981]** | **0.971** | **0.991** |
| Random forest | 0.951 [0.934, 0.964] | 0.952 | 0.986 |

- 31 of 34 features differ between classes (Welch, Bonferroni); black top-hat strongest (d = -2.87).
- Patch size 64 px and purity 0.60 beat 32/96 px and purity 0.5/0.7/0.8.
- Whole-image road maps on 10 held-out images: road IoU 0.62 within road + building pixels, 0.17 over all pixels (land, sand and water get called road).

![Densities](final/figs/f2_overlap.png)
![Models](final/figs/f4_models.png)
![Maps](final/figs/f6_maps.png)

**XAI (explainable AI, as in the mid-term).** Permutation importance for the white-box logistic regression and the black-box tuned RBF SVM, the regression's weights and odds ratios, partial dependence of the RBF SVM, and one-feature counterfactuals for every error. Both models lean on texture spread and edge direction (rank agreement rho = 0.52); the blue-channel spread matters most (up to 2 accuracy points). Rerun only this stage with `ADS_final('xai')`.

![XAI](final/figs/f7_xai.png)

### Code extras (`ADS_final('extra')`, `'selftest'`, `'demo'`)

| Mode | What it does | Result |
|---|---|---|
| `ADS_final('selftest')` | 15 hand-coded routines vs MATLAB built-ins on random inputs | 15/15 pass, max error 1.1e-14 |
| `ADS_final('extra')` | Third "other" class (two-stage RBF SVM) | 3-class acc 0.833; map road precision 0.19 -> 0.34, recall 0.69 -> 0.40 |
| | Cluster bootstrap over 37 images + 5 fold seeds | RBF acc 0.940-0.988; gain over RF -0.010 to +0.055 |
| | Exact SVM by SMO vs Pegasos | 0.968 vs 0.971, KKT gap < 1e-3 |
| | Sampling SHAP explanation map | sums exact to 2.4e-14 |
| | Mahalanobis damage flag | does not separate synthetic damage (13 % vs 14 % flagged) |
| `ADS_final('demo')` | Click a patch: class, top-3 SHAP reasons, one-feature flip | interactive |

Outputs: [`final/results_extra/`](final/results_extra/).

### Lab experiments (`ADS_final('lab')`)

Twelve further tests on the finished models. They do not change the results above. The report covers them in Section 6.6. Run one alone with, for example, `ADS_final('lab', 'tsne')`. Accuracy is on held-out images, same folds as above.

| Part | Result |
|---|---|
| `conformal` | Coverage 0.868 / 0.949 / 0.983 / 0.993 for targets 0.90 / 0.95 / 0.98 / 0.99, so slightly short at 0.90 |
| `calibration` | Platt scaling cuts the tuned RBF SVM's ECE from 0.169 to 0.036; the Brier score gets worse for the linear models and the forest |
| `surrogate` | A depth-3 tree agrees with the SVM on 93.5 % of held-out patches |
| `ablation` | All features 0.971; without colour 0.938, without edges 0.944; dropping any other family costs almost nothing |
| `learning` | RBF SVM 0.883 with 3 training images, about 0.943 with 15 to 23 |
| `leakage` | Random patch folds look 2.2 points better than whole-image folds; permutation test p = 0.005 (199 shuffles) |
| `tsne` | Hand-coded t-SNE; 95.9 % of the 10 nearest neighbours on the map share the class |
| `robustness` | Rotation is harmless; light at 60 % drops accuracy to 0.618 and heavy blur to 0.575 |
| `augment` | Training with light and blur copies lifts those to 0.953 and 0.868; clean accuracy falls from 0.971 to 0.951. Designed after seeing the robustness result, and the damage is simulated |
| `graphcut` | Min-cut smoothing of the road map does not help: mean IoU 0.206 without it, 0.171 at lambda 1 |
| `scan` | Animation of the model reading one image window by window |
| `shap` | Largest SHAP family per road window: colour in 62, morphology in 13 |

![t-SNE map drawn with the patches](final/results_lab/l7_tsne_patches.png)
![Accuracy before and after augmentation](final/results_lab/l9_augment.png)

Outputs: [`final/results_lab/`](final/results_lab/).


## Side quest: road vs roof in 25 cm aerial imagery of London (`final/`)

The final version moves to real 25 cm Getmapping aerial tiles (EDINA Digimap): a 4 x 4 km training area around Roehampton and an unseen 2 x 2 km test area at Old Oak Common (rail yards, sheds, building sites). Labels come from OpenStreetMap (ODbL): building polygons for roofs, road centre lines buffered by road class. Imagery is under a university licence and is not included here.

| Result | Accuracy | AUC |
|---|---|---|
| RBF-kernel SVM, tile-grouped 5-fold CV, Roehampton (4,453 patches) | 84.8% | 0.920 |
| Same, tuned with 48 m context features, all 6,355 clear squares | 88.9% | 0.948 |
| Plain RBF-SVM on unseen Old Oak (1,394 patches) | 83.3% | 0.897 |
| Tuned RBF-SVM on Old Oak | 82.2% | 0.878 |

Tuning helped in cross-validation but not on Old Oak. Simulated potholes and cracks cut a clean-trained model's road recall to 24%; training with damaged copies keeps it at 86%. Full-tile mapping with an "other" class does not work yet: car parks and yards are called road and road precision on Old Oak is about 0.25.

![Models](final/figs/fig1_models.png)
![Damage test](final/figs/fig3_damage.png)
![Three-class attempts](final/figs/fig4_threeclass.png)

| File | What it does |
|---|---|
| `prep_osm_to_osgb.py` | OSM lat/lon to British National Grid (OSTN15), data prep only |
| `ads_run_masks.m`, `adsMakeMask.m`, `adsFillPolygon.m`, `adsStampSegment.m`, `adsReadLabels.m`, `adsRoadHalfWidth.m`, `adsSortSmall.m` | draw class masks (other, road, roof, construction) from the labels |
| `adsCutPatches.m` | cut 64 x 64 patches with purity thresholds |
| `ADS_final_train.m` | 8 hand-coded models, tile-grouped CV, Old Oak test |
| `ADS_final_damage.m` | synthetic road damage test |
| `ADS_final_map_main.m`, `ADS_final_map3_main.m` to `ADS_final_map6_main.m` | sliding-window maps and the three-class attempts |
| `ADS_final_tune_main.m`, `ADS_final_more_main.m` | SVM tuning and the all-squares run |

The `_main.m` files hold only the new code; append the helper functions from `code/ADS_midterm.m` (line 468 to the end) before running. Start `parpool('Threads')` first in MATLAB Online.
