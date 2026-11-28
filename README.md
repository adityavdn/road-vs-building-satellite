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

Next stage (in progress): a final, fuller version of this project.

Built by Aditya Vardhan Sivalanka, MSc Data Science, University of Roehampton.
