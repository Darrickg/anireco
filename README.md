# Anime Recommender System

A data mining project to build and evaluate an anime recommender system using user profiles, anime metadata, and user–anime interactions using [azathoth42's MyAnimeList dataset on Kaggle](https://www.kaggle.com/datasets/azathoth42/myanimelist/data).

**Goal:** Given a user's profile, recommend the **top *k* anime** that the user is most likely to enjoy.

> **Data storage:** Raw Kaggle files and large processed datasets are **not committed to GitHub**. The `01_load_dataset_initial.ipynb` notebook downloads the source dataset and can reproduce the processed data in Google Colab.

## Getting Started

### Generating the raw (sampled) dataset

1. Open `notebooks/01_load_dataset_initial_revised.ipynb` in Google Colab (upload it or use GitHub's **Open in Colab** option).
2. Select a runtime with enough available **disk space and RAM**.
3. Run the notebook from top to bottom. Descriptions for each section are embedded into the notebook.
4. After processing, the notebook creates an intermediate dataset called `myanimelist_tv_user_sample_merged.parquet`. This can be saved locally and used for future (separate) Colab runtimes, as an alternative to running this notebook each time to regenerate the dataset.
    * **NOTE**: The exported dataset will be ~80MB.
    * See notebook for instructions on saving the intermediate dataset locally.

### Loading a local copy of the dataset

1. Create a new notebook in Colab.
2. Open Colab's **Files** sidebar.
3. Press the `Upload to session storage` button.
4. Find and upload the dataset file.
5. With pandas installed and imported, read the dataset in via
    ```
    merged_df = pd.read_parquet("{path_to_file/filename}")
    ```
    replacing `{path_to_file/filename}` with the actual path and filename, for example
    ```
    merged_df = pd.read_parquet("/content/myanimelist_tv_user_sample_merged.parquet")
    ```

### Data pipeline

Run these notebooks in order, in the same Colab session (or upload the previous step's output file to `/content/`):

| Step | Notebook | Reads | Writes |
|---|---|---|---|
| 1 | `notebooks/01_load_dataset_initial_revised.ipynb` | Kaggle `azathoth42/myanimelist` (via `kagglehub`) | `/content/processed/myanimelist_tv_user_sample_merged.parquet` |
| 2 | `notebooks/03_preprocessing.ipynb` | `myanimelist_tv_user_sample_merged.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/myanimelist_preprocessed.parquet` |
| 3 | `notebooks/04_feature_selection.ipynb` | `myanimelist_preprocessed.parquet` | `myanimelist_selected.parquet` |
| 4 | `notebooks/05_user_profiles.ipynb` | `myanimelist_selected.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/user_profiles.parquet` |
| 5 | `notebooks/06_em_clustering.ipynb` | `user_profiles.parquet` | `/content/processed/user_clusters_em.parquet`, `/content/processed/em_tuning_results.csv` |
| 5 | `notebooks/06_kmeans_clustering.ipynb` | `user_profiles.parquet` | `/content/processed/user_clusters_kmeans.parquet`, `/content/processed/kmeans_tuning_results.csv`, `/content/processed/kmeans_cluster_profiles.csv` |
| 6 | `notebooks/07_ocsvm_outlier_detection.ipynb` | `user_profiles.parquet` | `/content/processed/user_outliers_ocsvm.parquet`, `/content/processed/ocsvm_tuning_results.csv`, `/content/processed/ocsvm_model_comparison.csv` |
| 6 | `notebooks/07_outliers_lof.ipynb` | `user_profiles.parquet` | `/content/processed/user_outliers_lof.parquet`, `/content/processed/lof_tuning_results.csv` |
| 7 | `notebooks/08_classification_feature_selection.ipynb` | `myanimelist_selected.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/classification_data.parquet`, `/content/processed/selected_features.csv`, `/content/processed/feature_selection_results.csv` |
| 8 | `notebooks/09_logistic_regression_classifier.ipynb` | `classification_data.parquet`, `selected_features.csv` (from `/content/processed/` or `/content/`) | `/content/processed/lr_tuning_results.csv`, `/content/processed/lr_validation_results.csv`, `/content/processed/lr_cv_summary.csv`, `/content/processed/lr_test_results.csv` |
| 8 | `notebooks/09_knn_classifier.ipynb` | `classification_data.parquet`, `selected_features.csv` | `/content/processed/knn_results.csv`, `/content/processed/knn_tuning_results.csv`, `/content/processed/knn_timing_results.csv`, `/content/processed/knn_test_predictions.parquet` |

## Notes

* The dataset produced by `01_load_dataset_initial_revised.ipynb` still requires multiple gigabytes of RAM. The notebook samples the interactions before joining and uses Parquet for disk storage, but the merged frame is still held in memory. If Colab runs out of memory, reduce the sample fraction (`SAMPLE_FRACTION`).  
    **IMPORTANT**: Reducing the sample fraction will require regenerating the dataset with `01_load_dataset_initial_revised.ipynb`. This newly-generated copy will be out-of-sync with your teammates' local copies.

## Dataset
<!-- TODO: Dataset description -->

## Data Preprocessing and EDA

1. Follow instructions in the `Getting Started` section of the README.
2. Upload `notebooks/02_EDA_revised.ipynb` in the same Google Colab environment.
3. Run the notebook from top to bottom. Descriptions for each section are embedded into the notebook.

### Feature Selection

1. Follow the `Getting Started` steps, then run `notebooks/03_preprocessing.ipynb` in the same Google Colab environment. It produces `myanimelist_preprocessed.parquet`.
2. Upload `notebooks/04_feature_selection.ipynb` to the same environment.
3. Make sure `myanimelist_preprocessed.parquet` is in `/content/`, or upload it.
4. Run the notebook from top to bottom. Descriptions for each section are embedded in the notebook.
5. Save `myanimelist_selected.parquet`.

### Feature selection for classification

1. Run `notebooks/08_classification_feature_selection.ipynb` after `04_feature_selection.ipynb` (or upload `myanimelist_selected.parquet` to `/content/`). It takes about 6 minutes. Use a `myanimelist_selected.parquet` made from the current `03_preprocessing.ipynb`; an older file has a `data_split` text column, which is skipped with a message.
2. It defines the input features and the target (`target_liked`), excludes the columns that leak the target, and splits the ratings 60/20/20 into training, validation and test sets, stratified by the target, with 5 stratified folds on the training set.
3. Mutual information, Lasso (L1 logistic regression) and RFE are fit on training rows only, and the number of features for each is chosen with 5-fold stratified cross-validation. Reference models are then compared with and without feature selection on the validation set, and the chosen features are checked for how much each one matters (validation ROC AUC alone and when left out).
4. Outputs: `/content/processed/classification_data.parquet` (features, `target_liked`, `split` and `cv_fold` per rating), `/content/processed/selected_features.csv` (scores from each method; the `chosen` column is the set to use for "with feature selection") and `/content/processed/feature_selection_results.csv`.
5. Classifiers should load `classification_data.parquet`, train on `split == 'train'` (with `cv_fold` for 5-fold cross-validation), tune on `split == 'validation'` and report final scores on `split == 'test'`.

## Data Mining Methods

### Clustering input (shared by K-Means, DBSCAN and EM)

All clustering notebooks cluster **users**, not individual ratings, and use the same table so their results can be compared:

1. Run `notebooks/03_preprocessing.ipynb`, `notebooks/04_feature_selection.ipynb`, then `notebooks/05_user_profiles.ipynb`.
2. Load `/content/processed/user_profiles.parquet`: one row per user (`username`) with 89 feature columns.
3. Use the `genre_share__`, `liked_genre_share__`, `avg_` and `user_` columns as clustering features. `n_ratings` and `liked_rate` describe each user but are not clustering features.
4. Fit the clustering algorithm on all of these features. Use PCA or t-SNE only to plot the clusters.

### EM clustering

1. Run `notebooks/06_em_clustering.ipynb` after `05_user_profiles.ipynb`. The grid search takes about 8 minutes.
2. The tuned model is the one with the highest silhouette score and is the one to compare with K-Means and DBSCAN. The model with the lowest BIC is reported alongside it.
3. Outputs: `/content/processed/user_clusters_em.parquet` (clusters and confidence per user for both models) and `/content/processed/em_tuning_results.csv` (baseline and full grid).

## DBSCAN Clustering

1. Follow instructions from `Getting Started` to `Feature Selection`.
2. Upload `notebooks/06_dbscan.ipynb` in the same Google Colab environment or upload `user_profiles.parquet` from `notebooks/05_user_profiles.ipynb` to `/content/`.
3. Run the notebook from top to bottom. Descriptions for each section are embedded into the notebook.
4. Save `user_clusters_dbscan.parquet` and `dbscan_tuning_results.csv` if needed.


### K-Means Clustering

1. If it's your first time running `06_.*.ipynb`, upload and run `05_user_profiles.ipynb` in Colab; it will output `user_profiles.parquet`, which will serve as the input for `06_.*.ipynb`. You may want to download a local copy of `user_profiles.parquet` for future use.
2. Upload and run `06_kmeans_clustering.ipynb` in Colab; ensure you have run step 1 within the same colab session, or `user_profiles.parquet` has been uploaded from a previous run of `05_user_profiles.ipynb`.
3. The tuned model is the one with the highest silhouette score and is the one to compare with EM clustering and DBSCAN. The baseline model (using sci-kit learn defaults) is reported alongside it.
4. Outputs: 
    - `/content/processed/user_clusters_kmeans.parquet`: one row per user with their cluster label according to tuned and baseline model, along with the distance to the centroid of the tuned model.
    - `/content/processed/kmeans_cluster_profiles.csv`: results of tuned K-means clustering; includes users, mean_ratings, mean_liked_rate, share_of_users, mean_centroid_distance, top_genres_by_lift for each of the two clusters.
    - `/content/processed/kmeans_tuning results.csv`: contains hyperparameter tuning results; includes n_clusters, clusters_used, inertia, silhouette, calinski_harabasz, davies_bouldin, n_iter,largest_cluster_share, smallest_cluster_size, fit_seconds for all K from 2 to 20.

### Outlier detection: Local Outlier Factor (LOF)

1. Run `notebooks/07_outliers_lof.ipynb` after `05_user_profiles.ipynb` (or upload `user_profiles.parquet` to `/content/`). It takes about 1 minute.
2. LOF is fit on the same 89 standardized user features as the clustering notebooks. PCA is only used to plot the outliers.
3. The tuned `n_neighbors` is the one whose outliers agree most with two reference detectors (lowest EM log-likelihood and Isolation Forest); ties go to the smallest value. `contamination` is set to 2% and checked against the spread of the LOF scores. The baseline uses scikit-learn's defaults.
4. The outliers are kept: they are light users with niche tastes, hold 0.5% of the ratings, and removing them does not clearly improve the EM clustering.
5. Outputs: `/content/processed/user_outliers_lof.parquet` (`username`, `lof_outlier`, `lof_score`) and `/content/processed/lof_tuning_results.csv` (baseline and `n_neighbors` grid).

### Outlier Detection: One-Class Support Vector Machine
1. If it's your first time running `07_ocsvm_outlier_detection.ipynb`, upload and run `05_user_profiles.ipynb` in Colab; it will output `user_profiles.parquet`, which will serve as the input for `07_ocsvm_outlier_detection.ipynb`. You may want to download a local copy of `user_profiles.parquet` for future use.
2. Upload and run `07_ocsvm_outlier_detection.ipynb` in Colab; ensure you have run step 1 within the same colab session, or `user_profiles.parquet` has been uploaded from a previous run of `05_user_profiles.ipynb`.
3. The tuned model is the one with that maximizes the margin (i.e., the difference between the greatest inlier score (<0) and least outlier score (>0), normalized using the standard deviation of all scores). The baseline model (using sci-kit learn defaults) is reported alongside it.
4. Outputs: 
    - `/content/processed/user_outliers_ocsvm.parquet`: one row per user with their predicted outlier labels and outlier score using baseline and tuned models.
    - `/content/processed/ocsvm_tuning_results.csv`: a table containing results of the grid search (i.e., hyperparameter tuning results)
    - `/content/processed/ocsvm_model_comparison.csv`: a table containing a comparison of the baseline vs tuned models.

### Classification: Logistic Regression
1. Run `notebooks/09_logistic_regression_classifier.ipynb` after `08_classification_feature_selection.ipynb` (or upload `classification_data.parquet` and `selected_features.csv` to `/content/`).
2. See markdown cells in the notebook for more info on each step.
3. Outputs: 
    - `lr_tuning_results.csv`: tested hyperparameter configurations 
    - `lr_validation_results.csv`: model performance comparison on validation set
    - `lr_cv_summary.csv`: mean and standard deviation of evaluation metrics on 5-fold cross validation
    - `lr_test_results.csv`: model performance comparison on test set

### Classification: K-Nearest Neighbours (KNN)

1. Run `notebooks/09_knn_classifier.ipynb` after `08_classification_feature_selection.ipynb` (or upload `classification_data.parquet` and `selected_features.csv` to `/content/`). It takes about 6 minutes on a 12-core machine and several times longer on Colab's free tier.
2. It uses the shared splits and folds from notebook 08: all 281 candidate features (without feature selection) and the `chosen` features (with feature selection). The features are not standardized again, since notebook 03 already standardized the numeric columns.
3. KNN stores every training row and compares each prediction with them, so models are fit on a fixed-seed 50,000-row training sample (and one model with the selected features on the full training set). The other classifiers train on all 438,003 training rows, so the full-training-set model is the fairest one to compare with them. The baseline uses scikit-learn's defaults.
4. Tuning: grid search over `n_neighbors`, `weights` and `p` (Manhattan or Euclidean) with 5-fold cross-validation on the shared `cv_fold` values, scored by ROC AUC. `algorithm` and `leaf_size` are compared by fit and prediction time.
5. The baseline and tuned models are scored once on the shared test set (accuracy, precision, recall, F1, ROC AUC, confusion matrix, ROC curve, fit and prediction time), and prediction time and memory are measured for growing training samples.
6. Outputs: `/content/processed/knn_results.csv` (validation and test scores and times), `/content/processed/knn_tuning_results.csv` (grid with mean and standard deviation over folds), `/content/processed/knn_timing_results.csv` and `/content/processed/knn_test_predictions.parquet` (test probabilities per model, for comparing classifiers).

## PCA and t-SNE
1. Run through a clustering method and save its output.
2. Set the dataset path in pd.read_parquet("/content/dataset_name").
3. Run all cells top to bottom.
4. Set the PC constant in PCA(n_components=...) to at least the number the variance cell reports.
5. Call plot_clusters(labels, "Name") with your cluster labels. Reference the example call as needed.

### Isolation Forest Outlier Detection
1. Follow instructions from `Getting Started` to `DBSCAN Clustering`.
2. Upload `notebooks/06_dbscan.ipynb` and `05_user_profiles.ipynb`, or follow step 1 in the same Colab environment.
4. Run `07_isolation_forest_outliers.ipynb` top to bottom.
5. Save `user_outliers_isolation_forest.parquet` and csv files as needed.

### Classification: Multilayer Perceptron
1. Follow instructions from `Getting Started` to `Isolation Forest Outlier Detection`.
2. Run `09_classification_feature_selection.ipynb` and save `classification_data.parquet` and `selected_features.csv`.
3. Upload both files to `/content`, along with `user_outliers_isolation_forest.parquet` if you want the with/without flagged users comparison, or follow step 2 in the same Colab environment.
4. Run `09_multilayer_perceptron_classification.ipynb` top to bottom.
5. Save `MLP.parquet`, `MLP.csv` and `mlp_tuning_results.csv` from `/content/processed` as needed.

## Evaluation
<!-- TODO: Evaluation method and results -->

## Attribution

### Data

[MyAnimeList Dataset — azathoth42, Kaggle](https://www.kaggle.com/datasets/azathoth42/myanimelist/data).

### Methodology

Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*, 331–370. https://doi.org/10.1023/A:1021240730564

Cacheda, F., Carneiro, V., Fernández, D., & Formoso, V. (2011). Comparison of collaborative filtering algorithms: Limitations of current techniques and proposals for scalable, high-performance recommender systems. *ACM Transactions on the Web, 5*(1), Article 2. https://doi.org/10.1145/1921591.1921593

Račinský, M. (2018). *MyAnimeList Dataset* [Dataset]. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/45582

Wang, X., He, X., Feng, F., Nie, L., & Chua, T.-S. (2018). TEM: Tree-enhanced embedding model for explainable recommendation. *Proceedings of the 2018 World Wide Web Conference*, 1543–1552. https://doi.org/10.1145/3178876.3186066

Yacoub, P., Kaouach, M. M., Alhazba, S. A. S., & Al-Betar, M. A. (2026). Comparative analysis of clustering algorithms: K-means, DBSCAN, and Gaussian mixture model. *2026 17th Student Research Conference on Applied Computing (SRC)*, 1–6. https://doi.org/10.1109/SRC70627.2026.11550722
