# Anime Recommender System

A data mining project to build and evaluate an anime recommender system using user profiles, anime metadata, and user–anime interactions using [azathoth42's MyAnimeList dataset on Kaggle](https://www.kaggle.com/datasets/azathoth42/myanimelist/data).

**Goal:** Given a user's profile, recommend the **top *k* anime** that the user is most likely to enjoy.

> **About this repo:** This is a copy of our group project for CMPT 455/459 (Data Mining) at Simon Fraser University, moved over from the SFU GitHub (`github.sfu.ca/ffa21/anireco`). The full commit history and branches came with it. Pull requests, reviews and issues stayed on the SFU server. Team: Darrick Gunawan ([@Darrickg](https://github.com/Darrickg)), Francis Ferrer ([@ApplesDaddy](https://github.com/ApplesDaddy)) and Lex Purdon ([@lex-purdon](https://github.com/lex-purdon)).

> **Data storage:** Raw Kaggle files and large processed datasets are **not committed to GitHub**. The `01_load_dataset_initial_revised.ipynb` notebook downloads the source dataset and can reproduce the processed data in Google Colab.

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

Run these notebooks in order, in the same Colab session (or upload the previous step's output file to `/content/`). Notebooks that share a step number are independent of each other, unless indicated that it reads another notebook's output.

| Step | Notebook | Reads | Writes |
|---|---|---|---|
| 1 | `notebooks/01_load_dataset_initial_revised.ipynb` | Kaggle `azathoth42/myanimelist` (via `kagglehub`) | `/content/processed/myanimelist_tv_user_sample_merged.parquet` |
| 2 | `notebooks/03_preprocessing.ipynb` | `myanimelist_tv_user_sample_merged.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/myanimelist_preprocessed.parquet` |
| 3 | `notebooks/04_feature_selection.ipynb` | `myanimelist_preprocessed.parquet` (from `/content/processed/` or `/content/`) | `/content/myanimelist_selected.parquet` |
| 4 | `notebooks/05_user_profiles.ipynb` | `myanimelist_selected.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/user_profiles.parquet` |
| 5 | `notebooks/06_em_clustering.ipynb` | `user_profiles.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/user_clusters_em.parquet`, `/content/processed/em_tuning_results.csv` |
| 5 | `notebooks/06_kmeans_clustering.ipynb` | `user_profiles.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/user_clusters_kmeans.parquet`, `/content/processed/kmeans_tuning_results.csv`, `/content/processed/kmeans_cluster_profiles.csv` |
| 5 | `notebooks/06_dbscan.ipynb` | `user_profiles.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/user_clusters_dbscan.parquet`, `/content/processed/dbscan_tuning_results.csv` |
| 6 | `notebooks/07_ocsvm_outlier_detection.ipynb` | `user_profiles.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/user_outliers_ocsvm.parquet`, `/content/processed/ocsvm_tuning_results.csv`, `/content/processed/ocsvm_model_comparison.csv` |
| 6 | `notebooks/07_outliers_lof.ipynb` | `user_profiles.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/user_outliers_lof.parquet`, `/content/processed/lof_tuning_results.csv` |
| 6 | `notebooks/07_isolation_forest_outliers.ipynb` | `user_profiles.parquet`, `user_clusters_dbscan.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/user_outliers_isolation_forest.parquet`, `/content/processed/isolation_forest_summary.csv`, `/content/processed/isolation_forest_tuning_results.csv` |
| 7 | `notebooks/08_classification_feature_selection.ipynb` | `myanimelist_selected.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/classification_data.parquet`, `/content/processed/selected_features.csv`, `/content/processed/feature_selection_results.csv` |
| 8 | `notebooks/09_logistic_regression_classifier.ipynb` | `classification_data.parquet`, `selected_features.csv` (from `/content/processed/` or `/content/`) | `/content/processed/lr_tuning_results.csv`, `/content/processed/lr_validation_results.csv`, `/content/processed/lr_cv_summary.csv`, `/content/processed/lr_test_results.csv` |
| 8 | `notebooks/09_knn_classifier.ipynb` | `classification_data.parquet`, `selected_features.csv` (from `/content/processed/` or `/content/`) | `/content/processed/knn_results.csv`, `/content/processed/knn_tuning_results.csv`, `/content/processed/knn_timing_results.csv`, `/content/processed/knn_test_predictions.parquet` |
| 8 | `notebooks/09_multilayer_perceptron_classification.ipynb` | `classification_data.parquet`, `selected_features.csv`, optionally `user_outliers_isolation_forest.parquet` (from `/content/processed/` or `/content/`) | `/content/processed/mlp_test_predictions.parquet`, `/content/processed/mlp_results.csv`, `/content/processed/mlp_tuning_results.csv` |

## Notes

* The dataset produced by `01_load_dataset_initial_revised.ipynb` still requires multiple gigabytes of RAM. The notebook samples the interactions before joining and uses Parquet for disk storage, but the merged frame is still held in memory. If Colab runs out of memory, reduce the sample fraction (`SAMPLE_FRACTION`).  
    **IMPORTANT**: Reducing the sample fraction will require regenerating the dataset with `01_load_dataset_initial_revised.ipynb`. This newly-generated copy will be out-of-sync with your teammates' local copies.

Rather than following the below instructions for running each notebook separately, the entire pipeline can be run top to bottom with `anime_recommender.ipynb`. However, this will take upwards of 2 hours due to various hyperparameter tuning grid and random search implementations. 

## Dataset
Source: Račinský's (2018) MyAnimeList dataset on Kaggle (last updated 2018), which combines user profiles, user watch lists and scores, along with anime metadata. The full user-anime file has about 80 million ratings which we sample in `01_load_dataset_initial_revised.ipynb` to keep TV anime. 

Our notebooks use this sample with 5,000 users and 730,005 ratings, which could change if sampling settings are modified in `01_load_dataset_initial_revised.ipynb`. Our clustering and outlier detection algorithms use one row per user (defined in `05_user_profiles.ipynb`), while classification uses one row per rating (defined in `08_classification_feature_selection.ipynb`).

Our target, `target_liked`, is 1 when a user rated an anime at or above their own mean TV rating. These ratings are split 60/20/20 into training, validation, and test sets with 5 folds on the training set for use in classification algorithms. 

### Data Preprocessing and EDA

1. Follow instructions in the `Getting Started` section of the README.
2. Upload `notebooks/02_EDA_revised.ipynb` in the same Google Colab environment.
3. Run the notebook from top to bottom. Descriptions for each section are embedded into the notebook.

### Feature Selection

1. Follow the `Getting Started` steps, then run `notebooks/03_preprocessing.ipynb` in the same Google Colab environment. It produces `myanimelist_preprocessed.parquet`.
2. Upload `notebooks/04_feature_selection.ipynb` to the same environment.
3. Make sure `myanimelist_preprocessed.parquet` is in `/content/`, or upload it.
4. Run the notebook from top to bottom. Descriptions for each section are embedded in the notebook.
5. Save `myanimelist_selected.parquet` if needed for future reference.

## Data Mining Methods

These methods include clustering, outlier detection, and classification in the order of the data pipeline above.

## Clustering

### Clustering input (shared by K-Means, DBSCAN and EM)

All clustering notebooks cluster **users**, not individual ratings, and use the same table so their results can be compared.

1. Run `notebooks/03_preprocessing.ipynb`, `notebooks/04_feature_selection.ipynb`, then `notebooks/05_user_profiles.ipynb`.
2. Load `/content/processed/user_profiles.parquet`: one row per user (`username`) with 89 feature columns.
3. Use the `genre_share__`, `liked_genre_share__`, `avg_` and `user_` columns as clustering features. `n_ratings` and `liked_rate` describe each user but are not clustering features.
4. Fit the clustering algorithm on all of these features. Use PCA or t-SNE only to plot the clusters, not for dimensionality reduction.

### EM clustering

1. Run `notebooks/06_em_clustering.ipynb` after `05_user_profiles.ipynb`. The grid search takes about 8 minutes.
2. The tuned model is the one with the highest silhouette score and is the one to compare with K-Means and DBSCAN. The model with the lowest BIC is reported alongside it.
3. Save outputs if needed for future reference.
    - `/content/processed/user_clusters_em.parquet`: clusters and confidence per user for both models.
    - `/content/processed/em_tuning_results.csv`: baseline and full grid.

### K-Means Clustering

1. If it's your first time running `06_.*.ipynb`, upload and run `05_user_profiles.ipynb` in Colab; it will output `user_profiles.parquet`, which will serve as the input for `06_.*.ipynb`. You may want to download a local copy of `user_profiles.parquet` for future use.
2. Upload and run `06_kmeans_clustering.ipynb` in Colab; ensure you have run step 1 within the same colab session, or `user_profiles.parquet` has been uploaded from a previous run of `05_user_profiles.ipynb`.
3. The tuned model is the one with the highest silhouette score and is the one to compare with EM clustering and DBSCAN. The baseline model (using sci-kit learn defaults) is reported alongside it.
4. Save outputs if needed for future reference.
    - `/content/processed/user_clusters_kmeans.parquet`: one row per user with their cluster label according to tuned and baseline model, along with the distance to the centroid of the tuned model.
    - `/content/processed/kmeans_cluster_profiles.csv`: results of tuned K-means clustering; includes users, mean_ratings, mean_liked_rate, share_of_users, mean_centroid_distance, top_genres_by_lift for each of the two clusters.
    - `/content/processed/kmeans_tuning results.csv`: contains hyperparameter tuning results; includes n_clusters, clusters_used, inertia, silhouette, calinski_harabasz, davies_bouldin, n_iter,largest_cluster_share, smallest_cluster_size, fit_seconds for all K from 2 to 20.

### DBSCAN Clustering

1. Run `notebooks/06_dbscan.ipynb` after `05_user_profiles.ipynb` (or upload `user_profiles.parquet` to `/content/`).
2. It clusters on all 89 standardized user features, like the other clustering notebooks. Set `FEATURE_SET = 'user_plus_avg'` to run the 9 feature version instead. PCA and t-SNE are only used to plot the result.
3. The tuned model comes from a grid over `eps` and `min_samples`. DBSCAN does not split the users into several sizeable clusters, so the result is one core group plus noise users (about 5% of users), and DBSCAN is used as an outlier detector. See the notebook for how the noise level is set.
4. Save outputs if needed for future reference. 
    - `/content/processed/user_clusters_dbscan.parquet`: `username`, cluster label, noise flag and core flag per user.
    - `/content/processed/dbscan_tuning_results.csv`: baseline and full grid.

## Outlier Detection

### Local Outlier Factor (LOF)

1. Run `notebooks/07_outliers_lof.ipynb` after `05_user_profiles.ipynb` (or upload `user_profiles.parquet` to `/content/`). It takes about 1 minute.
2. LOF is fit on the same 89 standardized user features as the clustering notebooks. PCA is only used to plot the outliers.
3. The tuned `n_neighbors` is the one whose outliers agree most with two reference detectors (lowest EM log-likelihood and Isolation Forest); ties go to the smallest value. `contamination` is set to 2% and checked against the spread of the LOF scores. The baseline uses scikit-learn's defaults.
4. The outliers are kept: they are light users with niche tastes, hold 0.5% of the ratings, and removing them does not clearly improve the EM clustering.
5. Save outputs if needed for future reference.
    - `/content/processed/user_outliers_lof.parquet`: `username`, `lof_outlier`, `lof_score`
    - `/content/processed/lof_tuning_results.csv`: baseline and `n_neighbors` grid.

### One-Class Support Vector Machine
1. If it's your first time running `07_ocsvm_outlier_detection.ipynb`, upload and run `05_user_profiles.ipynb` in Colab; it will output `user_profiles.parquet`, which will serve as the input for `07_ocsvm_outlier_detection.ipynb`. You may want to download a local copy of `user_profiles.parquet` for future use.
2. Upload and run `07_ocsvm_outlier_detection.ipynb` in Colab; ensure you have run step 1 within the same colab session, or `user_profiles.parquet` has been uploaded from a previous run of `05_user_profiles.ipynb`.
3. The tuned model is the one that maximizes the margin (i.e., the difference between the greatest inlier score (<0) and least outlier score (>0), normalized using the standard deviation of all scores). The baseline model (using sci-kit learn defaults) is reported alongside it.
4. Save outputs if needed for future reference.
    - `/content/processed/user_outliers_ocsvm.parquet`: one row per user with their predicted outlier labels and outlier score using baseline and tuned models.
    - `/content/processed/ocsvm_tuning_results.csv`: a table containing results of the grid search (i.e., hyperparameter tuning results).
    - `/content/processed/ocsvm_model_comparison.csv`: a table containing a comparison of the baseline vs tuned models.

### Isolation Forest
 
1. Run `notebooks/06_dbscan.ipynb` first, then `notebooks/07_isolation_forest_outliers.ipynb` (same Colab session, or upload `user_profiles.parquet` and `user_clusters_dbscan.parquet` to `/content/`). The notebook stops with an error if the DBSCAN file is missing.
2. Isolation Forest is fit on the same 89 standardized user features as the clustering notebooks.
3. There are no true outlier labels, so the tuning compares each configuration's flagged users with the DBSCAN noise users, which is a proxy and not ground truth. A coarse grid over `n_estimators`, `max_samples`, `max_features` and `contamination` is followed by a finer grid around the best values. The baseline uses scikit-learn's defaults.
4. The notebook compares flagged and non-flagged users and records a keep-or-remove decision for the flagged users, which is `keep`.
5. Save outputs if needed for future reference.
    - `/content/processed/user_outliers_isolation_forest.parquet`: outlier flag, anomaly score and keep decision per user.
    - `/content/processed/isolation_forest_summary.csv`: tuned and baseline settings and scores (agreement with DBSCAN noise users), the number and share of flagged users, and the keep-or-remove decision.
    - `/content/processed/isolation_forest_tuning_results.csv`: every configuration tried in the coarse and fine grid searches, with its agreement scores and a `stage` column (`coarse` or `fine`).

## Classification

### Feature selection for classification

1. Run `notebooks/08_classification_feature_selection.ipynb` after `04_feature_selection.ipynb` (or upload `myanimelist_selected.parquet` to `/content/`). It takes about 6 minutes. Use a `myanimelist_selected.parquet` made from the current `03_preprocessing.ipynb`; an older file has a `data_split` text column, which is skipped with a message.
2. It defines the input features and the target (`target_liked`), excludes the columns that leak the target, and splits the ratings 60/20/20 into training, validation and test sets, stratified by the target, with 5 stratified folds on the training set.
3. Mutual information, Lasso (L1 logistic regression) and RFE are fit on training rows only, and the number of features for each is chosen with 5-fold stratified cross-validation. Reference models are then compared with and without feature selection on the validation set, and the chosen features are checked for how much each one matters (validation ROC AUC alone and when left out).
4. Save outputs if needed for future reference.
    - `/content/processed/classification_data.parquet`: features, `target_liked`, `split` and `cv_fold` per rating.
    - `/content/processed/selected_features.csv`: scores from each method; the `chosen` column is the set to use for "with feature selection".
    - `/content/processed/feature_selection_results.csv`.
5. Classifiers should load `classification_data.parquet`, train on `split == 'train'` (with `cv_fold` for 5-fold cross-validation), tune on `split == 'validation'` and report final scores on `split == 'test'`.

### Logistic Regression
1. Run `notebooks/09_logistic_regression_classifier.ipynb` after `08_classification_feature_selection.ipynb` (or upload `classification_data.parquet` and `selected_features.csv` to `/content/`).
2. See markdown cells in the notebook for more info on each step.
3. Save outputs if needed for future reference.
    - `lr_tuning_results.csv`: tested hyperparameter configurations.
    - `lr_validation_results.csv`: model performance comparison on validation set.
    - `lr_cv_summary.csv`: mean and standard deviation of evaluation metrics on 5-fold cross validation.
    - `lr_test_results.csv`: model performance comparison on test set.

### K-Nearest Neighbours (KNN)

1. Run `notebooks/09_knn_classifier.ipynb` after `08_classification_feature_selection.ipynb` (or upload `classification_data.parquet` and `selected_features.csv` to `/content/`). It takes about 6 minutes on a 12-core machine and several times longer on Colab's free tier.
2. It uses the shared splits and folds from notebook 08: all 281 candidate features (without feature selection) and the `chosen` features (with feature selection). The features are not standardized again, since notebook 03 already standardized the numeric columns.
3. KNN stores every training row and compares each prediction with them, so models are fit on a fixed-seed 50,000-row training sample (and one model with the selected features on the full training set). The other classifiers train on all 438,003 training rows, so the full-training-set model is the fairest one to compare with them. The baseline uses scikit-learn's defaults.
4. Tuning: grid search over `n_neighbors`, `weights` and `p` (Manhattan or Euclidean) with 5-fold cross-validation on the shared `cv_fold` values, scored by ROC AUC. `algorithm` and `leaf_size` are compared by fit and prediction time.
5. The baseline and tuned models are scored once on the shared test set (accuracy, precision, recall, F1, ROC AUC, confusion matrix, ROC curve, fit and prediction time), and prediction time and memory are measured for growing training samples.
6. Save outputs if needed for future reference.
    - `/content/processed/knn_results.csv`: validation and test scores and times.
    - `/content/processed/knn_tuning_results.csv`: grid with mean and standard deviation over folds.
    - `/content/processed/knn_timing_results.csv`.
    - `/content/processed/knn_test_predictions.parquet`: test probabilities per model, for comparing classifiers.

### Multilayer Perceptron (MLP)
 
1. Run `notebooks/09_multilayer_perceptron_classification.ipynb` after `08_classification_feature_selection.ipynb` (or upload `classification_data.parquet` and `selected_features.csv` to `/content/`). To include the with/without flagged users comparison, also run `07_isolation_forest_outliers.ipynb` first (or upload `user_outliers_isolation_forest.parquet` to `/content/`). Without that file the comparison is skipped.
2. It uses the shared splits and folds from notebook 08: all 281 candidate features (without feature selection) and the `chosen` features (with feature selection). Features are standardized inside the pipeline, fit on training rows only.
3. The initial network has two hidden layers (64 and 32 neurons) with ReLU, trained with Adam and early stopping. Tuning is a random search over `hidden_layer_sizes`, `activation`, `alpha`, `learning_rate_init` and `batch_size`, run on a 100,000-row sample of the training set with the shared `cv_fold` values, scored by ROC-AUC. The best configuration is refit on all training rows.
4. Cases compared: baseline and tuned models, each with and without feature selection, plus the tuned selected-features model trained with and without the users flagged by Isolation Forest. The notebook reports 5-fold cross-validation, scores every model once on the shared test set (accuracy, precision, recall, F1, ROC AUC, confusion matrix, ROC curve), and records training time, epochs, number of weights and inference time. It also ranks unrated anime for two example users.
5. Save outputs if needed for future reference.
    - `/content/processed/mlp_test_predictions.parquet`: test probabilities per model, for comparing classifiers.
    - `/content/processed/mlp_results.csv`: validation and test scores, times and the cross-validation summary.
    - `/content/processed/mlp_tuning_results.csv`: random search configurations.

## Evaluation

Evaluation metrics and results are in each notebook's output cells and output CSV files. The provided report summarizes our results and thoughts.

## Attribution

Various references are listed below in `Methodology`, a few notebooks also include cited websites used for research.

### Data

[MyAnimeList Dataset — azathoth42, Kaggle](https://www.kaggle.com/datasets/azathoth42/myanimelist/data).

### Methodology

Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*, 331–370. https://doi.org/10.1023/A:1021240730564

Cacheda, F., Carneiro, V., Fernández, D., & Formoso, V. (2011). Comparison of collaborative filtering algorithms: Limitations of current techniques and proposals for scalable, high-performance recommender systems. *ACM Transactions on the Web, 5*(1), Article 2. https://doi.org/10.1145/1921591.1921593

Račinský, M. (2018). *MyAnimeList Dataset* [Dataset]. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/45582

Wang, X., He, X., Feng, F., Nie, L., & Chua, T.-S. (2018). TEM: Tree-enhanced embedding model for explainable recommendation. *Proceedings of the 2018 World Wide Web Conference*, 1543–1552. https://doi.org/10.1145/3178876.3186066

Yacoub, P., Kaouach, M. M., Alhazba, S. A. S., & Al-Betar, M. A. (2026). Comparative analysis of clustering algorithms: K-means, DBSCAN, and Gaussian mixture model. *2026 17th Student Research Conference on Applied Computing (SRC)*, 1–6. https://doi.org/10.1109/SRC70627.2026.11550722
