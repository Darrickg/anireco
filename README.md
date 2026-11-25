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

1. Follow instructions from `Getting Started` to `Preprocessing`.
2. Upload `notebooks/04_feature_selection.ipynb` in the same Google Colab environment.
3. Upload "myanimelist_preprocessed.parquet" in the same Google Colab environment.
4. Run the notebook from top to bottom. Descriptions for each section are embedded into the notebook.
5. Save "myanimelist_selected.parquet".

## Data Mining Methods



### K-Means Clustering

1. If it's your first time running `06_.*.ipynb`, upload and run `05_user_profiles.ipynb` in Colab; it will output `user_profiles.parquet`, which will serve as the input for `06_.*.ipynb`. You may want to download a local copy of `user_profiles.parquet` for future use.
2. Upload and run `06_kmeans_clustering.ipynb` in Colab; ensure you have run step 1 within the same colab session, or `user_profiles.parquet` has been uploaded from a previous run of `05_user_profiles.ipynb`.
3. The tuned model is the one with the highest silhouette score and is the one to compare with EM clustering and DBSCAN. The baseline model (using sci-kit learn defaults) is reported alongside it.
4. Outputs: 
    - `/content/processed/user_clusters_kmeans.parquet`: one row per user with their cluster label according to tuned and baseline model, along with the distance to the centroid of the tuned model.
    - `/content/processed/kmeans_cluster_profiles.csv`: results of tuned K-means clustering; includes users, mean_ratings, mean_liked_rate, share_of_users, mean_centroid_distance, top_genres_by_lift for each of the two clusters.
    - `/content/processed/kmeans_tuning results.csv`: contains hyperparameter tuning results; includes n_clusters, clusters_used, inertia, silhouette, calinski_harabasz, davies_bouldin, n_iter,largest_cluster_share, smallest_cluster_size, fit_seconds for all K from 2 to 20.

## PCA and t-SNE
1. Run through a clustering method and save its output.
2. Set the dataset path in pd.read_parquet("/content/dataset_name").
3. Run all cells top to bottom.
4. Set the PC constant in PCA(n_components=...) to at least the number the variance cell reports.
5. Call plot_clusters(labels, "Name") with your cluster labels. Reference the example call as needed.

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
