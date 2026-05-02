import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Loading data...")
    df = pd.read_csv('single_genre_artists.csv')
    
    # Select features
    features = ['danceability', 'energy', 'loudness', 'speechiness', 
                'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms']
    
    X = df[features].copy()
    
    print("Preprocessing data...")
    # Handle missing values if any
    X = X.fillna(X.mean())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Data shape:", X_scaled.shape)
    
    # 1. K-Means
    print("Applying K-Means...")
    # Let's determine optimal K using a sample to speed things up
    sample_size = min(10000, len(X_scaled))
    np.random.seed(42)
    indices = np.random.choice(len(X_scaled), sample_size, replace=False)
    X_sample = X_scaled[indices]
    
    best_k = 5
    best_score = -1
    inertias = []
    
    print("Evaluating K-Means (using sample for silhouette)...")
    for k in range(2, 11):
        kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_temp.fit(X_scaled) # fit on all
        inertias.append(kmeans_temp.inertia_)
        
        # Silhouette is O(N^2), so evaluate on sample
        labels_sample = kmeans_temp.predict(X_sample)
        score = silhouette_score(X_sample, labels_sample)
        if score > best_score:
            best_score = score
            best_k = k
    
    print(f"Optimal K found: {best_k} (Silhouette Score: {best_score:.4f})")
    
    # Plot Elbow Method
    plt.figure(figsize=(8, 5))
    plt.plot(range(2, 11), inertias, marker='o')
    plt.title('Elbow Method For Optimal K')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Inertia (WCSS)')
    plt.savefig('kmeans_elbow.png')
    plt.close()
    
    # Final K-Means
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_scaled)
    df['kmeans_cluster'] = kmeans_labels
    
    kmeans_silhouette = silhouette_score(X_sample, kmeans.predict(X_sample))
    kmeans_db = davies_bouldin_score(X_scaled, kmeans_labels)
    
    print(f"K-Means - Silhouette: {kmeans_silhouette:.4f}, Davies-Bouldin: {kmeans_db:.4f}")
    
    # 2. DBSCAN
    print("Applying DBSCAN on a sample...")
    # DBSCAN is O(N^2) memory and time, so we apply on sample
    dbscan = DBSCAN(eps=0.5, min_samples=10)
    dbscan_labels_sample = dbscan.fit_predict(X_sample)
    
    n_clusters_dbscan = len(set(dbscan_labels_sample)) - (1 if -1 in dbscan_labels_sample else 0)
    
    if n_clusters_dbscan > 1:
        # evaluate only on non-noise points for silhouette
        mask = dbscan_labels_sample != -1
        if sum(mask) > 1 and len(set(dbscan_labels_sample[mask])) > 1:
            db_silhouette = silhouette_score(X_sample[mask], dbscan_labels_sample[mask])
            print(f"DBSCAN found {n_clusters_dbscan} clusters (Silhouette: {db_silhouette:.4f}). Noise points: {sum(~mask)}")
        else:
             print(f"DBSCAN found {n_clusters_dbscan} clusters but not enough non-noise points to calculate silhouette.")
    else:
        print(f"DBSCAN found {n_clusters_dbscan} clusters (excluding noise).")
    
    # 3. Agglomerative Clustering
    print(f"Applying Agglomerative Clustering (k={best_k}) on a sample...")
    agg = AgglomerativeClustering(n_clusters=best_k)
    agg_labels_sample = agg.fit_predict(X_sample)
    agg_silhouette = silhouette_score(X_sample, agg_labels_sample)
    print(f"Agglomerative Clustering Silhouette: {agg_silhouette:.4f}")
    
    # 4. Dimensionality Reduction (PCA) for visualization
    print("Performing PCA for visualization...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    df['pca1'] = X_pca[:, 0]
    df['pca2'] = X_pca[:, 1]
    
    # Plot K-Means Clusters
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x='pca1', y='pca2', hue='kmeans_cluster', data=df, palette='viridis', s=10, alpha=0.5)
    plt.title(f'K-Means Clusters (K={best_k}) visualized with PCA')
    plt.savefig('kmeans_clusters_pca.png')
    plt.close()
    
    # 5. Interpretation
    print("Interpreting K-Means clusters...")
    cluster_means = df.groupby('kmeans_cluster')[features].mean()
    cluster_means.to_csv('cluster_interpretation.csv')
    print("\nCluster Means:")
    print(cluster_means)
    
    # 6. Export results
    print("Exporting clustered data...")
    df.drop(columns=['pca1', 'pca2'], inplace=True) # remove pca columns to keep it clean, or keep them if desired
    df.to_csv('clustered_songs.csv', index=False)
    print("Done! Artifacts saved: kmeans_elbow.png, kmeans_clusters_pca.png, cluster_interpretation.csv, clustered_songs.csv")

if __name__ == '__main__':
    main()
