import numpy as np
import pandas as pd
from collections import Counter
import time
import matplotlib.pyplot as plt

class KMeans:
    def __init__(self, k, max_iterations=500, distance_metric='euclidean', random_state=42):
        """
        K-Means clustering implementation
        
        Parameters:
        - k: number of clusters
        - max_iterations: maximum number of iterations
        - distance_metric: 'euclidean', 'cosine', or 'jaccard'
        """
        self.k = k
        self.max_iterations = max_iterations
        self.distance_metric = distance_metric
        self.centroids = None
        self.labels = None
        self.sse_history = []
        self.iterations = 0
        self.convergence_time = 0
    
    def euclidean_distance(self, x1, x2):
        """Calculate Euclidean distance"""
        return np.sqrt(np.sum((x1 - x2) ** 2, axis=-1))
    
    def cosine_distance(self, x1, x2):
        """Calculate 1 - Cosine similarity"""
        # Handle 2D array (multiple points) vs 1D array (single point)
        if x1.ndim == 1:
            x1 = x1.reshape(1, -1)
        if x2.ndim == 1:
            x2 = x2.reshape(1, -1)
        
        # Compute dot product
        dot_product = np.dot(x1, x2.T)
        
        # Compute norms
        norm_x1 = np.linalg.norm(x1, axis=1).reshape(-1, 1)
        norm_x2 = np.linalg.norm(x2, axis=1).reshape(1, -1)
        
        # Avoid division by zero
        norm_product = norm_x1 * norm_x2
        norm_product[norm_product == 0] = 1e-10
        
        # Cosine similarity
        cosine_sim = dot_product / norm_product
        
        # Return 1 - cosine similarity (distance)
        return 1 - cosine_sim.squeeze()
    
    def jaccard_distance(self, x1, x2):
        """Calculate 1 - Generalized Jaccard similarity"""
        if x1.ndim == 1:
            x1 = x1.reshape(1, -1)
        if x2.ndim == 1:
            x2 = x2.reshape(1, -1)
        
        # Generalized Jaccard: sum(min) / sum(max)
        min_sum = np.sum(np.minimum(x1[:, np.newaxis, :], x2[np.newaxis, :, :]), axis=2)
        max_sum = np.sum(np.maximum(x1[:, np.newaxis, :], x2[np.newaxis, :, :]), axis=2)
        
        # Avoid division by zero
        max_sum[max_sum == 0] = 1e-10
        
        jaccard_sim = min_sum / max_sum
        return 1 - jaccard_sim.squeeze()
    
    def compute_distance(self, x1, x2):
        """Compute distance based on selected metric"""
        if self.distance_metric == 'euclidean':
            return self.euclidean_distance(x1, x2)
        elif self.distance_metric == 'cosine':
            return self.cosine_distance(x1, x2)
        elif self.distance_metric == 'jaccard':
            return self.jaccard_distance(x1, x2)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
    
    def initialize_centroids(self, X):
        """Randomly initialize centroids"""
        np.random.seed(42)  # For reproducibility
        random_indices = np.random.choice(X.shape[0], self.k, replace=False)
        return X[random_indices]
    
    def assign_clusters(self, X):
        """Assign each data point to nearest centroid"""
        distances = np.zeros((X.shape[0], self.k))
        
        for i, centroid in enumerate(self.centroids):
            distances[:, i] = self.compute_distance(X, centroid)
        
        return np.argmin(distances, axis=1)
    
    def update_centroids(self, X, labels):
        """Update centroids as mean of assigned points"""
        new_centroids = np.zeros((self.k, X.shape[1]))
        
        for i in range(self.k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                new_centroids[i] = cluster_points.mean(axis=0)
            else:
                # If cluster is empty, reinitialize randomly
                new_centroids[i] = X[np.random.choice(X.shape[0])]
        
        return new_centroids
    
    def compute_sse(self, X, labels):
        """Compute Sum of Squared Errors"""
        sse = 0
        for i in range(self.k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                if self.distance_metric == 'euclidean':
                    sse += np.sum((cluster_points - self.centroids[i]) ** 2)
                else:
                    # For other metrics, use squared distance
                    distances = self.compute_distance(cluster_points, self.centroids[i])
                    sse += np.sum(distances ** 2)
        return sse
    
    def fit(self, X):
        """Fit K-Means to data"""
        start_time = time.time()
        
        # Initialize centroids
        self.centroids = self.initialize_centroids(X)
        self.sse_history = []
        
        for iteration in range(self.max_iterations):
            # Store old centroids
            old_centroids = self.centroids.copy()
            
            # Assign clusters
            self.labels = self.assign_clusters(X)
            
            # Update centroids
            self.centroids = self.update_centroids(X, self.labels)
            
            # Compute SSE
            sse = self.compute_sse(X, self.labels)
            self.sse_history.append(sse)
            
            # Check stopping criteria
            # # 1. No change in centroid position
            # centroid_shift = np.sum(np.abs(self.centroids - old_centroids))
            # if centroid_shift < 1e-6:
            #     self.iterations = iteration + 1
            #     break
            
            # # 2. SSE increases
            # if len(self.sse_history) > 1 and self.sse_history[-1] > self.sse_history[-2]:
            #     self.iterations = iteration + 1
            #     break
            
            # 3. Maximum iterations reached
            if iteration == self.max_iterations - 1:
                self.iterations = iteration + 1
        
        self.convergence_time = time.time() - start_time
        return self
    
    def predict_labels(self, y_true):
        """Label clusters using majority vote"""
        cluster_labels = {}
        
        for i in range(self.k):
            cluster_points = y_true[self.labels == i]
            if len(cluster_points) > 0:
                # Get most common label
                most_common = Counter(cluster_points).most_common(1)[0][0]
                cluster_labels[i] = most_common
            else:
                cluster_labels[i] = -1  # Empty cluster
        
        # Map cluster assignments to predicted labels
        predicted_labels = np.array([cluster_labels[label] for label in self.labels])
        return predicted_labels
    
    def compute_accuracy(self, y_true):
        """Compute clustering accuracy using majority vote"""
        predicted_labels = self.predict_labels(y_true)
        accuracy = np.mean(predicted_labels == y_true)
        return accuracy


def load_data(filepath=None, features_file=None, labels_file=None):
    """
    Load the dataset from either a single file or separate files
    
    Option 1: Single file with features and labels together
        load_data('kmeans_data.csv')
    
    Option 2: Separate files for features and labels
        load_data(features_file='features.csv', labels_file='labels.csv')
    """
    if filepath is not None:
        # Single file: last column is label, rest are features
        data = pd.read_csv(filepath)
        X = data.iloc[:, :-1].values
        y = data.iloc[:, -1].values
    
    elif features_file is not None and labels_file is not None:
        # Separate files
        X = pd.read_csv(features_file).values
        y = pd.read_csv(labels_file).values.flatten()  # Flatten in case it's 2D
    
    else:
        raise ValueError("Provide either 'filepath' or both 'features_file' and 'labels_file'")
    
    return X, y


def run_kmeans_analysis(X, y):
    """Run K-Means with different distance metrics"""
    k = len(np.unique(y))  # Number of classes
    metrics = ['euclidean', 'cosine', 'jaccard']
    results = {}
    
    print(f"Running K-Means with K={k}\n")
    print("="*60)
    
    for metric in metrics:
        print(f"\n{metric.upper()} Distance Metric:")
        print("-"*60)
        
        # Initialize and fit K-Means
        kmeans = KMeans(k=k, max_iterations=500, distance_metric=metric, random_state=42)
        kmeans.fit(X)
        
        # Compute metrics
        final_sse = kmeans.sse_history[-1]
        accuracy = kmeans.compute_accuracy(y)
        iterations = kmeans.iterations
        conv_time = kmeans.convergence_time
        
        results[metric] = {
            'model': kmeans,
            'sse': final_sse,
            'accuracy': accuracy,
            'iterations': iterations,
            'time': conv_time,
            'sse_history': kmeans.sse_history
        }
        
        print(f"Final SSE: {final_sse:.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Iterations to converge: {iterations}")
        print(f"Convergence time: {conv_time:.4f} seconds")
    
    return results
def main():
    # Load data - Choose ONE of these options:
    
    # Option 1: Single file with features and labels together
    # X, y = load_data('kmeans_data.csv')
    
    # Option 2: Separate files for features and labels
    X, y = load_data(features_file='kmeans_data/data.csv', labels_file='kmeans_data/label.csv')
    
    # Run analysis
    results = run_kmeans_analysis(X, y)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    print("\nQ1: SSE Comparison")
    for metric in ['euclidean', 'cosine', 'jaccard']:
        print(f"  {metric.capitalize()}: {results[metric]['sse']:.4f}")
    
    print("\nQ2: Accuracy Comparison")
    for metric in ['euclidean', 'cosine', 'jaccard']:
        print(f"  {metric.capitalize()}: {results[metric]['accuracy']:.4f}")
    
    print("\nQ3: Iterations and Time to Converge")
    for metric in ['euclidean', 'cosine', 'jaccard']:
        print(f"  {metric.capitalize()}: {results[metric]['iterations']} iterations, {results[metric]['time']:.4f}s")
if __name__ == "__main__":
    main()