import os
import numpy as np
import matplotlib.pyplot as plt
from surprise import SVD, KNNBasic, Dataset, Reader
from surprise.model_selection import cross_validate

# path to dataset file
file_path = os.path.expanduser("ratings_small.csv")

# As we're loading a custom dataset, we need to define a reader
reader = Reader(line_format="user item rating timestamp", sep=",", skip_lines=1)

data = Dataset.load_from_file(file_path, reader=reader)

# Define the algorithms
algorithms = {
    'PMF (SVD)': SVD(biased=False),  # PMF is unbiased SVD
    'User-based CF': KNNBasic(sim_options={'user_based': True}),
    'Item-based CF': KNNBasic(sim_options={'user_based': False})
}

# Store results
results = {}

print("Running 5-Fold Cross-Validation...\n")
print("=" * 60)

# Perform cross-validation for each algorithm
for name, algorithm in algorithms.items():
    print(f"\n{name}:")
    print("-" * 60)
    
    # Run 5-fold cross-validation
    cv_results = cross_validate(
        algorithm, 
        data, 
        measures=['MAE', 'RMSE'], 
        cv=5, 
        verbose=True
    )
    
    # Calculate averages
    avg_mae = np.mean(cv_results['test_mae'])
    avg_rmse = np.mean(cv_results['test_rmse'])
    
    # Store results
    results[name] = {
        'MAE': avg_mae,
        'RMSE': avg_rmse,
        'MAE_std': np.std(cv_results['test_mae']),
        'RMSE_std': np.std(cv_results['test_rmse'])
    }
    
    print(f"\nAverage MAE:  {avg_mae:.4f} (±{np.std(cv_results['test_mae']):.4f})")
    print(f"Average RMSE: {avg_rmse:.4f} (±{np.std(cv_results['test_rmse']):.4f})")

# Print summary comparison
print("\n" + "=" * 60)
print("SUMMARY COMPARISON")
print("=" * 60)
print(f"{'Algorithm':<20} {'Avg MAE':<12} {'Avg RMSE':<12}")
print("-" * 60)

for name, metrics in results.items():
    print(f"{name:<20} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f}")

print("=" * 60)

# Find best algorithm for each metric
best_mae = min(results.items(), key=lambda x: x[1]['MAE'])
best_rmse = min(results.items(), key=lambda x: x[1]['RMSE'])
print(f"\nBest MAE:  {best_mae[0]} ({best_mae[1]['MAE']:.4f})")
print(f"Best RMSE: {best_rmse[0]} ({best_rmse[1]['RMSE']:.4f})")

# ============================================================================
# QUESTION 1: Impact of similarity metrics on User-based CF
# ============================================================================
print("\n" + "=" * 80)
print("QUESTION 1: Impact of Similarity Metrics on User-based Collaborative Filtering")
print("=" * 80)

similarity_metrics = ['cosine', 'msd', 'pearson']
user_cf_results = {}

for sim in similarity_metrics:
    print(f"\nTesting User-based CF with {sim.upper()} similarity:")
    print("-" * 80)
    
    algo = KNNBasic(sim_options={'user_based': True, 'name': sim})
    cv_results = cross_validate(algo, data, measures=['MAE', 'RMSE'], cv=5, verbose=True)
    
    user_cf_results[sim] = {
        'MAE': np.mean(cv_results['test_mae']),
        'RMSE': np.mean(cv_results['test_rmse']),
        'MAE_std': np.std(cv_results['test_mae']),
        'RMSE_std': np.std(cv_results['test_rmse'])
    }
    
    print(f"Average MAE:  {user_cf_results[sim]['MAE']:.4f} (±{user_cf_results[sim]['MAE_std']:.4f})")
    print(f"Average RMSE: {user_cf_results[sim]['RMSE']:.4f} (±{user_cf_results[sim]['RMSE_std']:.4f})")

print("\n" + "-" * 80)
print("User-based CF Similarity Comparison:")
print("-" * 80)
print(f"{'Similarity':<15} {'Avg MAE':<12} {'Avg RMSE':<12}")
print("-" * 80)
for sim, metrics in user_cf_results.items():
    print(f"{sim.upper():<15} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f}")

best_sim_mae = min(user_cf_results.items(), key=lambda x: x[1]['MAE'])
best_sim_rmse = min(user_cf_results.items(), key=lambda x: x[1]['RMSE'])
print(f"\nBest similarity for MAE:  {best_sim_mae[0].upper()} ({best_sim_mae[1]['MAE']:.4f})")
print(f"Best similarity for RMSE: {best_sim_rmse[0].upper()} ({best_sim_rmse[1]['RMSE']:.4f})")

# ============================================================================
# QUESTION 2: Impact of number of neighbors (k) on CF performance
# ============================================================================
print("\n" + "=" * 80)
print("QUESTION 2: Impact of Number of Neighbors on Collaborative Filtering")
print("=" * 80)

k_values = [5, 10, 20, 30, 40, 50]
user_k_results = {}
item_k_results = {}

print("\nUser-based CF with varying k:")
print("-" * 80)
for k in k_values:
    print(f"\nK = {k}:")
    algo = KNNBasic(k=k, sim_options={'user_based': True})
    cv_results = cross_validate(algo, data, measures=['MAE', 'RMSE'], cv=5, verbose=False)
    
    user_k_results[k] = {
        'MAE': np.mean(cv_results['test_mae']),
        'RMSE': np.mean(cv_results['test_rmse'])
    }
    print(f"  MAE: {user_k_results[k]['MAE']:.4f}, RMSE: {user_k_results[k]['RMSE']:.4f}")

print("\n" + "-" * 80)
print("\nItem-based CF with varying k:")
print("-" * 80)
for k in k_values:
    print(f"\nK = {k}:")
    algo = KNNBasic(k=k, sim_options={'user_based': False})
    cv_results = cross_validate(algo, data, measures=['MAE', 'RMSE'], cv=5, verbose=False)
    
    item_k_results[k] = {
        'MAE': np.mean(cv_results['test_mae']),
        'RMSE': np.mean(cv_results['test_rmse'])
    }
    print(f"  MAE: {item_k_results[k]['MAE']:.4f}, RMSE: {item_k_results[k]['RMSE']:.4f}")

# Plot results
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# MAE plot
axes[0].plot(k_values, [user_k_results[k]['MAE'] for k in k_values], 
             marker='o', label='User-based CF', linewidth=2)
axes[0].plot(k_values, [item_k_results[k]['MAE'] for k in k_values], 
             marker='s', label='Item-based CF', linewidth=2)
axes[0].set_xlabel('Number of Neighbors (k)', fontsize=12)
axes[0].set_ylabel('MAE', fontsize=12)
axes[0].set_title('Impact of k on MAE', fontsize=14)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# RMSE plot
axes[1].plot(k_values, [user_k_results[k]['RMSE'] for k in k_values], 
             marker='o', label='User-based CF', linewidth=2)
axes[1].plot(k_values, [item_k_results[k]['RMSE'] for k in k_values], 
             marker='s', label='Item-based CF', linewidth=2)
axes[1].set_xlabel('Number of Neighbors (k)', fontsize=12)
axes[1].set_ylabel('RMSE', fontsize=12)
axes[1].set_title('Impact of k on RMSE', fontsize=14)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('k_neighbors_impact.png', dpi=300, bbox_inches='tight')
print("\n✓ Plot saved as 'k_neighbors_impact.png'")

# ============================================================================
# QUESTION 3: Find best K for User/Item-based CF in terms of RMSE
# ============================================================================
print("\n" + "=" * 80)
print("QUESTION 3: Best Number of Neighbors (k) for RMSE")
print("=" * 80)

best_k_user = min(user_k_results.items(), key=lambda x: x[1]['RMSE'])
best_k_item = min(item_k_results.items(), key=lambda x: x[1]['RMSE'])

print(f"\nUser-based CF:")
print(f"  Best k: {best_k_user[0]}")
print(f"  RMSE: {best_k_user[1]['RMSE']:.4f}")

print(f"\nItem-based CF:")
print(f"  Best k: {best_k_item[0]}")
print(f"  RMSE: {best_k_item[1]['RMSE']:.4f}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)