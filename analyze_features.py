"""
Script to analyze and identify significant features from the trained model.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config


def load_feature_importances(output_dir="results"):
    """Load feature importances from CSV."""
    filepath = os.path.join(output_dir, "feature_importances.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Feature importances file not found: {filepath}. Run 'train' mode first.")
    
    df = pd.read_csv(filepath)
    return df


def identify_significant_features(df, threshold_percentile=95, min_importance=0.001):
    """
    Identify significant features based on importance scores.
    
    Args:
        df: DataFrame with 'feature' and 'importance' columns
        threshold_percentile: Percentile threshold (e.g., 95 = top 5%)
        min_importance: Minimum absolute importance value
    
    Returns:
        DataFrame with significant features
    """
    # Calculate threshold
    threshold = np.percentile(df['importance'], threshold_percentile)
    
    # Filter significant features
    significant = df[
        (df['importance'] >= threshold) | (df['importance'] >= min_importance)
    ].copy()
    
    significant = significant.sort_values('importance', ascending=False)
    
    return significant, threshold


def categorize_features(feature_names):
    """Categorize features by type."""
    categories = {
        'Molecular': [],
        'ATC': [],
        'Difference': [],
        'Product': [],
        'Ratio': [],
        'Individual': [],
        'Other': []
    }
    
    for feat in feature_names:
        feat_lower = feat.lower()
        if any(x in feat_lower for x in ['mol_weight', 'logp', 'hbd', 'hba', 'rotatable', 'heavy', 'ring', 'fp_']):
            categories['Molecular'].append(feat)
        elif 'atc_' in feat_lower:
            categories['ATC'].append(feat)
        elif feat.startswith('diff_'):
            categories['Difference'].append(feat)
        elif feat.startswith('prod_'):
            categories['Product'].append(feat)
        elif feat.startswith('ratio_'):
            categories['Ratio'].append(feat)
        elif feat.startswith('drug1_') or feat.startswith('drug2_'):
            categories['Individual'].append(feat)
        else:
            categories['Other'].append(feat)
    
    return categories


def analyze_by_category(df, categories):
    """Analyze feature importance by category."""
    category_stats = []
    
    for category, features in categories.items():
        if features:
            cat_df = df[df['feature'].isin(features)]
            category_stats.append({
                'Category': category,
                'Count': len(cat_df),
                'Mean_Importance': cat_df['importance'].mean(),
                'Max_Importance': cat_df['importance'].max(),
                'Total_Importance': cat_df['importance'].sum(),
                'Top_Feature': cat_df.loc[cat_df['importance'].idxmax(), 'feature'] if len(cat_df) > 0 else None
            })
    
    return pd.DataFrame(category_stats).sort_values('Total_Importance', ascending=False)


def create_visualizations(df, significant_df, output_dir="results"):
    """Create visualization plots for feature analysis."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: Top 20 features
    plt.figure(figsize=(12, 8))
    top_20 = df.head(20)
    plt.barh(range(len(top_20)), top_20['importance'].values)
    plt.yticks(range(len(top_20)), top_20['feature'].values)
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Most Important Features')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_20_features.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir}/top_20_features.png")
    
    # Plot 2: Importance distribution
    plt.figure(figsize=(10, 6))
    plt.hist(df['importance'], bins=50, edgecolor='black')
    plt.axvline(df['importance'].quantile(0.95), color='r', linestyle='--', 
                label=f'95th percentile ({df["importance"].quantile(0.95):.6f})')
    plt.xlabel('Feature Importance')
    plt.ylabel('Frequency')
    plt.title('Distribution of Feature Importances')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'importance_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir}/importance_distribution.png")
    
    # Plot 3: Cumulative importance
    plt.figure(figsize=(10, 6))
    sorted_importance = np.sort(df['importance'])[::-1]
    cumulative = np.cumsum(sorted_importance)
    cumulative_pct = cumulative / cumulative[-1] * 100
    plt.plot(range(len(cumulative_pct)), cumulative_pct)
    plt.xlabel('Number of Features (sorted by importance)')
    plt.ylabel('Cumulative Importance (%)')
    plt.title('Cumulative Feature Importance')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cumulative_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir}/cumulative_importance.png")


def main():
    """Main analysis function."""
    print("=" * 60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)
    
    output_dir = "results"
    
    # Load feature importances
    print("\n1. Loading feature importances...")
    df = load_feature_importances(output_dir)
    print(f"   Total features: {len(df)}")
    print(f"   Mean importance: {df['importance'].mean():.6f}")
    print(f"   Max importance: {df['importance'].max():.6f}")
    
    # Identify significant features
    print("\n2. Identifying significant features...")
    significant_df, threshold = identify_significant_features(df, threshold_percentile=95)
    print(f"   Threshold (95th percentile): {threshold:.6f}")
    print(f"   Significant features: {len(significant_df)} ({len(significant_df)/len(df)*100:.1f}%)")
    
    # Show top features
    print("\n3. Top 20 Most Important Features:")
    print("-" * 60)
    top_20 = df.head(20)
    for idx, row in top_20.iterrows():
        print(f"   {row['feature']:40s} {row['importance']:.6f}")
    
    # Categorize features
    print("\n4. Feature Analysis by Category:")
    print("-" * 60)
    categories = categorize_features(df['feature'].tolist())
    category_stats = analyze_by_category(df, categories)
    print(category_stats.to_string(index=False))
    
    # Save significant features
    significant_path = os.path.join(output_dir, 'significant_features.csv')
    significant_df.to_csv(significant_path, index=False)
    print(f"\n5. Saved significant features to: {significant_path}")
    
    # Create visualizations
    print("\n6. Creating visualizations...")
    create_visualizations(df, significant_df, output_dir)
    
    # Summary statistics
    print("\n7. Summary Statistics:")
    print("-" * 60)
    print(f"   Total features analyzed: {len(df)}")
    print(f"   Significant features (top 5%): {len(significant_df)}")
    print(f"   Top 10 features account for: {df.head(10)['importance'].sum()/df['importance'].sum()*100:.1f}% of total importance")
    print(f"   Top 20 features account for: {df.head(20)['importance'].sum()/df['importance'].sum()*100:.1f}% of total importance")
    print(f"   Top 50 features account for: {df.head(50)['importance'].sum()/df['importance'].sum()*100:.1f}% of total importance")
    
    print("\n✅ ANALYSIS COMPLETE!")
    print(f"\nView results in: {output_dir}/")
    print("  - significant_features.csv: List of significant features")
    print("  - top_20_features.png: Bar chart of top features")
    print("  - importance_distribution.png: Histogram of importances")
    print("  - cumulative_importance.png: Cumulative importance plot")


if __name__ == "__main__":
    main()

