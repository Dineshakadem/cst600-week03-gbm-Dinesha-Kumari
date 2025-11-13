import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

def run_eda(save_path="figures/"):
    data = load_breast_cancer(as_frame=True)
    df = data.frame

    # Save raw data
    raw_path = "data/raw/breast_cancer_raw.csv"
    df.to_csv(raw_path, index=False)
    print(f"Raw dataset saved to {raw_path}")

    print("\nData Overview:")
    print(df.info())
    print("\nBasic Statistics:")
    print(df.describe())
    print("\nClass Distribution:")
    print(df['target'].value_counts())

    # Histogram for a few numeric features
    features_to_plot = ['mean radius', 'mean texture', 'mean area']
    df[features_to_plot].hist(bins=20, figsize=(10, 6))
    plt.suptitle("Distributions of Selected Features")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "feature_histograms.png"))
    plt.show()

    # Correlation heatmap
    corr = df[features_to_plot + ['target']].corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap (Selected Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "correlation_heatmap.png"))
    plt.show()
