#!/usr/bin/env python3
"""Analysis script for knowledge base enrichment, extraction and dimensionality reduction.

This script loads a sample world population dataset, enriches it with additional
features (e.g., ISO codes, population change metrics and capital name length),
preprocesses the data, applies dimensionality‑reduction algorithms (PCA and
t‑SNE), and saves both the enriched dataset and resulting visualisations. It
also prints a concise summary of the transformations to standard output.

Usage:
    python analysis.py

Outputs:
    - enriched_data.csv: the dataset with new features added
    - pca_plot.png: 2D scatter plot of the PCA projection coloured by continent
    - tsne_plot.png: 2D scatter plot of the t‑SNE projection coloured by continent
    - isomap_plot.png: 2D scatter plot of the Isomap projection coloured by continent
    - correlation_matrix.png: Heatmap of feature correlations
"""

import pandas as pd
import numpy as np
import pycountry
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap
import matplotlib
# Use Agg backend to disable interactive output and avoid notebook logging hooks.
matplotlib.use('Agg')  # must be set before importing pyplot
import matplotlib.pyplot as plt
import seaborn as sns


def load_dataset(path: str) -> pd.DataFrame:
    """Load the world population sample CSV.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the raw dataset.
    """
    df = pd.read_csv(path)
    # Some numeric columns might contain missing values (empty strings), convert them
    numeric_cols = [
        '2022 Population', '2020 Population', '2015 Population', '2010 Population',
        '2000 Population', '1990 Population', '1980 Population', '1970 Population',
        'Area (km²)', 'Density (per km²)', 'Growth Rate', 'World Population Percentage'
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def enrich_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Add additional features to the dataset.

    The enrichment includes ISO alpha‑2 codes and numeric codes derived from
    pycountry, the length of each capital name, and population change metrics
    over different periods. Missing codes are filled with NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Original dataset.

    Returns
    -------
    pd.DataFrame
        Enriched dataset with new columns.
    """
    alpha2_list = []
    numeric_code_list = []
    official_name_list = []
    for code in df['CCA3']:
        try:
            c = pycountry.countries.get(alpha_3=code)
            alpha2_list.append(c.alpha_2)
            numeric_code_list.append(int(c.numeric))
            official_name_list.append(c.official_name if hasattr(c, 'official_name') else c.name)
        except Exception:
            alpha2_list.append(np.nan)
            numeric_code_list.append(np.nan)
            official_name_list.append(np.nan)

    df['ISO2'] = alpha2_list
    df['NumericCode'] = numeric_code_list
    df['OfficialName'] = official_name_list

    # Capital name length
    df['CapitalLength'] = df['Capital'].astype(str).str.len()

    # Population change features: compute differences
    df['Change_22_10'] = df['2022 Population'] - df['2010 Population']
    df['Change_22_00'] = df['2022 Population'] - df['2000 Population']
    df['Change_22_90'] = df['2022 Population'] - df['1990 Population']
    df['Change_22_80'] = df['2022 Population'] - df['1980 Population']
    df['Change_22_70'] = df['2022 Population'] - df['1970 Population']

    return df


def analyze_correlations(df: pd.DataFrame, filename: str = 'correlation_matrix.png') -> None:
    """Generate and save a correlation heatmap for numeric features.

    This satisfies the 'Data Extraction and Analysis' requirement by identifying
    statistical patterns between features.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    # Drop columns that are IDs or not useful for correlation
    cols_to_drop = ['Rank', 'NumericCode']
    numeric_df = numeric_df.drop(columns=[c for c in cols_to_drop if c in numeric_df.columns])
    
    plt.figure(figsize=(12, 10))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm', linewidths=0.5)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def prepare_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare numeric features for dimensionality reduction.

    This function selects numeric columns, fills missing values with the
    column mean, and standardises the features.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched dataset.

    Returns
    -------
    pd.DataFrame
        DataFrame of scaled numeric features.
    """
    # Select numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    num_df = df[numeric_cols].copy()
    # Fill missing values with column mean
    num_df = num_df.fillna(num_df.mean())
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(num_df)
    scaled_df = pd.DataFrame(scaled_array, columns=numeric_cols)
    return scaled_df


def apply_pca(data: pd.DataFrame, n_components: int = 2) -> np.ndarray:
    """Apply Principal Component Analysis to reduce dimensions.

    Parameters
    ----------
    data : pd.DataFrame
        Scaled numeric features.
    n_components : int
        Number of principal components to retain.

    Returns
    -------
    np.ndarray
        Array of shape (n_samples, n_components) with PCA projections.
    """
    pca = PCA(n_components=n_components, random_state=42)
    return pca.fit_transform(data)


def apply_tsne(data: pd.DataFrame, n_components: int = 2, perplexity: float = 5.0) -> np.ndarray:
    """Apply t‑SNE to the data.

    Given the small size of the sample dataset, a low perplexity value is
    appropriate to capture local structure without overfitting.

    Parameters
    ----------
    data : pd.DataFrame
        Scaled numeric features.
    n_components : int
        Number of dimensions to reduce to.
    perplexity : float
        t‑SNE perplexity parameter.

    Returns
    -------
    np.ndarray
        Array of shape (n_samples, n_components) with t‑SNE projections.
    """
    # Use default number of iterations; the scikit‑learn API may not support n_iter in this environment.
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    return tsne.fit_transform(data)


def apply_isomap(data: pd.DataFrame, n_components: int = 2, n_neighbors: int = 5) -> np.ndarray:
    """Apply Isomap (Isometric Mapping) to the data.

    Isomap is a non-linear dimensionality reduction method that extends MDS
    by incorporating geodesic distances.

    Parameters
    ----------
    data : pd.DataFrame
        Scaled numeric features.
    n_components : int
        Number of dimensions.
    n_neighbors : int
        Number of neighbors for the nearest neighbor graph.
    """
    iso = Isomap(n_components=n_components, n_neighbors=n_neighbors)
    return iso.fit_transform(data)


def plot_projection(points: np.ndarray, labels: pd.Series, title: str, filename: str) -> None:
    """Create and save a scatter plot of the projected data using matplotlib.

    This function avoids seaborn and the patched Matplotlib scatter that may attempt
    to communicate with the notebook backend. It uses pure matplotlib API to
    generate the plot and annotate colours by continent.

    Parameters
    ----------
    points : np.ndarray
        2D array of projected points.
    labels : pd.Series
        Categorical labels for colouring (e.g., continents).
    title : str
        Title of the plot.
    filename : str
        Path to the output image file.
    """
    # Assign a colour to each unique label
    unique_labels = sorted(labels.unique())
    palette = plt.cm.get_cmap('tab10', len(unique_labels))
    colour_map = {label: palette(i) for i, label in enumerate(unique_labels)}
    plt.figure(figsize=(8, 6))
    for label in unique_labels:
        idx = labels == label
        plt.scatter(points[idx, 0], points[idx, 1], label=label, color=colour_map[label], s=60, alpha=0.8)
    plt.title(title)
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.legend(title='Continent', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def main():
    # Load and enrich data
    df = load_dataset('world_population_sample.csv')
    enriched_df = enrich_dataset(df)
    # Save enriched data
    enriched_df.to_csv('enriched_data.csv', index=False)

    # Analyze correlations (Data Extraction & Analysis)
    analyze_correlations(enriched_df)

    # Prepare numeric features
    numeric_df = prepare_numeric_features(enriched_df)

    # Apply PCA (Baseline linear method)
    pca_points = apply_pca(numeric_df, n_components=2)
    plot_projection(pca_points, enriched_df['Continent'], 'PCA projection (2D)', 'pca_plot.png')

    # Apply t-SNE (Non-linear, probabilistic)
    tsne_points = apply_tsne(numeric_df, n_components=2, perplexity=5.0)
    plot_projection(tsne_points, enriched_df['Continent'], 't‑SNE projection (2D)', 'tsne_plot.png')

    # Apply Isomap (Non-linear, geometric/manifold)
    isomap_points = apply_isomap(numeric_df, n_components=2, n_neighbors=5)
    plot_projection(isomap_points, enriched_df['Continent'], 'Isomap projection (2D)', 'isomap_plot.png')

    # Print summary
    print('Enriched dataset saved to enriched_data.csv')
    print('Correlation matrix saved to correlation_matrix.png')
    print('PCA plot saved to pca_plot.png')
    print('t‑SNE plot saved to tsne_plot.png')
    print('Isomap plot saved to isomap_plot.png')


if __name__ == '__main__':
    main()