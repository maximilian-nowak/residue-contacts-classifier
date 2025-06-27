import os
import math
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.utils import resample

def balance_dataframe(df, label_column="Interaction", method="downsample", random_state=42, inplace=False):
    """
    Balance a DataFrame by class using upsampling or downsampling.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        label_column (str): Column name containing class labels.
        method (str): 'downsample' or 'upsample'. Determines the balancing strategy.
        random_state (int): Random seed for reproducibility.
        inplace (bool): If True, modify the input DataFrame in place. Otherwise, return a new one.

    Returns:
        pd.DataFrame: Balanced DataFrame (unless inplace=True).
    """
    if method not in {"downsample", "upsample"}:
        raise ValueError("Invalid method. Use 'downsample' or 'upsample'.")

    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' not found in DataFrame.")

    grouped = [group for _, group in df.groupby(label_column)]

    if method == "downsample":
        target_size = min(len(group) for group in grouped)
        balanced = [group.sample(n=target_size, random_state=random_state) for group in grouped]
    else:  # upsample
        target_size = max(len(group) for group in grouped)
        balanced = [
            resample(group, replace=True, n_samples=target_size, random_state=random_state)
            for group in grouped
        ]

    result_df = pd.concat(balanced).sample(frac=1, random_state=random_state).reset_index(drop=True)

    print(f"Classes balanced using '{method}':")
    print(result_df[label_column].value_counts())

    if inplace:
        df.drop(df.index, inplace=True)
        df[:] = result_df
        return None
    else:
        return result_df

def load_dataset(data_dir, selected_classes = None):
    """
    Loads and concatenates TSV feature files from a directory specified in the config.

    Parameters:
        data_dir (str): directory containing feature data files.

    Returns:
        pd.DataFrame: Concatenated DataFrame of all loaded feature files.

    Raises:
        FileNotFoundError: If the feature directory does not exist.
        ValueError: If no valid TSV files are found or loaded.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    dfs = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".tsv"):
            filepath = os.path.join(data_dir, filename)
            try:
                df_tmp = pd.read_csv(filepath, sep='\t')
                dfs.append(df_tmp)
            except Exception as e:
                print(f"Error reading {filename}: {e}")

    if not dfs:
        raise ValueError("No valid TSV files found in the specified directory.")

    df = pd.concat(dfs, ignore_index=True)
    return df


def plot_columns(df, col_list, title_prefix):
    """
    Plots histograms the extracted features.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        col_list (list): List of column names to plot.
        title_prefix (str): 's_' for source or 't_' for target columns.
    """
    num_cols = df.select_dtypes(include='number').columns
    n_cols = 4
    n_plots = len(col_list)

    n_rows = math.ceil((n_plots - 1 + 2) / n_cols)
    fig = plt.figure(figsize=(n_cols * 3, n_rows * 2))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig)

    for i, col in enumerate(col_list):
        if i == 0:
            ax = fig.add_subplot(gs[0, :2])
        else:
            row = (i + 1) // n_cols
            col_pos = (i + 1) % n_cols
            ax = fig.add_subplot(gs[row, col_pos])

        if col in num_cols:
            df[col].plot(kind='hist', bins=30, ax=ax)
        else:
            df[col].value_counts().plot(kind='bar', ax=ax)
            ax.tick_params(axis='x', labelrotation=0, labelsize=8)

        ax.set_title(col, fontsize=10)
        ax.set_ylabel('Count', fontsize=8)
        ax.set_xlabel('', fontsize=8)
        ax.tick_params(axis='y', labelsize=8)

    title = (
        'Histograms of source contact features' if title_prefix == 's_'
        else 'Histograms of target contact features'
    )

    plt.suptitle(title, fontsize=15)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
