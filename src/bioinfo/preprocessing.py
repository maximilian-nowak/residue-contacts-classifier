import pandas as pd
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
