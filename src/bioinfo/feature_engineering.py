import pandas as pd
import numpy as np

def compute_r_contact_features(df: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """
    Given a DataFrame this method adds
        - binary flag for matching helix-helix or sheets-sheets bonds
    """
    if not inplace: df = df.copy()
    
    # compute flag for secondary structure pair
    ss_map = {'loop': 0, 'sheet': 1, 'helix': 1}
    def ss_class(ss8: str) -> int:
        if ss8 in {'H', 'G', 'I'}: return ss_map['helix']
        if ss8 in {'E', 'B'}: return ss_map['sheet']
        return ss_map['loop']
    
    df['_s_class'] = df['s_ss8'].map(ss_class)
    df['_t_class'] = df['t_ss8'].map(ss_class)
    df['ss_pair'] = (df['_s_class'] == df['_t_class']) * df['_s_class']
    
    # deconstruct angles into 2d sine and cosine parts
    for aa in ['s','t']:
        for angle in ['phi','psi']:
            col = f"{aa}_{angle}"
            df[f"{col}_sin"] = np.sin(df[col])
            df[f"{col}_cos"] = np.cos(df[col])

    # compute sequence separation and offset
    df['seq_sep'] = (df['s_resi'].astype(int) - df['t_resi'].astype(int)).abs()
    df['seq_offset'] = df['t_resi'] - df['s_resi']
    
    # delta rsa
    df['delta_rsa'] = (df['s_rsa'] - df['t_rsa']).astype(float)
    
    # compute 3di score
    all_letters = pd.concat([df["s_3di_letter"], df["t_3di_letter"]])
    freq = all_letters.value_counts(normalize=True).sort_index()
    scores = freq.apply(lambda x: -np.log(x))  # give more importance to rare letters

    df["s_3di_score"] = df["s_3di_letter"].map(scores)
    df["t_3di_score"] = df["t_3di_letter"].map(scores)

    # clean up
    df.drop(['_s_class', '_t_class'], axis=1, inplace=True)
    df.drop(["s_phi", "s_psi", "t_phi", "t_psi"], axis=1, inplace=True)
    df.drop(["s_3di_letter", "t_3di_letter"], axis=1, inplace=True)
    
    if not inplace: return df