"""
Predictor for protein residue interactions.
This script takes a PDB file as input.
"""

import argparse
import os
import sys

import pandas as pd
import numpy as np
from bioinfo.feature_extraction import calc_features, calc_3di
from sklearn.preprocessing import StandardScaler
import pickle

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


def parse_args():
    parser = argparse.ArgumentParser(
        prog='predict',
        description='Run prediction on a given PDB file.'
    )
    parser.add_argument(
        'pdb_file',
        type=str,
        help='Path to the input PDB file'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='pred_output',
        help='Optional path to save prediction results'
    )
    return parser.parse_args()


def validate_file(path):
    if not os.path.isfile(path):
        print(f"Error: File '{path}' does not exist.", file=sys.stderr)
        sys.exit(1)

def main():
    args = parse_args()

    # Validate input
    validate_file(args.pdb_file)

    print(f"Extracting features from PDB file: {args.pdb_file}")
        
    # == Feature extraction ==

    # Step 1: calculate features
    df_features = calc_features(f'{args.pdb_file}')
    df_features.drop(['s_up', 's_down', 's_ss3', 't_up', 't_down', 't_ss3'], axis=1, inplace=True)
    df_3di = calc_3di(f'{args.pdb_file}')

    # Step 2: merge 3di features of source residue
    df_merged = df_features.merge(
        df_3di[['resi', '3di_state', '3di_letter']],
        how='left',
        left_on='s_resi',
        right_on='resi'
    )
    # drop foreign key after merging and add prefix
    df_merged.drop('resi', axis=1, inplace=True)
    df_merged.rename(columns={'3di_state' : 's_3di_state',
                            '3di_letter': 's_3di_letter'},
                    inplace=True)

    # Step 3: merge 3di features of target residue
    df_merged = df_merged.merge(
        df_3di[['resi', '3di_state', '3di_letter']],
        how='left',
        left_on='t_resi',
        right_on='resi'
    )
    # drop foreign key after merging and add prefix
    df_merged.drop('resi', axis=1, inplace=True)
    df = df_merged.rename(columns={'3di_state' : 't_3di_state',
                            '3di_letter': 't_3di_letter'})

    df = df.astype({
    's_a1':    'float64',
    's_a2':    'float64',
    's_a3':    'float64',
    's_a4':    'float64',
    's_a5':    'float64',
    't_a1':    'float64',
    't_a2':    'float64',
    't_a3':    'float64',
    't_a4':    'float64',
    't_a5':    'float64'
    })

    # == Preprocessing ==

    # Drop NaNs
    df.dropna(inplace=True)

    # calculate 3di score
    all_letters = pd.concat([df["s_3di_letter"], df["t_3di_letter"]])
    freq = all_letters.value_counts(normalize=True).sort_index()
    scores = freq.apply(lambda x: np.round(-np.log(x), 4))  # The rarer, the higher the score

    df["s_3di_score"] = df["s_3di_letter"].map(scores)
    df["t_3di_score"] = df["t_3di_letter"].map(scores)

    # Delete old columns (so that they are not used twice)
    df.drop(["s_3di_letter", "t_3di_letter"], axis=1, inplace=True)
    X = df.select_dtypes(include=['number'])

    # reestablish the original order
    X = X[['s_resi', 's_rsa', 's_phi', 's_psi', 's_a1', 's_a2', 's_a3', 's_a4',
        's_a5', 's_3di_state', 't_resi', 't_rsa', 't_phi', 't_psi', 't_a1',
        't_a2', 't_a3', 't_a4', 't_a5', 't_3di_state', 's_3di_score',
        't_3di_score']]

    # == Prediction ==

    # Load scaler
    with open('model/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        
    # Load pca
    with open('model/pca.pkl', 'rb') as f:
        pca = pickle.load(f)
        
    # Load classifier
    with open('model/clf.pkl', 'rb') as f:
        clf = pickle.load(f)

    n_pca_componennts = 10
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)

    # Concatenate original + PCA features
    X_scaled = np.hstack([X_scaled,  X_pca])
    y_preds = clf.predict(X_scaled)
    y_probas = np.round(clf.predict_proba(X_scaled).max(axis=1), 5)
    # print(list(zip(y_preds, y_probas)))

    df = df.assign(
        Interaction=y_preds,
        Score = y_probas
    )

    print(df)

    pdb_id = args.pdb_file.split('/')[-1].split('.')[0]
    os.makedirs(args.output, exist_ok=True)
    df.to_csv("{}/{}_predictions.tsv".format(args.output, pdb_id), sep="\t", index=False)
    
    print("Prediction finished.")
    
    
    # == Evaluate model ==

    # cm = confusion_matrix(y_test,y_pred) #, normalize='true')
    # plot = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
    # plot.plot(xticks_rotation="vertical")
    # print("\nClassification")
    # print(classification_report(y_test, y_pred))


if __name__ == '__main__':
    main()
