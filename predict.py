"""
Predictor for protein residue interactions.
This script takes a PDB file as input.
"""

import argparse
import os
import sys
import json

import pandas as pd
import numpy as np
from bioinfo.feature_extraction import calc_features, calc_3di, compute_r_contact_features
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
        default='output_preds',
        help='Optional path to save prediction results'
    )
    return parser.parse_args()


def validate_file(path):
    if not os.path.isfile(path):
        print(f"Error: File '{path}' does not exist.", file=sys.stderr)
        sys.exit(1)

def main():
    # validate input
    args = parse_args()
    validate_file(args.pdb_file)

    # load config
    with open("config/config.json") as f:
        config = json.load(f)
        
    # == Feature extraction ==
    
    print(f"Extracting features from PDB file: {args.pdb_file}")

    # step 1: calculate features
    df_features = calc_features(f'{args.pdb_file}')
    df_features.drop(['s_up', 's_down', 's_ss3', 't_up', 't_down', 't_ss3'], axis=1, inplace=True)
    df_3di = calc_3di(f'{args.pdb_file}')

    # step 2: merge 3di features of source residue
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

    # step 3: merge 3di features of target residue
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

    # recode dtypes
    df = df.astype({
        's_a1': 'float64', 's_a2': 'float64', 's_a3': 'float64', 's_a4': 'float64', 's_a5': 'float64',
        't_a1': 'float64', 't_a2': 'float64', 't_a3': 'float64', 't_a4': 'float64', 't_a5': 'float64'
    })

    # == Preprocessing ==

    # drop NaNs
    df.dropna(inplace=True)
    
    # compute additional residue contact features
    compute_r_contact_features(df, inplace=True)
    
    X = df.select_dtypes(include=['number'])
    # reestablish the original column order
    X = X[['s_resi', 's_rsa', 's_a1', 's_a2', 's_a3', 's_a4', 's_a5',
        's_3di_state', 't_resi', 't_rsa', 't_a1', 't_a2', 't_a3', 't_a4',
        't_a5', 't_3di_state', 'ss_pair', 's_phi_sin', 's_phi_cos', 's_psi_sin',
        's_psi_cos', 't_phi_sin', 't_phi_cos', 't_psi_sin', 't_psi_cos',
        'seq_sep', 'delta_rsa', 's_3di_score', 't_3di_score']]


    # == Prediction ==

    # load scaler
    with open(config["models_dir"] + '/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        
    # load pca
    with open(config["models_dir"] + '/pca.pkl', 'rb') as f:
        pca = pickle.load(f)
        
    # load classifier
    with open(config["models_dir"] + '/clf.pkl', 'rb') as f:
        clf = pickle.load(f)

    n_pca_componennts = 10
    print(f" PCA active with {n_pca_componennts} Components.")
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)

    # concatenate original + pca features
    X_scaled = np.hstack([X_scaled,  X_pca])
    y_preds = clf.predict(X_scaled)
    y_probas = clf.predict_proba(X_scaled).max(axis=1)

    # prepare output and write to file
    df = df.assign(Interaction=y_preds, Score = y_probas)
    pdb_id = args.pdb_file.split('/')[-1].split('.')[0]
    output_file = "{}/{}_predictions.tsv".format(args.output, pdb_id)
    
    os.makedirs(args.output, exist_ok=True)
    df.to_csv(output_file, sep="\t", index=False)
    print(df)
    
    print("Prediction finished.")
    print(f"File saved to '{"{}/{}_predictions.tsv".format(args.output, pdb_id)}'")


if __name__ == '__main__':
    main()
