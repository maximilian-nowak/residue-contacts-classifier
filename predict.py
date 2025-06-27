"""
Predictor for protein residue interactions.

This script takes a PDB file as input, extracts features, computes extra residue-level
contact features, and uses a pre-trained model to predict interaction types between residues.

Usage:
    python predict.py <pdb_file> [--output OUTPUT_DIR]

Arguments:
    pdb_file    Path to the input PDB file
    --output    Optional path to save prediction results (default: output_preds)
"""

import os
import sys
import json
import pickle
import argparse

from bioinfo.feature_engineering import compute_r_contact_features
from bioinfo.feature_extraction import extract_features
from bioinfo.predictor_model import InteractionTypePredictor

def parse_args():
    parser = argparse.ArgumentParser(
        prog='predict',
        description='Run prediction on a given PDB file.'
    )
    parser.add_argument('pdb_file', type=str, help='Path to the input PDB file')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Optional path to save prediction results')
    return parser.parse_args()

def validate_file(path):
    if not os.path.isfile(path):
        print(f"Error: File '{path}' does not exist.", file=sys.stderr)
        sys.exit(1)

def main():
    args = parse_args()
    validate_file(args.pdb_file)

    # load config
    with open("config/config.json") as f:
        config = json.load(f)

    if not args.output:
        args.output = config['output_dir']
        
    # feature extraction
    print(f"Extracting features from PDB file: {args.pdb_file}")
    df = extract_features(args.pdb_file)
    df.dropna(inplace=True)

    # compute contact features
    compute_r_contact_features(df, inplace=True)

    # select and order numerical columns for model input
    X = df.select_dtypes(include=['number'])
    X = X[['s_resi', 's_rsa', 's_a1', 's_a2', 's_a3', 's_a4', 's_a5',
           's_3di_state', 't_resi', 't_rsa', 't_a1', 't_a2', 't_a3', 't_a4',
           't_a5', 't_3di_state', 'ss_pair', 's_phi_sin', 's_phi_cos', 's_psi_sin',
           's_psi_cos', 't_phi_sin', 't_phi_cos', 't_psi_sin', 't_psi_cos',
           'seq_sep', 'seq_offset', 'delta_rsa', 's_3di_score', 't_3di_score']]

    # load model
    with open(config["model_path"], 'rb') as f:
        model = pickle.load(f)

    # make predictions
    y_preds, y_probas = model.predict(X)
    
    # output results
    df = df.assign(Interaction=y_preds, Score=y_probas)
    pdb_id = os.path.splitext(os.path.basename(args.pdb_file))[0]

    # check if output directory exists or create it
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        print(f"Created output directory: {args.output}")

    # save to file
    output_file = os.path.join(args.output, f"{pdb_id}_predictions.tsv")
    df.to_csv(output_file, sep="\t", index=False)
    
    print(df)
    print(f"Prediction results saved to: {output_file}")


if __name__ == '__main__':
    main()
