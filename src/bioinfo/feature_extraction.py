
from Bio.PDB import DSSP, HSExposureCB, PPBuilder, is_aa, NeighborSearch
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.SeqUtils import seq1

import pandas as pd
from pathlib import Path
import json
import logging

import numpy as np
import logging
import pandas as pd

import torch
from Bio.SeqUtils import seq1

from Bio.PDB import FastMMCIFParser, is_aa
from . import foldseek_extract_pdb_features



def calc_features(pdb_file, conf_file=None, out_dir='output_features'):    
    """
    Calculate inter-residue contacts and feature annotations from a PDB/mmCIF file,
    then save the results as a TSV.

    Parameters
    ----------
    pdb_file : str
        Path to the input PDB or mmCIF file to process.
    conf_file : str, optional
        Path to the configuration and parameters JSON file.
        If None, defaults to `configuration.json` located alongside this module.
    out_dir : str, optional
        Directory where the output TSV will be written.
        Defaults to 'output_features'.

    Returns
    ---------
    df : Dataframe
        Pandas dataframe including including all inter residue contacts.

    Raises
    ------
    ValueError
        If no valid amino-acid residues or no inter-residue contacts are found.
    Exception
        Propagates any underlying parsing or DSSP errors.
    """
    
    # Set the logger
    logFormatter = logging.Formatter("%(asctime)s [%(levelname)-5.5s] %(message)s")
    rootLogger = logging.getLogger()
    rootLogger.setLevel(logging.INFO)

    consoleHandler = logging.StreamHandler()
    consoleHandler.setFormatter(logFormatter)
    rootLogger.addHandler(consoleHandler)
    # fileHandler = logging.FileHandler("{}/info.log".format(args.out_dir))
    # fileHandler.setFormatter(logFormatter)
    # rootLogger.addHandler(fileHandler)

    # Load the config file
    # If not provided, set the path to "configuration.json", which is in the same folder of this Python file
    src_dir = "."#str(PurePath(os.path.realpath(__file__)).parent)
    config_file = "classification_ring/configuration.json" if conf_file is None else conf_file
    with open(config_file) as f:
        config = json.load(f)

    # Fix configuration paths (identified by the '_file' or '_dir' suffix in the field name)
    # If paths are relative it expects they refer to the absolute position of this file
    for k in config:
        if ('_file' in k or '_dir' in k) and k[0] != '/':
            config[k] = src_dir + '/' + config[k]

    # Start
    pdb_id = Path(pdb_file).stem
    logging.info("{} processing".format(pdb_id))

    # Ramachandran regions
    regions_matrix = []
    with open(config["rama_file"]) as f:
        for line in f:
            if line:
                regions_matrix.append([int(ele) for ele in line.strip().split()])

    # Atchely scales
    atchley_scale = {}
    with open(config["atchley_file"]) as f:
        next(f)
        for line in f:
            line = line.strip().split("\t")
            atchley_scale[line[0]] = line[1:]

    # Parse the structure
    structure = MMCIFParser(QUIET=True).get_structure(pdb_id, pdb_file)

    # Get valid residues
    residues = [residue for residue in structure[0].get_residues() if is_aa(residue) and residue.id[0] == ' ']
    if not residues:
        logging.warning("{} no valid residues error  (skipping prediction)".format(pdb_id))
        raise ValueError("no valid residues")

    # Calculate DSSP
    dssp = {}
    try:
        dssp = dict(DSSP(structure[0], pdb_file, dssp=config["dssp_file"]))
    except Exception:
        logging.warning("{} DSSP error".format(pdb_id))
        raise

    # Calculate Half Sphere Exposure
    hse = {}
    try:
        hse = dict(HSExposureCB(structure[0]))
    except Exception:
        logging.warning("{} HSE error".format(pdb_id))

    # Calculate ramachandran values
    rama_dict = {}  # {(chain_id, residue_id): [phi, psi, ss_class], ...}
    ppb = PPBuilder()
    for chain in structure[0]:
        for pp in ppb.build_peptides(chain):
            phi_psi = pp.get_phi_psi_list()  # [(phi_residue_1, psi_residue_1), ...]
            for i, residue in enumerate(pp):
                phi, psi = phi_psi[i]
                ss_class = None
                if phi is not None and psi is not None:
                    for x, y, width, height, ss_c, color in config["rama_ss_ranges"]:
                        if x <= phi < x + width and y <= psi < y + height:
                            ss_class = ss_c
                            break
                rama_dict[(chain.id, residue.id)] = [phi, psi, ss_class]

    # Generate contacts and add features
    data = []
    ns = NeighborSearch([atom for residue in residues for atom in residue])
    for residue_1, residue_2 in ns.search_all(config["distance_threshold"], level="R"):
        index_1 = residues.index(residue_1)
        index_2 = residues.index(residue_2)

        if abs(index_1 - index_2) >= config["sequence_separation"]:

            aa_1 = seq1(residue_1.get_resname())
            aa_2 = seq1(residue_2.get_resname())
            chain_1 = residue_1.get_parent().id
            chain_2 = residue_2.get_parent().id

            data.append((pdb_id,
                    chain_1,
                    *residue_1.id[1:],
                    aa_1,
                    *dssp.get((chain_1, residue_1.id), [None, None, None, None])[2:4],
                    *hse.get((chain_1, residue_1.id), [None, None])[:2],
                    *rama_dict.get((chain_1, residue_1.id), [None, None, None]),
                    *atchley_scale[aa_1],
                    chain_2,
                    *residue_2.id[1:],
                    aa_2,
                    *dssp.get((chain_2, residue_2.id), [None, None, None, None])[2:4],
                    *hse.get((chain_2, residue_2.id), [None, None])[:2],
                    *rama_dict.get((chain_2, residue_2.id), [None, None, None]),
                    *atchley_scale[aa_2]))

    if not data:
        logging.warning("{} no contacts error (skipping prediction)".format(pdb_id))
        raise ValueError("no contacts error (skipping prediction)")

    # TODO add sequence separation


    # Create a DataFrame and save to file
    df = pd.DataFrame(data, columns=['pdb_id',
                                     's_ch', 's_resi', 's_ins', 's_resn', 's_ss8', 's_rsa', 's_up', 's_down', 's_phi', 's_psi', 's_ss3', 's_a1', 's_a2', 's_a3', 's_a4', 's_a5',
                                     't_ch', 't_resi', 't_ins', 't_resn', 't_ss8', 't_rsa', 't_up', 't_down', 't_phi', 't_psi', 't_ss3', 't_a1', 't_a2', 't_a3', 't_a4', 't_a5']).round(3)


    df.to_csv("{}/{}.tsv".format(out_dir, pdb_id), sep="\t", index=False)
    
    return df



# 50 letters (X/x are missing)
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWYZabcdefghijklmnopqrstuvwyz'

# WARNING change accordingly depending on the execution path
model_dir = 'classification_ring/3di_model'



def encoder_features(residues, virt_cb=(270, 0, 2), full_backbone=True):
    """
    Calculate 3D descriptors for each residue of a PDB file.
    """
    coords, valid_mask = foldseek_extract_pdb_features.get_atom_coordinates(residues, full_backbone=full_backbone)

    coords = foldseek_extract_pdb_features.move_CB(coords, virt_cb=virt_cb)

    partner_idx = foldseek_extract_pdb_features.find_nearest_residues(coords, valid_mask)
    features, valid_mask2 = foldseek_extract_pdb_features.calc_angles_forloop(coords, partner_idx, valid_mask)

    seq_dist = (partner_idx - np.arange(len(partner_idx)))[:, np.newaxis]
    log_dist = np.sign(seq_dist) * np.log(np.abs(seq_dist) + 1)

    vae_features = np.hstack([features, log_dist])

    return vae_features, valid_mask2

def discretize(centroids, x):
    return np.argmin(foldseek_extract_pdb_features.distance_matrix(x, centroids), axis=1)


def calc_3di(pdb_file, out_dir='output_3di'):
    """
    Compute 3D interaction (3DI) features from a PDB/mmCIF file
    and save the results to disk.

    Parameters
    ----------
    pdb_file : str
        Path to the input PDB or mmCIF file to process.
    out_dir : str, optional
        Directory where the 3DI feature files will be written.
        Defaults to 'output_3di'.

    Returns
    -------
    df : Dataframe
        Pandas dataframe including all computed 3d interactions.
    """
    # Set the logger
    logFormatter = logging.Formatter("%(asctime)s [%(levelname)-5.5s] %(message)s")
    rootLogger = logging.getLogger()
    rootLogger.setLevel(logging.INFO)

    consoleHandler = logging.StreamHandler()
    consoleHandler.setFormatter(logFormatter)
    rootLogger.addHandler(consoleHandler)

    # Load the config file
    # If not provided, set the path to "configuration.json", which is in the same folder of this Python file
    src_dir = "."#str(PurePath(os.path.realpath(__file__)).parent)

    # Start
    pdb_id = Path(pdb_file).stem
    logging.info("{} processing".format(pdb_id))

    # Load model parameters
    encoder = torch.load('{}/encoder.pt'.format(model_dir))
    centroids = np.loadtxt('{}/states.txt'.format(model_dir))
    encoder.eval()

    pdb_id = Path(pdb_file).stem
    logging.info("{} processing".format(pdb_id))

    parser = FastMMCIFParser(QUIET=True)
    structure = parser.get_structure('None', pdb_file)

    data = []
    for chain in structure[0]:
        residues = list(chain.get_residues())

        feat, mask = encoder_features(residues)
        res_features = feat[mask]

        with torch.no_grad():
            res = encoder(torch.tensor(res_features, dtype=torch.float32)).detach().numpy()

        valid_states = discretize(centroids, res)

        states = np.full(len(mask), -1)
        states[mask] = valid_states

        for i, state in enumerate(states):
            if state != -1:
                data.append((pdb_id, chain.id, *residues[i].id[1:], seq1(residues[i].get_resname()), state, LETTERS[state],
                      *feat[i]))

    # Create a DataFrame and save to file
    df = pd.DataFrame(data, columns=['pdb_id', 'ch', 'resi', 'ins', 'resn', '3di_state', '3di_letter',
                                     'cos_phi_12', 'cos_phi_34', 'cos_phi_15', 'cos_phi_35',
                                     'cos_phi_14', 'cos_phi_23', 'cos_phi_13', 'd', 'seq_dist', 'log_dist'])

    df.to_csv("{}/{}.tsv".format(out_dir, pdb_id), sep="\t", index=False)
    
    
    return df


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

    # compute sequence separation and rsa delta
    df['seq_sep'] = (df['s_resi'].astype(int) - df['t_resi'].astype(int)).abs()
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