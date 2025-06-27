# Contact Classifier Project

This project predicts the contact types given a protein structure derived from protein data.

## Project Structure

| Files / Folder               | Purpose                                                       |
| ---------------------------- | ------------------------------------------------------------- |
| `config/`                    | Contains config file for training parameters and data paths   |
| `models/`                    | Where the classifier models are stored                        |
| `notebooks/`                 | Contains notebook for training and data analysis              |
| `old_stuff/`                 | Old notebooks from test phase. Included for the curious eyes  |
| `output/`                    | Default folder for predictions                                |
| `src/`                       | Python modules the the entire training pipeline               |
| `requirements.txt`           | Python dependencies required to run the project               |
| `predict.py`                 | Predictor script                                              |

---

## Setup

Recommended workflow:

1. Create and activate conda environment
```bash
conda create -n bioinfo_env
conda activate bioinfo_env
```

2. Install all required dependencies:

```bash
pip install -r requirements.txt
```
or

```bash
conda env create -f environment.yml
```

3. Adjust `config.json` if needed. Example:

```json
{
  "use_pca": true,
  "n_pca_components": 5,
  "feature_dir": "features_ring",
  "model_path": "models/clf_model.pkl",
  "output_dir": "output",
  "selected_classes": null,
  "balance_method": "downsample"
}
```
The project works best with default settings.

4. Add `src` folder to python path.

```bash
pip install -e .

```


---

## 🚀 Train the Model

Open `notebooks/train_model.ipynb` and follow the described workflow.


This notebook includes the entire training pipeline:

- Load all `.tsv` files from the feature directory
- Perform preprocessing
- Carry out feature engineering steps
- Hyperparameter tuning
- Train the model with GradientBoost
- Evaluate the performance
- Save model to the path specified in `config.json`

---

##  Make Predictions on new pdb file

```bash
python predict.py --help\
usage: predict [-h] [--output OUTPUT] pdb_file

Run prediction on a given PDB file.

positional arguments:
  pdb_file              Path to the input PDB file

options:
  -h, --help            show this help message and exit
  --output OUTPUT, -o OUTPUT
                        Optional path to save prediction results
```

```bash
python predict.py data/1aba.cif
```

* Automatically extracts features from the given pdb file.
* classifies residue contacts
* Outputs predictions in the folder specified by the --output argument or as specified in the config (default value).

The output is a TSV file with a new column for the prediction for `Interaction` and a column for the `Score`.

---

## Notes

* Ensure that input files are in the .cif format.
* Trained models are saved in the `models/` directory

---