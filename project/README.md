# Contact Classifier Project

This project predicts the contact types given a protein structure derived from protein data.

## Project Structure

| File                         | Purpose                                                    |
| ---------------------------- | ---------------------------------------------------------- |
| `train_model.py`             | Trains a RandomForest model on contact feature data        |
| `predict_contacts_manual.py` | Applies the trained model to new data (manual PCA/Scaling) |
| `config.json`                | Configuration for training parameters and data paths       |
| `requirements.txt`           | Python dependencies required to run the project            |

---

## Setup

1. Install all required dependencies:

```bash
pip install -r requirements.txt
```

2. Adjust `config.json` if needed. Example:

```json
{
  "use_pca": true,
  "n_pca_components": 10,
  "feature_dir": "features_ring/",
  "model_path": "models/contact_classifier.pkl",
  "selected_classes": null,
  "balance_method": "upsample"
}
```

---

## 🚀 Train the Model

```bash
python train_model.py
```

This will:

- Load all `.tsv` files from the feature directory !!!
- Compute 3Di scores
- Scale numerical features
- Optionally perform PCA
- Train a RandomForest classifier
- Save the model to the path specified in `config.json`

---

##  Make Predictions on New Data
!!!
```bash
python predict_contacts_manual.py \
  --input new_data.tsv \
  --output predictions.tsv \
  --true_labels Interaction
```

* Automatically computes 3Di scores from letters
* Scales and transforms features
* Outputs predictions and a confusion matrix (if `--true_labels` is provided)

The output is a TSV file with a new column `Predicted_Interaction`.

---

## Notes

* Ensure that input files for prediction have the same structure as the training data
* If using PCA or scaling, apply exactly the same transformations as during training
* Trained models are saved in the `models/` directory

---
!!!