import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, average_precision_score, matthews_corrcoef
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import label_binarize

class InteractionTypePredictor:
    """
    Wrapper class for predicting protein residue interactions.
    
    Applies preprocessing (scaling, clustering, PCA), then uses a trained classifier
    to predict interaction types and associated confidence scores.
    """
    
    def __init__(self, clf, scaler, kmeans, pca):
        """
        Parameters:
            clf: Trained classifier (must implement .predict and .predict_proba)
            scaler: Fitted scaler (e.g. StandardScaler)
            kmeans: Fitted KMeans clustering model
            pca: Fitted PCA model
        """
        self.clf = clf
        self.scaler = scaler
        self.kmeans = kmeans
        self.pca = pca
        
    def predict(self, X):
        """
        Predict interaction types for input features.

        Parameters:
            X (np.ndarray or pd.DataFrame): Feature matrix (numeric)

        Returns:
            y_preds (np.ndarray): Predicted interaction classes
            y_probas (np.ndarray): Prediction confidence scores (max class probability)
        """
        # scale input features
        X_scaled = self.scaler.transform(X)
        
        # compute cluster labels and PCA components
        X_cluster = self.kmeans.predict(X_scaled)
        X_pca = self.pca.transform(X_scaled)
        
        # concatenate features: scaled + PCA + cluster label
        X_augmented = np.hstack([X_scaled, X_pca, X_cluster.reshape(-1, 1)])
        
        # predict class and max probability score
        y_preds = self.clf.predict(X_augmented)
        y_probas = self.clf.predict_proba(X_augmented).max(axis=1)

        return y_preds, y_probas

def multiclass_average_precision(y_true, y_proba):
    """
    Compute macro-average precision score for multiclass classification.

    Parameters:
        y_true (array-like): True class labels.
        y_proba (array-like): Predicted class probabilities.

    Returns:
        float: Macro average precision score.
    """
    classes = np.unique(y_true)
    y_true_bin = label_binarize(y_true, classes=classes)
    return average_precision_score(y_true_bin, y_proba, average="macro")

def evaluate_model(model, X, y, scoring, n_splits=5, random_state=42):
    """
    Evaluate a model using K-fold cross-validation.

    Parameters:
        model: The estimator to evaluate.
        X (array-like): Feature matrix.
        y (array-like): Target labels.
        scoring (str or scorer): Scoring method.
        n_splits (int): Number of folds.
        random_state (int): Seed for shuffling.

    Returns:
        tuple: Mean and standard deviation of cross-validation scores.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X, y, cv=kf, scoring=scoring)
    return np.mean(scores), np.std(scores)


def evaluate_all_metrics(model, X, y):
    """
    Evaluate a model using multiple metrics and return a summary DataFrame.

    Parameters:
        model: Classifier to evaluate.
        X (array-like): Feature matrix.
        y (array-like): Labels.

    Returns:
        pd.DataFrame: Evaluation results for each metric.
    """
    ap_scorer = make_scorer(multiclass_average_precision, response_method="predict_proba")
    mcc_scorer = make_scorer(matthews_corrcoef)

    metrics = {
        'Accuracy':               'accuracy',
        'Balanced Accuracy':      'balanced_accuracy',
        'Multiclass Avg Prec.':   ap_scorer,
        'Matthews CorrCoef':      mcc_scorer,
        'ROC AUC (OvR)':          'roc_auc_ovr'
    }

    results = []
    for name, scorer in metrics.items():
        mean, std = evaluate_model(model, X, y, scorer)
        results.append({
            'Metric': name,
            'Mean':   mean,
            'Std':    std
        })

    return pd.DataFrame(results).set_index('Metric')

