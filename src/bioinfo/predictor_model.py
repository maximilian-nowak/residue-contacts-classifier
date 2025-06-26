import numpy as np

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
