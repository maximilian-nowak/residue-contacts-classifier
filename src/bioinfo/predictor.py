import pandas as pd
import numpy as np
from bioinfo.feature_extraction import calc_features, calc_3di
from sklearn.preprocessing import StandardScaler
import pickle

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

class InteractionTypePreditor:
    def __init__(self, model, scaler, pca):
        self.model = model
        self.scaler = scaler
        self.pca = pca
        
    def predict(self, pdb_id):
        pass