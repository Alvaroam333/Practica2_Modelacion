from __future__ import annotations
import numpy as np
import pandas as pd

class ConformalModel:

    def __init__(
        self,
        base_model,                       # Tu modelo base de XGBoost (xgb_nobal)
        venn_abers,                       # Objeto VennAbers de la librería ya ajustado
        feature_names,                    # columnas que devuelve filter.transform
        classification_threshold: float = 0.50,
        uncertainty_threshold: float = 0.20,
        version: str = "1.0.0",
    ):
        self.base_model = base_model
        self.venn_abers = venn_abers
        self.feature_names = list(feature_names)
        self.classification_threshold = float(classification_threshold)
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.version = version

    # -------------------- proba --------------------
    def predict_proba(self, X):
        """Genera las probabilidades multipredictor (p0, p1) calibradas usando Venn-Abers."""
        # 1. Obtenemos la probabilidad cruda de la clase positiva usando el modelo base
        p_base = self.base_model.predict_proba(X)
        
        # 2. La librería venn_abers nos devuelve (p0, p1) para cada fila
        p0, p1 = self.venn_abers.predict_proba(p_base)
        
        # 3. Construimos y devolvemos la matriz de forma (n, 2)
        # La probabilidad puntual calibrada tradicional combinada suele ser p1 / (1 - p0 + p1)
        p_calibrada = p1 / (1.0 - p0 + p1)
        
        # Devolvemos [1 - p, p] para cumplir con el formato estándar de sklearn (n, 2)
        return np.column_stack((1.0 - p_calibrada, p_calibrada))

    def predict(self, X):
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= self.classification_threshold).astype(int)

    def predict_interval(self, X):
        p_base = self.base_model.predict_proba(X)
        p0, p1 = self.venn_abers.predict_proba(p_base)
        return p0, p1

    def predict_with_decision(self, X):
        p_default = self.predict_proba(X)[:, 1]
        
        p_low, p_high = self.predict_interval(X)
        
        width = np.abs(p_high - p_low)
        
        decisions = np.where(width > self.uncertainty_threshold, "agent", "auto")
        reasons = np.where(width > self.uncertainty_threshold, f"p_high - p_low > {self.uncertainty_threshold}", "OK")
        
        df_out = pd.DataFrame({
            "p_default": p_default,
            "p_low": p_low,
            "p_high": p_high,
            "decision": decisions,
            "reason": reasons
        })
        return df_out