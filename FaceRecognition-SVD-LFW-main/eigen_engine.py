import numpy as np

class EigenEngine:
    def __init__(self):
        self.U = None
        self.S = None
        self.VT = None
        self.components = None

    def perform_svd(self, X_centered):
        """
        ESEGUE LA SCOMPOSIZIONE SVD.
        Formula: X = U * Sigma * V^T
        """
        print("Calcolo della SVD in corso...")
        # Usiamo full_matrices=False per la 'Economy SVD' (più veloce e leggera)
        self.U, self.S, self.VT = np.linalg.svd(X_centered, full_matrices=False)
        return self.U, self.S, self.VT

    def get_explained_variance(self):
        """
        CALCOLO DELLA VARIANZA SPIEGATA.
        Per decidere quanti 'Eigenfaces' tenere.
        """
        # I valori singolari al quadrato rappresentano l'energia (varianza)
        explained_variance = (self.S**2) / (np.sum(self.S**2))
        cumulative_variance = np.cumsum(explained_variance)
        return explained_variance, cumulative_variance

    def project(self, X_centered, k):
        """
        PROIEZIONE (RIDUZIONE): Trasformiamo i 3000 pixel in k numeri.
        T = X * V
        """
        # Prendiamo le prime k componenti (le prime k righe di V^T)
        self.components = self.VT[:k, :]
        # Proiettiamo i dati nello spazio ridotto
        X_reduced = np.dot(X_centered, self.components.T)
        return X_reduced

    def reconstruct(self, X_reduced):
        """
        RICOSTRUZIONE: Torniamo dai k numeri ai pixel originali.
        Utile per vedere quanta informazione abbiamo perso.
        """
        X_reconstructed = np.dot(X_reduced, self.components)
        return X_reconstructed