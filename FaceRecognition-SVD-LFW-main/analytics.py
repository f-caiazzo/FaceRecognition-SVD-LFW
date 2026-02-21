import matplotlib.pyplot as plt
import numpy as np


class FaceVisualizer:
    def __init__(self, h, w, target_names):
        self.h = h
        self.w = w
        self.target_names = target_names

    def plot_eigenfaces(self, eigenfaces, n_cols=5):
        """
        Le righe di V^T mostrate come immagini.
        """
        plt.figure(figsize=(12, 6))
        plt.suptitle("Le prime Eigenfaces (Direzioni di massima varianza)")
        for i in range(n_cols):
            plt.subplot(1, n_cols, i + 1)
            plt.imshow(eigenfaces[i].reshape((self.h, self.w)), cmap='gray')
            plt.title(f"EF {i + 1}")
            plt.axis('off')
        plt.show()

    def plot_explained_variance(self, explained_var, cumulative_var, k_chosen):
        """
        LO SCREE PLOT.
        Il grafico fondamentale per giustificare la scelta di k.
        """
        plt.figure(figsize=(10, 5))

        # Grafico a barre per la varianza singola
        plt.bar(range(len(explained_var[:100])), explained_var[:100], alpha=0.5, label='Varianza singola')
        # Grafico a linea per la cumulata
        plt.step(range(len(cumulative_var[:100])), cumulative_var[:100], where='mid', label='Varianza cumulata')

        plt.axhline(y=0.9, color='r', linestyle='--', label='Soglia 90%')
        plt.axvline(x=k_chosen, color='g', linestyle='-', label=f'k scelto ({k_chosen})')

        plt.xlabel('Numero di Componenti (k)')
        plt.ylabel('Rapporto di Varianza Spiegata')
        plt.title('Analisi della Varianza Spiegata (SVD)')
        plt.legend()
        plt.show()

    def plot_reconstruction(self, original, reconstructed):
        """
        CONFRONTO PRIMA/DOPO.
        Mostra quanta informazione abbiamo perso.
        """
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(original.reshape((self.h, self.w)), cmap='gray')
        plt.title("Immagine Originale")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(reconstructed.reshape((self.h, self.w)), cmap='gray')
        plt.title("Ricostruzione (Ridotta)")
        plt.axis('off')
        plt.show()