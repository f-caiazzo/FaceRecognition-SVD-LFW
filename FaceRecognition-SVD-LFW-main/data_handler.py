import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split


class DataHandler:

    def __init__(self, min_faces_per_person=70, resize=0.4):

        """
        Carica il dataset LFW.
        min_faces_per_person=70: prendiamo solo persone con almeno 70 foto
        (per avere abbastanza dati per il training).
        """
        print("Scaricamento/Caricamento dataset LFW in corso...")
        self.lfw_people = fetch_lfw_people(min_faces_per_person=min_faces_per_person, resize=resize)

        # Dimensioni delle immagini
        self.n_samples, self.h, self.w = self.lfw_people.images.shape

        # X: la matrice dei dati (ogni riga è una faccia piatta)
        # y: le etichette (chi è la persona)
        self.X = self.lfw_people.data
        self.y = self.lfw_people.target
        self.target_names = self.lfw_people.target_names
        self.n_classes = len(self.target_names)


    def get_splits(self):
        """Divide in Training e Test set"""
        return train_test_split(self.X, self.y, test_size=0.25, random_state=42)

    def compute_mean_face(self, X_train):
        """
        CALCOLO DELLA FACCIA MEDIA per centrare i dati.
        """
        mean_face = np.mean(X_train, axis=0)
        return mean_face

    def visualize_sample(self):
        plt.figure(figsize=(10, 4))
        for i in range(5):
            plt.subplot(1, 5, i + 1)
            plt.imshow(self.X[i].reshape((self.h, self.w)), cmap='gray')
            plt.title(self.target_names[self.y[i]].split()[-1])
            plt.axis('off')
        plt.suptitle("Immagini iniziali")
        plt.show()