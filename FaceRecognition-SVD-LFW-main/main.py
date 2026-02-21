from data_handler import DataHandler
from eigen_engine import EigenEngine
from analytics import FaceVisualizer
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import seaborn as sns

def main():
    # 1. PREPARAZIONE DATI
    dh = DataHandler(min_faces_per_person=70, resize=0.4)
    X_train, X_test, y_train, y_test = dh.get_splits()

    print(f"Numero campioni di Training (N): {X_train.shape[0]}")
    print(f"Numero campioni di Test: {X_test.shape[0]}")

    # Visualizziamo i dati iniziali
    dh.visualize_sample()

    # Calcoliamo e centriamo i dati rispetto alla faccia media
    mean_face = dh.compute_mean_face(X_train)
    X_train_centered = X_train - mean_face
    X_test_centered = X_test - mean_face

    plt.figure(figsize=(12, 4))

    # 1. Originale (X_train[0])
    plt.subplot(1, 3, 1)
    plt.imshow(X_train[0].reshape((dh.h, dh.w)), cmap='gray')
    plt.title("Originale (X_train[0])")
    plt.axis('off')

    # 2. Faccia Media (Psi)
    plt.subplot(1, 3, 2)
    plt.imshow(mean_face.reshape((dh.h, dh.w)), cmap='gray')
    plt.title("Faccia Media (Psi)")
    plt.axis('off')

    # 3. Risultato (Centrata)
    plt.subplot(1, 3, 3)
    plt.imshow(X_train_centered[0].reshape((dh.h, dh.w)), cmap='gray')
    plt.title("Centrata (X - Psi)")
    plt.axis('off')

    plt.show()

    # 2. SVD
    engine = EigenEngine()
    U, S, VT = engine.perform_svd(X_train_centered)

    # Analisi della varianza spiegata
    exp_var, cum_var = engine.get_explained_variance()

    # SCELTA DI K
    # Scegliamo k=80 per coprire molta varianza
    k_chosen = 80
    X_train_reduced = engine.project(X_train_centered, k_chosen)


    # 1. TRASFORMAZIONE DELL'INTERO DATASET
    # Proiettiamo tutte le immagini (Training e Test) contemporaneamente
    X_train_pca = engine.project(X_train_centered, k_chosen)
    X_test_pca = engine.project(X_test_centered, k_chosen)

    # 2. METRICA DI COMPRESSIONE: ERRORE RELATIVO (NORMA DI FROBENIUS)
    # Ricostruiamo l'intero Test Set per valutare la qualità globale
    X_test_reconstructed = np.dot(X_test_pca, VT[:k_chosen, :])
    # Calcolo Errore Relativo Globale: ||Originale - Ricostruito|| / ||Originale||
    fro_err_rel = np.linalg.norm(X_test_centered - X_test_reconstructed, 'fro') / np.linalg.norm(X_test_centered, 'fro')

    # 3. METRICA DI ENERGIA: VARIANZA SPIEGATA CUMULATA
    var_spiegata_singola = (S ** 2) / np.sum(S ** 2)
    var_cumulata = np.sum(var_spiegata_singola[:k_chosen])

    print(f"Varianza Spiegata Cumulata (per k={k_chosen}): {var_cumulata:.2%}")


    # 4. CONFRONTO PERFORMANCE: RICONOSCIMENTO (PUNTUALE SULLA PREDIZIONE)
    # Definiamo il classificatore (1-Nearest Neighbor)
    clf_svd = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
    clf_full = KNeighborsClassifier(n_neighbors=1, metric='euclidean')

    # Prepariamo i modelli (Training fuori dal cronometro)
    clf_svd.fit(X_train_pca, y_train)
    clf_full.fit(X_train, y_train)

    # --- TEST A: TEMPO DI PREDIZIONE CON SVD ---
    t0 = time.time()
    # Eseguiamo 100 volte per avere una media stabile
    for _ in range(100):
        y_pred_svd = clf_svd.predict(X_test_pca)
    t_svd = (time.time() - t0) / 100
    acc_svd = accuracy_score(y_test, y_pred_svd)

    # --- TEST B: TEMPO DI PREDIZIONE SENZA SVD ---
    t0 = time.time()
    for _ in range(100):
        y_pred_full = clf_full.predict(X_test)
    t_full = (time.time() - t0) / 100
    acc_full = accuracy_score(y_test, y_pred_full)

    # Calcolo Speed-up (evitando divisioni per zero)
    speed_up = t_full / t_svd if t_svd > 0 else 0

    # --- REPORT FINALE ---
    print("\n" + "=" * 60)
    print("             REPORT ANALISI QUANTITATIVA (LFW DATASET)")
    print("=" * 60)
    print(f"ANALISI COMPRESSIONE (Tutte le {len(X_test)} immagini di test):")
    print(f"  > Errore Relativo Globale (Norma di Frobenius): {fro_err_rel:.4f}")
    print(f"  > Varianza Spiegata Cumulata:       {var_cumulata:.2%}")
    print("-" * 60)
    print(f"CONFRONTO PERFORMANCE RICONOSCIMENTO:")
    print(f"  > Accuratezza con SVD (k={k_chosen}):    {acc_svd:.2%}")
    print(f"  > Accuratezza senza SVD (Full):      {acc_full:.2%}")
    print("-" * 60)
    print(f"ANALISI EFFICIENZA (Tempi di risposta):")
    print(f"  > Tempo totale con SVD:             {t_svd:.4f} secondi")
    print(f"  > Tempo totale senza SVD:           {t_full:.4f} secondi")
    print(f"  > Speed-up Factor:                  {t_full / t_svd:.1f}x più veloce")
    print("=" * 60 + "\n")


    # 5. ANALISI DEGLI ERRORI (MATRICE DI CONFUSIONE)
    # Questo serve per vedere chi viene scambiato per chi
    conf_mat = confusion_matrix(y_test, y_pred_svd)

    # Visualizzazione della Matrice di Confusione
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues',
                xticklabels=dh.target_names, yticklabels=dh.target_names)

    plt.title(f"Confusion Matrix (SVD with k=80)", fontsize=14, pad=20)
    plt.xlabel('Predetto')
    plt.ylabel('Reale')
    plt.tight_layout()
    plt.tick_params(axis='x', rotation=45)
    plt.tick_params(axis='y', rotation=0)
    plt.show()

    # 6. METRICA DI STABILITÀ: ERRORE PER SINGOLA CLASSE
    for i, name in enumerate(dh.target_names):
        idx = np.where(y_test == i)[0]
        if len(idx) > 0:
            class_acc = accuracy_score(y_test[idx], y_pred_svd[idx])
            print(f"Accuratezza per {name.ljust(20)}: {class_acc:.2%}")


    # 7. ANALISI E GRAFICI
    vis = FaceVisualizer(dh.h, dh.w, dh.target_names)

    # Grafico 1: Scree Plot (Varianza Spiegata)
    vis.plot_explained_variance(exp_var, cum_var, k_chosen)

    # Grafico 2: Eigenfaces
    vis.plot_eigenfaces(VT)

    # Grafico 3: Ricostruzione (Originale vs Ridotto)
    # Proviamo a ricostruire la prima immagine del test set
    test_sample = X_test_centered[0]
    test_reduced = np.dot(test_sample, VT[:k_chosen, :].T)
    test_reconstructed = np.dot(test_reduced, VT[:k_chosen, :]) + mean_face

    vis.plot_reconstruction(X_test[0], test_reconstructed)


if __name__ == "__main__":
    main()