# Face Recognition via Truncated SVD and SVM

Questo progetto implementa un sistema di riconoscimento facciale basato sulla riduzione della dimensionalità tramite **Singular Value Decomposition (SVD)** e classificazione mediante **Support Vector Machines (SVM)**. L'analisi è condotta sul dataset *Labeled Faces in the Wild (LFW)*.

## 📌 Obiettivi del Progetto
L'obiettivo principale è dimostrare l'efficacia della **Truncated SVD** nel comprimere i dati mantenendo le caratteristiche strutturali necessarie per un riconoscimento accurato, ottimizzando al contempo le prestazioni computazionali.

## 🛠️ Pipeline Tecnica
* **Preprocessing**: Caricamento del dataset LFW e filtraggio dei soggetti con almeno 70 immagini.
* **Data Centering**: Sottrazione della "Faccia Media" ($\Psi$) per focalizzare la decomposizione sulle varianze fisionomiche.
* **Dimensionality Reduction**: Applicazione della Truncated SVD per l'estrazione delle **Eigenfaces** (vettori singolari destri).
* **Optimal Rank Selection**: Scelta del rango **$k=80$** basata sulla soglia energetica del 90%.
* **Classification**: Addestramento di un classificatore SVM con kernel RBF nel sottospazio ridotto.

## 📊 Risultati Numerici
La sperimentazione ha prodotto i seguenti risultati, validando il trade-off tra compressione e accuratezza:

| Parametro | Valore Ottenuto |
| :--- | :--- |
| **Riduzione Dimensionale** | **97.2%** (da 2.914 a 80 basi) |
| **Varianza Spiegata ($k=80$)** | **89.52%** dell'energia totale |
| **Accuratezza (Spazio SVD)** | **54.35%** |
| **Accuratezza (Originale)** | **56.52%** |
| **Speed-up Computazionale** | **1.3x** più veloce (0.018s vs 0.024s) |
| **Errore di Frobenius** | **0.3708** |

## 🖼️ Risultati
### Matrice di Confusione
La matrice mostra una forte dominanza sulla diagonale principale, confermando la solidità del riconoscimento su 322 campioni di test.


## 🚀 Sviluppi Futuri
* Implementazione della **Linear Discriminant Analysis (LDA)** per massimizzare la separazione tra le classi.
* Sperimentazione con **Kernel PCA** per catturare strutture fisionomiche non lineari.
* Tecniche di **Data Augmentation** per bilanciare la numerosità campionaria dei soggetti.

---
**Autore**: Federica  
**Progetto di Analisi Numerica** - Prof.ssa Popolizio
