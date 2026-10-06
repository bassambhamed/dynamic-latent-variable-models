<div align="center">

# Modèles statistiques dynamiques à variables cachées — Travaux pratiques

**Chaînes de Markov · HMM · Changements de régime · Filtre de Kalman**

Supports de travaux pratiques pour la dernière année du cycle ingénieur
*Ingénierie des Données et Systèmes Décisionnels*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-4051B5?logo=python&logoColor=white)](https://www.statsmodels.org/)
[![hmmlearn](https://img.shields.io/badge/hmmlearn-0.3-6A5ACD?logo=python&logoColor=white)](https://hmmlearn.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?logo=python&logoColor=white)](https://matplotlib.org/)
[![LaTeX](https://img.shields.io/badge/LaTeX-008080?logo=latex&logoColor=white)](https://www.latex-project.org/)

</div>

---

## Sommaire

- [Présentation](#présentation)
- [Contenu](#contenu)
- [Structure du dépôt](#structure-du-dépôt)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Jeux de données](#jeux-de-données)
- [Prérequis pédagogiques](#prérequis-pédagogiques)
- [Références](#références)

---

## Présentation

Trois séances de 3 heures pour modéliser des **données séquentielles** gouvernées par un état non observé : symboles d'un texte, régimes d'un marché financier, niveau d'un fleuve, position et vitesse d'un véhicule.

Les algorithmes (forward–backward, Viterbi, Baum–Welch, EM gaussien, filtre de Kalman, lisseur RTS) sont programmés **à partir des formules** avec `numpy`, puis comparés à `hmmlearn` et `statsmodels`. Chaque implémentation est vérifiée numériquement : énumération exhaustive sur de petites séquences, croissance de la vraisemblance dans EM, sommes de probabilités, concordance avec les bibliothèques et avec la vérité terrain sur données simulées.

Chaque séance comprend :
- 📄 un **rappel de cours** en PDF : définitions, formules, schémas, pièges et mémo Python ;
- 📓 un **notebook** exécuté : questions guidées, code complet et éléments de correction rédigés.

## Contenu

| # | Thème | Méthodes | Données | Rappels | Notebook |
|:-:|---|---|---|:-:|:-:|
| 01 | Chaînes de Markov et HMM discrets | Estimation d'une chaîne, loi stationnaire, forward (mise à l'échelle), backward, Viterbi, Baum–Welch, *label switching* | Casino malhonnête (simulé) · *Le Tour du monde en 80 jours* (Jules Verne, 400 000 caractères) | [PDF](cours/rappels_01_HMM_discrets.pdf) | [ipynb](notebooks/01_HMM_discrets.ipynb) |
| 02 | HMM gaussiens et changements de régime | Mélange vs HMM, EM en log-domaine, AIC/BIC, durées de séjour, filtrage vs lissage, VaR prédictive, test de Kupiec, pseudo-résidus | S&P 500 quotidien 2000–2025 (6 538 rendements) | [PDF](cours/rappels_02_HMM_gaussiens.pdf) | [ipynb](notebooks/02_HMM_gaussiens.ipynb) |
| 03 | Modèles à espace d'état et filtre de Kalman | Kalman matriciel, vraisemblance par innovations, lisseur RTS, diagnostic, intervention, données manquantes, prévision, poursuite 2D, réglage Q/R | Débit du Nil 1871–1970 · trajectoire GPS (simulée) | [PDF](cours/rappels_03_Kalman.pdf) | [ipynb](notebooks/03_Kalman.ipynb) |

<details>
<summary><b>Objectifs détaillés</b></summary>

**01 — Chaînes de Markov et HMM discrets**
- Estimer une chaîne de Markov sur un texte, calculer sa loi stationnaire, mesurer son pouvoir prédictif (bits par caractère) et générer du texte
- Programmer forward (avec et sans mise à l'échelle), backward et Viterbi ; les valider par énumération
- Programmer Baum–Welch, vérifier la croissance de la vraisemblance, gérer les initialisations multiples et le *label switching*
- Découvrir sans supervision la séparation voyelles / consonnes avec un HMM à 2 états (Cave & Neuwirth, 1980)

**02 — HMM gaussiens et changements de régime**
- Mettre en évidence les faits stylisés (queues épaisses, regroupement de volatilité)
- Montrer que le gain du HMM sur le mélange gaussien vient de la dépendance temporelle (test sur série mélangée)
- Programmer EM en log-domaine et le valider avec `hmmlearn`
- Choisir le nombre de régimes (critères + interprétabilité), dater les crises (2002, 2008, 2011, 2020, 2022)
- Utiliser les probabilités filtrées sans biais d'anticipation : VaR hors échantillon, test de Kupiec, pseudo-résidus

**03 — Modèles à espace d'état et filtre de Kalman**
- Programmer un filtre de Kalman générique (multivarié, données manquantes, vraisemblance) et le lisseur RTS
- Estimer un modèle de niveau local par maximum de vraisemblance, interpréter le gain stationnaire (lissage exponentiel)
- Diagnostiquer les innovations, modéliser la rupture de 1899 (barrage d'Assouan), traiter des trous, prévoir
- Suivre un véhicule à partir de positions GPS bruitées : estimer la vitesse jamais mesurée, régler Q/R par vraisemblance, traverser un tunnel

</details>

## Structure du dépôt

```
.
├── cours/                         # Rappels de cours (PDF) et sources LaTeX
│   ├── rappels_01_HMM_discrets.pdf
│   ├── rappels_02_HMM_gaussiens.pdf
│   ├── rappels_03_Kalman.pdf
│   └── tex/                       # preambule.tex + sources des trois rappels
├── notebooks/                     # Notebooks exécutés avec éléments de correction
│   ├── 01_HMM_discrets.ipynb
│   ├── 02_HMM_gaussiens.ipynb
│   └── 03_Kalman.ipynb
├── data/                          # Jeux de données
│   ├── verne_tour_du_monde.txt
│   ├── sp500.csv
│   └── nile.csv
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate

pip install numpy pandas scipy scikit-learn statsmodels hmmlearn matplotlib seaborn jupyterlab
```

> Les notebooks ont été testés avec Python 3.13, pandas 2.3, scikit-learn 1.7, statsmodels 0.14 et hmmlearn 0.3.

Pour recompiler les rappels de cours : `cd cours/tex && pdflatex rappels_01_HMM_discrets.tex` (deux passes pour la table des matières).

## Utilisation

```bash
jupyter lab notebooks/
```

Les notebooks lisent les données via le chemin relatif `../data` : ouvrez-les depuis le dossier `notebooks/`.
L'exécution complète prend environ 3 minutes pour le notebook 01 (Baum–Welch sur 50 000 caractères en Python pur) et moins d'une minute pour les deux autres.

## Jeux de données

| Fichier | Description | Taille | Source |
|---|---|---|---|
| `verne_tour_du_monde.txt` | Texte intégral de *Le Tour du monde en quatre-vingts jours* (Jules Verne, 1873), sans l'en-tête et la licence Gutenberg | ≈ 421 000 caractères | [Projet Gutenberg, eBook n° 800](https://www.gutenberg.org/ebooks/800) (domaine public) |
| `sp500.csv` | Cours quotidiens de l'indice S&P 500 : ouverture, plus haut, plus bas, clôture, volume | 6 539 séances (03/01/2000 – 31/12/2025) | Yahoo Finance, symbole `^GSPC` |
| `nile.csv` | Débit annuel du Nil à Assouan, en 10⁸ m³ | 100 années (1871–1970) | Durbin & Koopman (2012) ; `statsmodels.datasets.nile` |

> [!NOTE]
> Le casino malhonnête (notebook 01) et la trajectoire GPS (notebook 03) sont **simulés** dans les notebooks avec des graines fixées : la vérité terrain est connue, ce qui permet de mesurer la qualité des estimations.

## Prérequis pédagogiques

- **Probabilités** : probabilités conditionnelles, formule de Bayes, loi normale multivariée, conditionnement gaussien
- **Statistique** : maximum de vraisemblance, critères AIC/BIC, tests d'adéquation
- **Algèbre linéaire** : produits matriciels, vecteurs propres (loi stationnaire)
- **Python** : `numpy` (vectorisation, broadcasting), `pandas`, `matplotlib`

## Références

- L. R. Rabiner — *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*, Proceedings of the IEEE, 77(2), 1989
- W. Zucchini, I. L. MacDonald, R. Langrock — *Hidden Markov Models for Time Series: An Introduction Using R*, 2ᵉ éd., CRC Press, 2016
- J. Durbin, S. J. Koopman — *Time Series Analysis by State Space Methods*, 2ᵉ éd., Oxford University Press, 2012
- O. Cappé, E. Moulines, T. Rydén — *Inference in Hidden Markov Models*, Springer, 2005
- S. Särkkä — *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013
- R. Cave, L. Neuwirth — *Hidden Markov models for English*, Proc. Symposium on the Application of HMMs to Text and Speech, 1980
- Documentation : [hmmlearn](https://hmmlearn.readthedocs.io/) · [statsmodels — modèles à espace d'état](https://www.statsmodels.org/stable/statespace.html)
