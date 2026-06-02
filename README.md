# 📉 Prédiction de la résiliation client (Churn) — IA supervisée

Modèle de **machine learning supervisé** qui identifie les clients à risque de **résiliation** chez un assureur, afin de cibler les actions de rétention.

> Projet de Data Science de bout en bout : exploration → préparation → modélisation → évaluation → interprétation métier.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![License](https://img.shields.io/badge/license-MIT-green)

---

## 🎯 Contexte métier

Pour un assureur, **fidéliser un client coûte bien moins cher que d'en acquérir un nouveau**. L'objectif est de prédire, à partir des caractéristiques d'un client (ancienneté, prime, sinistres, satisfaction…), sa **probabilité de résilier** son contrat — pour que les équipes commerciales contactent en priorité les clients les plus à risque.

C'est un problème de **classification binaire** : `churn = 1` (résilie) ou `churn = 0` (reste).

---

## 🗂️ Données

Le projet utilise un jeu de données **clients assurance** (5 000 clients) avec les variables suivantes :

| Variable | Description |
|---|---|
| `age` | Âge du client |
| `anciennete_mois` | Ancienneté en tant que client (mois) |
| `nb_contrats` | Nombre de contrats détenus (auto, habitation…) |
| `prime_mensuelle` | Montant de la prime mensuelle (€) |
| `nb_sinistres_12m` | Nombre de sinistres sur 12 mois |
| `score_satisfaction` | Note de satisfaction (/10) |
| `retards_paiement` | Nombre de retards de paiement |
| `type_contrat` | Mensuel / Annuel / Bi-annuel |
| `mode_paiement` | Prélèvement / Carte / Chèque / Virement |
| **`churn`** | **Cible** : 1 = résilie, 0 = reste |

> 💡 Le dépôt contient un **générateur de données synthétiques** pour que le projet tourne immédiatement. Pour aller plus loin, voir la section *Utiliser un vrai dataset*.

---

## ⚙️ Méthodologie

1. **Exploration (EDA)** — analyse du taux de churn, des valeurs manquantes, visualisations.
2. **Préparation** — normalisation des variables numériques (`StandardScaler`) et encodage des catégorielles (`OneHotEncoder`) via un `ColumnTransformer`.
3. **Modélisation** — comparaison de deux modèles dans des `Pipeline` scikit-learn :
   - Régression Logistique (modèle de référence, interprétable)
   - Random Forest (modèle ensembliste, plus performant)
4. **Évaluation** — Accuracy, **AUC**, matrice de confusion, rapport de classification.
5. **Interprétation** — analyse des variables les plus prédictives (feature importance).

---

## 📊 Résultats

Comparaison des deux modèles via la courbe ROC :

![Courbes ROC](docs/courbes_roc.png)

Variables les plus prédictives de la résiliation :

![Importance des variables](docs/importance_variables.png)

**Lecture métier :** l'ancienneté, le montant de la prime et la satisfaction sont les leviers les plus déterminants de la résiliation — des informations directement actionnables par les équipes de rétention.

---

## 🚀 Lancer le projet

```bash
# 1. Cloner le dépôt
git clone https://github.com/<ton-pseudo>/churn-prediction.git
cd churn-prediction

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Générer les données
python src/generate_sample_data.py

# 4. Lancer l'analyse complète
python src/churn_prediction.py
```

Les graphiques sont générés dans le dossier `outputs/`.

---

## 🔄 Utiliser un vrai dataset

Pour rendre le projet encore plus crédible, tu peux remplacer les données synthétiques par un dataset public, par exemple le **Telco Customer Churn** (Kaggle / IBM). Il suffit d'adapter les noms de colonnes dans `src/churn_prediction.py`.

---

## 📁 Structure du projet

```
churn-prediction/
├── README.md
├── requirements.txt
├── data/                       # données (générées)
├── docs/                       # images pour le README
├── outputs/                    # graphiques produits par le script
└── src/
    ├── generate_sample_data.py # génère le dataset
    └── churn_prediction.py     # pipeline complet
```

---

## 🛠️ Technologies

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Matplotlib` · `seaborn`

---

## 👤 Auteur

**Ayoub Joubair** — Étudiant en Master Data Science & IA
[LinkedIn](https://www.linkedin.com/in/ayoub-joubair-data-analyst) · joubair.ayoub96@gmail.com
