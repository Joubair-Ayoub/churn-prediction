"""
================================================================================
 Prédiction de la résiliation client (churn) — IA supervisée
================================================================================
Objectif métier : identifier les clients à risque de résiliation afin que les
équipes commerciales puissent les contacter en priorité (rétention).

Le script déroule un pipeline de Data Science complet :
    1. Chargement et exploration des données (EDA)
    2. Préparation des données (encodage, normalisation)
    3. Entraînement de 2 modèles (Régression Logistique, Random Forest)
    4. Évaluation (accuracy, AUC, matrice de confusion, rapport de classification)
    5. Interprétation (variables les plus importantes)
Tous les graphiques sont sauvegardés dans le dossier `outputs/`.

Lancement :
    python src/generate_sample_data.py   # 1) générer les données
    python src/churn_prediction.py        # 2) lancer l'analyse
================================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score
)

# Style global des graphiques
sns.set_theme(style="whitegrid")
OUTPUTS = "outputs"
os.makedirs(OUTPUTS, exist_ok=True)


# ------------------------------------------------------------------------------
# 1. CHARGEMENT ET EXPLORATION DES DONNÉES (EDA)
# ------------------------------------------------------------------------------
def charger_donnees(chemin: str = "data/clients.csv") -> pd.DataFrame:
    """Charge le CSV des clients. Avertit si le fichier est absent."""
    if not os.path.exists(chemin):
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin}\n"
            "Lance d'abord :  python src/generate_sample_data.py"
        )
    df = pd.read_csv(chemin)
    print(f"Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df


def explorer(df: pd.DataFrame) -> None:
    """Quelques statistiques et graphiques exploratoires."""
    print("\n--- Aperçu ---")
    print(df.head())
    print("\n--- Valeurs manquantes ---")
    print(df.isnull().sum().sum(), "valeur(s) manquante(s)")

    taux = df["churn"].mean() * 100
    print(f"\nTaux de résiliation global : {taux:.1f} %")

    # Graphique : taux de churn selon le type de contrat
    plt.figure(figsize=(7, 4))
    (df.groupby("type_contrat")["churn"].mean() * 100).sort_values().plot(
        kind="barh", color="#2E75B6"
    )
    plt.xlabel("Taux de résiliation (%)")
    plt.ylabel("Type de contrat")
    plt.title("Taux de résiliation selon le type de contrat")
    plt.tight_layout()
    plt.savefig(f"{OUTPUTS}/churn_par_contrat.png", dpi=120)
    plt.close()

    # Graphique : distribution de la satisfaction selon le churn
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="churn", y="score_satisfaction", hue="churn",
                palette=["#2E75B6", "#C00000"], legend=False)
    plt.xlabel("Churn (0 = reste, 1 = résilie)")
    plt.ylabel("Score de satisfaction")
    plt.title("Satisfaction et résiliation")
    plt.tight_layout()
    plt.savefig(f"{OUTPUTS}/satisfaction_vs_churn.png", dpi=120)
    plt.close()
    print(f"Graphiques EDA sauvegardés dans '{OUTPUTS}/'")


# ------------------------------------------------------------------------------
# 2. PRÉPARATION DES DONNÉES
# ------------------------------------------------------------------------------
def construire_preprocessor(df: pd.DataFrame):
    """Crée un préprocesseur : normalisation des numériques + encodage des catégorielles."""
    colonnes_num = ["age", "anciennete_mois", "nb_contrats", "prime_mensuelle",
                    "nb_sinistres_12m", "score_satisfaction", "retards_paiement"]
    colonnes_cat = ["type_contrat", "mode_paiement"]

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), colonnes_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), colonnes_cat),
    ])
    return preprocessor, colonnes_num, colonnes_cat


# ------------------------------------------------------------------------------
# 3 & 4. ENTRAÎNEMENT ET ÉVALUATION
# ------------------------------------------------------------------------------
def evaluer(nom, modele, X_test, y_test):
    """Affiche les métriques et renvoie l'AUC."""
    y_pred = modele.predict(X_test)
    y_proba = modele.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n===== {nom} =====")
    print(f"Accuracy : {acc:.3f}   |   AUC : {auc:.3f}")
    print(classification_report(y_test, y_pred, target_names=["Reste", "Résilie"]))

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Reste", "Résilie"], yticklabels=["Reste", "Résilie"])
    plt.xlabel("Prédiction")
    plt.ylabel("Réalité")
    plt.title(f"Matrice de confusion — {nom}")
    plt.tight_layout()
    plt.savefig(f"{OUTPUTS}/matrice_confusion_{nom.replace(' ', '_').lower()}.png", dpi=120)
    plt.close()
    return auc, y_proba


def main():
    # 1. Données
    df = charger_donnees()
    explorer(df)

    X = df.drop(columns=["churn", "id_client"])
    y = df["churn"]

    # Découpage train / test (stratifié pour garder le même taux de churn)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain : {len(X_train)} clients | Test : {len(X_test)} clients")

    # 2. Préprocesseur
    preprocessor, colonnes_num, colonnes_cat = construire_preprocessor(df)

    # 3. Deux modèles dans des pipelines complets
    modeles = {
        "Regression Logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced", random_state=42
        ),
    }

    resultats = {}
    for nom, clf in modeles.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        auc, proba = evaluer(nom, pipe, X_test, y_test)
        resultats[nom] = (pipe, auc, proba)

    # 4. Courbes ROC comparées
    plt.figure(figsize=(6, 5))
    for nom, (pipe, auc, proba) in resultats.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{nom} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title("Courbes ROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUTS}/courbes_roc.png", dpi=120)
    plt.close()

    # 5. Importance des variables (Random Forest)
    meilleur = "Random Forest"
    pipe_rf = resultats[meilleur][0]
    # Récupération des noms de colonnes après encodage
    noms_cat = pipe_rf.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(colonnes_cat)
    noms_features = colonnes_num + list(noms_cat)
    importances = pipe_rf.named_steps["model"].feature_importances_
    imp = pd.Series(importances, index=noms_features).sort_values(ascending=True).tail(10)

    plt.figure(figsize=(7, 5))
    imp.plot(kind="barh", color="#2E75B6")
    plt.xlabel("Importance")
    plt.title("Variables les plus prédictives du churn (Random Forest)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUTS}/importance_variables.png", dpi=120)
    plt.close()

    print(f"\nTous les graphiques ont été sauvegardés dans '{OUTPUTS}/'.")
    print("Projet terminé avec succès !")


if __name__ == "__main__":
    main()
