# Analyse des médias sociaux avec des méthodes d'IA avancées
### Détection de fake news sur FakeNewsNet : NLP, LLM (DistilBERT) et graphes de propagation

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NLP](https://img.shields.io/badge/NLP-TF--IDF%20%7C%20VADER%20%7C%20TextBlob-green)
![LLM](https://img.shields.io/badge/LLM-DistilBERT-orange)
![Graphes](https://img.shields.io/badge/Graphes-NetworkX-purple)

Projet de fin d'études en vue de l'obtention de la **Licence en Sciences et Techniques (Génie Logiciel)**
Faculté des Sciences et Techniques d'Errachidia, Université Moulay Ismaïl, année universitaire 2025-2026.

| | |
|---|---|
| **Réalisé par** | Asma Badreddine et Wissal Beggar |
| **Encadrant** | Pr. Fouad Yaakoubi |
| **Soutenance** | 09/07/2026 |
| **Rapport complet** | [`report/rapport-pfe.pdf`](report/rapport-pfe.pdf) (71 pages) |

---

## 1. Contexte et objectif

La désinformation se propage vite sur les réseaux sociaux. Ce projet développe un système de détection
de fausses informations qui combine deux sources de signal :

- **le contenu** de l'article (vocabulaire, sens du texte, sentiment) ;
- **la propagation** de l'article sur les réseaux (nombre de tweets qui le relaient, structure du graphe).

L'objectif est de mesurer concrètement l'apport de chaque source par rapport à une base de référence simple.

## 2. Données

Le projet utilise le jeu de données **FakeNewsNet** (sources PolitiFact et GossipCop), qui associe
des articles étiquetés *fake* ou *real* aux identifiants des tweets qui les partagent.

Le dataset n'est **pas inclus** dans ce dépôt. Il se télécharge ici :
https://github.com/KaiDMML/FakeNewsNet

## 3. Méthode

Le pipeline est réalisé en cinq étapes, toutes dans le notebook :

1. **NLP classique** : nettoyage du texte, analyse exploratoire, vectorisation TF-IDF, sentiment VADER.
2. **Enrichissement des features** : sentiment et subjectivité (TextBlob), indicateurs sociaux (nombre de tweets, viralité), embeddings sémantiques **DistilBERT**.
3. **Graphe de propagation sociale** : graphe News ↔ Tweet construit avec NetworkX, mesures de degré et de clustering, visualisation interactive avec PyVis.
4. **Entraînement et comparaison de modèles** : régression logistique, LinearSVC, Random Forest, XGBoost. Évaluation par précision, rappel, F1-score et AUC-ROC (et pas seulement l'accuracy, car les classes sont déséquilibrées).
5. **Analyse fine** : recherche du seuil de décision optimal et comparaison des trois approches (texte classique, LLM, graphe).

### Exemple de graphe de propagation

Chaque point rouge est un article, chaque point bleu un tweet qui le relaie.

![Graphe de propagation News-Tweet](images/graphe-propagation.png)

## 4. Résultats

| Approche | Modèle | Échantillon de test | Accuracy | F1 (macro) | AUC-ROC |
|---|---|---|---|---|---|
| Texte classique + features | Régression logistique | 4 638 articles | voir rapport | voir rapport | 0,87 |
| Texte classique + features | Random Forest | 4 638 articles | 0,83 | 0,75 | 0,84 |
| Sémantique profonde (LLM) | DistilBERT + classifieur | 200 articles | 0,85 | 0,85 | 0,91 |
| Structure du graphe | Features de graphe | voir rapport | voir rapport | voir rapport | 0,90 |

> **À lire avec précaution** : les approches n'ont pas été évaluées sur le même nombre d'articles
> (l'approche LLM utilise un sous-échantillon de 1 000 articles, dont 200 en test),
> les chiffres ne sont donc pas strictement comparables. Le détail complet,
> avec XGBoost et la régression logistique, se trouve au chapitre 3 du rapport.

![Comparaison des performances](images/roc-comparaison.png)

### Principales conclusions

- Le modèle classique détecte bien les articles vrais (rappel de 0,94) mais manque encore une partie des fake news (rappel de 0,52 sur la classe *Fake*).
- Les représentations sémantiques (DistilBERT) et la structure de propagation apportent un gain par rapport au texte seul.
- Les meilleurs résultats sont obtenus en **associant le sens du texte et la structure du réseau**.

### Perspectives

Réseaux de neurones sur graphes avancés (GAT, HGT), vérification des faits en temps réel avec une base de
connaissances (RAG), prise en compte des contenus multimédias (images, deepfakes).

## 5. Contenu du dépôt

```
pfe-fake-news-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── fake_news_detection.ipynb    # code complet, étape par étape
├── report/
│   └── rapport-pfe.pdf              # rapport de PFE complet
└── images/                          # figures utilisées dans ce README
```

## 6. Installation et exécution

```bash
# 1. Cloner le dépôt
git clone https://github.com/Asma-111/pfe-fake-news-detection.git
cd pfe-fake-news-detection

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Télécharger FakeNewsNet et placer les fichiers CSV dans un dossier dataset/
#    (politifact_fake.csv, politifact_real.csv, gossipcop_fake.csv, gossipcop_real.csv)

# 4. Lancer le notebook
jupyter notebook notebooks/fake_news_detection.ipynb
```

Avant d'exécuter le notebook, adaptez la variable `BASE` (début de l'étape 1) au chemin du dossier `dataset/`.
Le notebook se lance **dans l'ordre**, car chaque étape sauvegarde des fichiers (`df_etape1.csv`, matrices `.npy`/`.npz`)
utilisés par la suivante. L'extraction des embeddings DistilBERT est plus rapide avec un GPU, mais fonctionne sur CPU.

## 7. Technologies

Python · pandas · NumPy · scikit-learn · XGBoost · NLTK · VADER · TextBlob · PyTorch ·
Transformers (DistilBERT) · NetworkX · PyVis · Matplotlib · Seaborn · Jupyter

## 8. Références

- Kai Shu et al., *FakeNewsNet: A Data Repository with News Content, Social Context and Spatiotemporal Information*, https://github.com/KaiDMML/FakeNewsNet
- Hamilton, W. L. (2020). *Graph Representation Learning*. Morgan & Claypool.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12.
- Hagberg, A. et al. (2008). Exploring Network Structure, Dynamics, and Function using NetworkX.
- Bibliographie complète dans le [rapport](report/rapport-pfe.pdf).

## 9. Contact

**Asma Badreddine** · [GitHub](https://github.com/Asma-111) · [Portfolio](https://asma-111.github.io/asma_portfolio/)
