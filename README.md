# Analyse des performances du modèle

## Contexte

Pour évaluer notre modèle, on a fait le choix de transformer le problème de régression en classification. Concrètement, plutôt que de mesurer l'écart entre le prix prédit et le prix réel en euros, on a découpé les prix en 3 catégories basées sur les quartiles du jeu de test :

- **Bas** : prix < Q1 (25e percentile)
- **Moyen** : prix entre Q1 et Q3
- **Élevé** : prix > Q3 (75e percentile)

Ce découpage nous permet de calculer des métriques classiques de classification (Accuracy, Precision, Recall) plus faciles à lire et à communiquer.

---

## Modèle baseline (V0)

On a d'abord entraîné un XGBoost avec les paramètres par défaut, sans aucune optimisation. L'idée c'était juste d'avoir une base de comparaison honnête avant de toucher aux hyperparamètres.

| Métrique | Score |
|----------|-------|
| Accuracy | 78.18% |
| Precision | 77.43% |
| Recall | 78.18% |

Le modèle se débrouille déjà pas mal pour un baseline. Il reconnaît bien les maisons clairement bon marché ou clairement chères, mais il commence à galérer sur les maisons à prix intermédiaire, et c'est logique, elles sont moins distinctives.

---

## Modèle optimisé (V1) - GridSearchCV

Pour améliorer ça, on a lancé un GridSearchCV sur deux hyperparamètres :

- `n_estimators` : [100, 200, 500]  
- `learning_rate` : [0.1, 0.3, 0.5]

9 combinaisons testées, chacune en cross-validation 3 folds. La métrique d'optimisation choisie : le **MAPE** (erreur relative moyenne entre prix prédit et prix réel).

La meilleure configuration trouvée : **n_estimators = 200, learning_rate = 0.1**

| Métrique | Baseline V0 | Optimisé V1 | Évolution |
|----------|:-----------:|:-----------:|:---------:|
| Accuracy | 78.18% | 85.45% | **+7.27 pts** |
| Precision | 77.43% | 84.91% | **+7.48 pts** |
| Recall | 78.18% | 85.45% | **+7.27 pts** |

Le gain est réel et constant sur toutes les métriques. L'optimisation a surtout aidé sur la **classe "Moyen"**, c'est là où le modèle faisait le plus d'erreurs, et c'est exactement là où on voit la plus grande amélioration.

---

## Ce que la matrice de confusion nous apprend

La matrice de confusion confirme ce qu'on pressentait :

- Les **maisons "Bas" et "Élevé"** sont très bien classées. Le modèle distingue facilement une petite maison sans équipement d'une grande maison en zone privilégiée avec climatisation.
- Les **erreurs restantes sont quasi toutes sur la classe "Moyen"** : quelques maisons à prix intermédiaire sont classées en "Bas" ou "Élevé" et vice-versa. Ce n'est pas vraiment un échec du modèle, c'est le seuil Q1/Q3 qui est un peu arbitraire. Une maison à peine en dessous de Q3 et une à peine au-dessus sont très similaires, le modèle ne peut pas toujours les distinguer.

---

## Ce que la heatmap GridSearch nous apprend

En regardant les résultats de toutes les combinaisons testées, deux choses sautent aux yeux :

1. **Un learning rate faible (0.1) est systématiquement meilleur**, quelle que soit la valeur de n_estimators. Le modèle apprend plus lentement mais plus précisément.
2. **Au-delà de 200 arbres, le gain devient marginal**, passer de 200 à 500 n'améliore presque rien, c'est du temps de calcul pour pas grand-chose sur ce dataset de 545 lignes.

---

## Conclusion

Le modèle V1 (XGBoost optimisé, n_estimators=200, learning_rate=0.1) a été sélectionné comme modèle de production et enregistré dans le Snowflake Model Registry sous le nom `HOUSING_PRICE_PREDICTION / V1`.

Avec une accuracy de **85.45%**, le modèle est capable de classer correctement la grande majorité des biens dans la bonne catégorie de prix. Les erreurs restantes concernent uniquement des cas limites sur la classe intermédiaire, ce qui est attendu et acceptable dans un contexte de prédiction immobilière.

Si on devait aller plus loin, on optimiserait aussi `max_depth` pour contrôler la complexité des arbres, et on créerait peut-être de nouvelles features combinées (ex. un score de confort global) pour aider le modèle à mieux distinguer les maisons de prix moyen.
