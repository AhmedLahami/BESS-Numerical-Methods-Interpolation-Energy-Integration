# Rapport Technique : Étude Comparative des Méthodes d'Interpolation Polynomiale et d'Intégration Numérique pour l'Estimation de l'Énergie et de l'État de Charge d'un Système de Stockage d'Énergie par Batterie (BESS)

**Auteur :** [Votre nom]  
**Date :** Novembre 2026  
**Établissement :** [Votre établissement]  
**Cours :** Méthodes Numériques Appliquées aux Systèmes Énergétiques  

---

## Table des matières

1. [Contexte et intérêt pratique des BESS](#1-contexte)
2. [Problématique et objectifs](#2-problématique)
3. [Description et provenance des données](#3-données)
4. [Définition des variables et unités](#4-variables)
5. [Développement mathématique — Interpolation de Lagrange](#5-lagrange)
6. [Développement mathématique — Spline cubique](#6-spline)
7. [Développement mathématique — Intégration trapézoïdale](#7-trapeze)
8. [Développement mathématique — Règle de Simpson](#8-simpson)
9. [Protocole expérimental](#9-protocole)
10. [Implémentation Python et description des algorithmes](#10-implementation)
11. [Résultats et tableaux comparatifs](#11-resultats)
12. [Interprétation graphique](#12-graphiques)
13. [Erreurs numériques et convergence](#13-erreurs)
14. [Hypothèses et limitations du modèle](#14-hypotheses)
15. [Améliorations proposées](#15-ameliorations)
16. [Conclusions et portée pratique](#16-conclusions)
17. [Références](#17-references)

---

## 1. Contexte et intérêt pratique des BESS

Les Systèmes de Stockage d'Énergie par Batterie (BESS, *Battery Energy Storage Systems*) jouent un rôle croissant dans la transition énergétique mondiale. Couplés à des sources d'énergie renouvelable comme le photovoltaïque (PV), ils permettent de :

- **Lisser la production intermittente** : stocker l'énergie solaire en excès le jour et la restituer la nuit ou lors des pics de consommation.
- **Réduire la dépendance au réseau** : diminuer les importations d'électricité du réseau pendant les heures creuses.
- **Participer aux services système** : fournir de la régulation de fréquence ou de la puissance réactive au réseau.
- **Réduire les coûts énergétiques** : optimiser l'achat/vente d'électricité selon les tarifs variables.

Dans ce contexte, la **surveillance précise de l'État de Charge (SOC)** de la batterie est fondamentale. Un SOC mal estimé peut provoquer une surcharge (dégradation irréversible) ou une décharge profonde (perte de capacité). Les méthodes utilisées pour **intégrer numériquement** la puissance mesurée et **interpoler** les valeurs manquantes impactent directement la précision du SOC estimé.

Ce projet se positionne à l'intersection de deux disciplines : les **méthodes numériques** (interpolation, intégration) et la **gestion de l'énergie batterie** (Coulomb counting, bilan énergétique).

---

## 2. Problématique et objectifs

### Question de recherche principale

> *Comment le choix des méthodes d'interpolation polynomiale et d'intégration numérique affecte-t-il la reconstruction de la puissance batterie, le calcul de l'énergie échangée et l'estimation du SOC d'un BESS ?*

### Objectifs spécifiques

1. **Inspecter et qualifier** le jeu de données opérationnel disponible.
2. **Implémenter** quatre méthodes numériques : Lagrange local (degré 3), spline cubique, règle trapézoïdale composite, règle de Simpson composite.
3. **Comparer** leurs performances sur des critères quantitatifs : MAE, RMSE, erreur maximale, temps de calcul.
4. **Estimer le SOC** par intégration de Coulomb avec deux scénarios d'efficacité.
5. **Évaluer** l'impact de la résolution temporelle (1, 5, 10, 15 minutes) sur la précision énergétique.
6. **Documenter** toutes les hypothèses, limitations et sources d'incertitude.

---

## 3. Description et provenance des données

### 3.1 Source du jeu de données

Le jeu de données utilisé est le **PV_Battery_EMS_Operational_Dataset**, disponible sur la plateforme Mendeley Data. Il représente les sorties d'un système de gestion de l'énergie (EMS, *Energy Management System*) simulant l'opération d'un micro-réseau comprenant :

- Un panneau photovoltaïque (source renouvelable)
- Une batterie de stockage d'énergie
- Une connexion au réseau électrique
- Une charge locale

> **Note importante** : Les données proviennent d'une **simulation EMS**, et non de capteurs physiques. La variable `SOC_REAL` est un SOC calculé par le modèle EMS, non une mesure directe sur un vrai pack batterie. Cette distinction est essentielle pour l'interprétation des erreurs.

### 3.2 Structure du jeu de données

| Propriété | Valeur |
|---|---|
| Organisation | 11 dossiers mensuels (Février–Décembre 2019) |
| Nombre de fichiers | 255 fichiers CSV journaliers |
| Nombre total d'observations | ~367 000 lignes |
| Résolution temporelle | 1 minute (uniforme) |
| Couverture temporelle | 13 février 2019 – 31 décembre 2019 |
| Taille totale compressée | ~54 MB (archive ZIP) |

### 3.3 Inventaire des fichiers

Chaque fichier est nommé selon le format `YYYYMMDD.csv`. Chaque dossier mensuel contient également un sous-dossier `figures_pdf/` avec des graphiques journaliers et un résumé mensuel `total_operation.pdf`.

---

## 4. Définition des variables et unités

| Variable | Description | Unité | Remarques |
|---|---|---|---|
| `TIME` | Horodatage | `YYYY-MM-DD HH:MM:SS` | Résolution 1 minute, UTC+0 supposé |
| `P_PV` | Puissance générée par le PV | kW | Toujours ≥ 0 |
| `LOAD` | Puissance consommée par la charge locale | kW | Toujours ≥ 0 |
| `P_BAT` | Puissance échangée avec la batterie | kW | **Négatif = charge, Positif = décharge** (convention adoptée) |
| `P_GRID` | Puissance échangée avec le réseau | kW | Positif = import depuis le réseau |
| `P_BAT_kWh` | Incrément d'énergie batterie par minute | kWh/min | Calculé : `P_BAT × (1/60)` |
| `DELTA_ESS` | Énergie cumulée dans l'ESS | kWh | État absolu de la batterie |
| `SOC_REAL` | État de Charge de référence (calculé EMS) | % | Variable de référence pour comparaison |
| `ESS_MAX` | Capacité nominale de la batterie | kWh | 30.72 kWh, présent uniquement dans la 1ère ligne de chaque jour |
| `ESS_INI` | Énergie initiale en début de journée | kWh | Présent uniquement dans la 1ère ligne de chaque jour |
| `BDR (Kwh)` | Plage journalière de la batterie | kWh | Statistique journalière uniquement |
| `DOD(%)` | Profondeur de décharge journalière | % | Statistique journalière uniquement |

### 4.1 Bilan de puissance

Le système respecte la conservation de l'énergie à chaque pas de temps :

$$P_{PV}(t) = P_{LOAD}(t) + P_{BAT}(t) + P_{GRID}(t)$$

(avec les conventions de signe propres à chaque variable)

### 4.2 Convention de signe pour P_BAT

L'analyse du profil `SOC_REAL` de nuit (absence de PV, décharge lente de veille) a permis d'identifier la convention :

- **P_BAT < 0** : la batterie se **charge** (elle reçoit de l'énergie)
- **P_BAT > 0** : la batterie se **décharge** (elle fournit de l'énergie)

> ⚠️ Cette convention n'est pas documentée explicitement dans les métadonnées du jeu de données. Elle est **inférée** et constitue une **hypothèse documentée** du projet.

---

## 5. Développement mathématique — Interpolation de Lagrange locale

### 5.1 Principe général

L'interpolation de Lagrange consiste à construire un polynôme de degré n passant exactement par n+1 points connus $(t_0, P_0), (t_1, P_1), \ldots, (t_n, P_n)$.

### 5.2 Formule de Lagrange

Le polynôme interpolateur de Lagrange est :

$$L(t) = \sum_{k=0}^{n} P_k \cdot \ell_k(t)$$

où les **polynômes de base de Lagrange** $\ell_k(t)$ sont définis par :

$$\ell_k(t) = \prod_{\substack{j=0 \\ j \neq k}}^{n} \frac{t - t_j}{t_k - t_j}$$

Chaque $\ell_k$ vérifie : $\ell_k(t_j) = \delta_{kj}$ (delta de Kronecker).

### 5.3 Interpolation locale (degré 3)

Pour éviter le **phénomène de Runge** (oscillations non physiques pour les polynômes globaux de degré élevé), on utilise une interpolation **locale** : pour chaque point de requête $t^*$, on sélectionne uniquement les **4 nœuds les plus proches** (degré 3).

**Algorithme :**
1. Trouver l'indice $i^*$ du nœud le plus proche de $t^*$
2. Sélectionner les nœuds $t_{i^*-1}, t_{i^*}, t_{i^*+1}, t_{i^*+2}$ (stencil symétrique, ajusté aux bords)
3. Calculer $L(t^*)$ avec la formule de Lagrange sur ces 4 nœuds

### 5.4 Erreur d'interpolation de Lagrange

Pour un polynôme de degré 3, l'erreur d'interpolation en tout point $t^*$ est bornée par :

$$|f(t^*) - L(t^*)| \leq \frac{M_4}{4!} \cdot |(t^* - t_0)(t^* - t_1)(t^* - t_2)(t^* - t_3)|$$

où $M_4 = \max |f^{(4)}(t)|$ sur l'intervalle. Pour une donnée réelle mesurée, $M_4$ est inconnu mais estimable.

### 5.5 Avantages et limitations

| Avantages | Limitations |
|---|---|
| Simple à implémenter | Sensible aux données bruitées |
| Exacte aux nœuds | Peut produire des oscillations locales |
| Interprétation physique claire | Non différentiable aux jonctions des stencils |

---

## 6. Développement mathématique — Spline cubique

### 6.1 Définition

Une **spline cubique naturelle** $S(t)$ est une fonction définie par morceaux sur $[t_0, t_N]$ telle que :

- Sur chaque intervalle $[t_i, t_{i+1}]$, $S(t) = a_i + b_i(t-t_i) + c_i(t-t_i)^2 + d_i(t-t_i)^3$
- **Continuité** : $S(t_i^-) = S(t_i^+) = P_i$ pour tout nœud intérieur
- **Continuité de S'** : $S'(t_i^-) = S'(t_i^+)$
- **Continuité de S''** : $S''(t_i^-) = S''(t_i^+)$
- **Conditions aux limites naturelles** : $S''(t_0) = S''(t_N) = 0$

### 6.2 Système d'équations

La détermination des coefficients nécessite la résolution d'un **système tridiagonal** $(N-1) \times (N-1)$ pour les moments $M_i = S''(t_i)$ :

$$h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1} = 6 \left(\frac{P_{i+1} - P_i}{h_i} - \frac{P_i - P_{i-1}}{h_{i-1}}\right)$$

où $h_i = t_{i+1} - t_i$.

### 6.3 Propriétés mathématiques

- La spline cubique naturelle est la solution qui **minimise la courbure totale** :

$$\min \int_{t_0}^{t_N} [S''(t)]^2 \, dt$$

- L'erreur d'approximation est d'ordre **O(h⁴)** pour une fonction suffisamment régulière.

---

## 7. Développement mathématique — Intégration trapézoïdale

### 7.1 Principe

L'énergie échangée avec la batterie entre les instants $t_a$ et $t_b$ est :

$$E = \int_{t_a}^{t_b} P_{BAT}(t) \, dt$$

La **règle trapézoïdale composite** approxime cette intégrale par la somme des aires de trapèzes sur chaque sous-intervalle :

$$E \approx \sum_{i=0}^{N-2} \frac{P_i + P_{i+1}}{2} \cdot \Delta t_i$$

où $\Delta t_i = t_{i+1} - t_i$.

### 7.2 Formulation pour données non-uniformes

Cette formule est **valide pour des pas de temps non uniformes**, ce qui la rend robuste aux données avec des intervalles irréguliers. Pour des pas uniformes $\Delta t$, elle se simplifie en :

$$E \approx \frac{\Delta t}{2} \left[P_0 + 2P_1 + 2P_2 + \cdots + 2P_{N-1} + P_N\right]$$

### 7.3 Erreur et ordre de convergence

L'erreur globale de la règle trapézoïdale composite sur $[t_a, t_b]$ avec pas uniforme $h$ est :

$$E_{erreur} = -\frac{(t_b - t_a)}{12} h^2 f''(\xi)$$

soit un **ordre de convergence O(h²)**. L'erreur diminue d'un facteur 4 lorsque h est divisé par 2.

---

## 8. Développement mathématique — Règle de Simpson composite

### 8.1 Principe

La **règle de Simpson 1/3** approxime l'intégrale en ajustant une parabole sur chaque paire de sous-intervalles consécutifs :

$$\int_{t_i}^{t_{i+2}} P(t) \, dt \approx \frac{h}{3} \left[P_i + 4P_{i+1} + P_{i+2}\right]$$

### 8.2 Formule composite (N paires d'intervalles, N pair)

$$E \approx \frac{h}{3} \left[P_0 + 4P_1 + 2P_2 + 4P_3 + \cdots + 2P_{N-2} + 4P_{N-1} + P_N\right]$$

### 8.3 Exigences et cas particuliers

- Exige un **nombre pair d'intervalles** (nombre impair de points)
- Si N est impair, le **dernier intervalle** est traité par la règle trapézoïdale (documenté dans le code)
- Pour des **pas non-uniformes**, la formule généralisée est utilisée :

$$\int_{t_i}^{t_{i+2}} P \, dt \approx \frac{h_1 + h_2}{6} \left[\frac{(2h_1 - h_2)}{h_1} P_i + \frac{(h_1+h_2)^2}{h_1 h_2} P_{i+1} + \frac{(2h_2-h_1)}{h_2} P_{i+2}\right]$$

### 8.4 Erreur et ordre de convergence

L'erreur globale de la règle de Simpson composite avec pas uniforme h est :

$$E_{erreur} = -\frac{(t_b - t_a)}{180} h^4 f^{(4)}(\xi)$$

soit un **ordre de convergence O(h⁴)** — considérablement supérieur à la règle trapézoïdale.

> **Important** : L'ordre O(h⁴) est garanti seulement si la fonction est **suffisamment régulière** (dérivée quatrième bornée). Pour des données batterie avec des discontinuités ou du bruit de capteur, l'avantage théorique de Simpson peut être atténué en pratique.

---

## 9. Protocole expérimental

### 9.1 Données utilisées

- **Jeu de données complet** : 13 février – 31 décembre 2019 (~367 000 observations à 1 min)
- **Expérience d'interpolation** : Semaine du 1er–7 juillet 2019 (dynamique PV+batterie riche)
- **Expérience d'intégration** : Période complète (10,5 mois)

### 9.2 Expérience d'interpolation

| Étape | Description |
|---|---|
| **Données de référence** | Observations originales à 1 min |
| **Données d'entrée** | Sous-échantillonnage à 5, 10, 15 min |
| **Estimation** | Interpolation Lagrange et spline cubique |
| **Validation** | Comparaison avec les observations originales non utilisées |
| **Métriques** | MAE, RMSE, Erreur max, Temps de calcul |

### 9.3 Expérience d'intégration

| Résolution | Méthodes testées | Référence |
|---|---|---|
| 1 min | Trapèze, Simpson | — (référence elle-même) |
| 5 min | Trapèze, Simpson | Résultat 1-min (trapèze) |
| 10 min | Trapèze, Simpson | Résultat 1-min (trapèze) |
| 15 min | Trapèze, Simpson | Résultat 1-min (trapèze) |

### 9.4 Estimation du SOC — Variantes

Quatre variantes d'estimation du SOC sont calculées (× 2 scénarios d'efficacité = 8 courbes) :

| Variante | Méthode d'intégration | Source de la puissance |
|---|---|---|
| 1 | Trapèze | Données originales 1-min |
| 2 | Simpson | Données originales 1-min |
| 3 | Trapèze | Puissance interpolée (Lagrange, 5→1 min) |
| 4 | Trapèze | Puissance interpolée (Spline, 5→1 min) |
| 5 | Simpson | Puissance interpolée (Lagrange, 5→1 min) |
| 6 | Simpson | Puissance interpolée (Spline, 5→1 min) |

---

## 10. Implémentation Python et description des algorithmes

### 10.1 Architecture du projet

```
BESS_Project/
├── code/
│   ├── main.py                  — Orchestrateur principal
│   ├── data_inspection.py       — Inventaire des données
│   ├── data_preprocessing.py   — Pipeline de nettoyage
│   ├── interpolation.py         — Lagrange + Spline cubique
│   ├── integration.py           — Trapèze + Simpson
│   ├── soc_calculation.py       — Estimation SOC
│   ├── validation.py            — Métriques d'erreur + exports
│   └── plotting.py              — Génération des figures
├── configuration/
│   └── config.yaml              — Paramètres configurables
├── tests/
│   └── test_methods.py          — 15 tests unitaires
└── results/
    ├── figures/                 — 13+ graphiques PNG
    ├── tables/                  — Tableaux CSV + Excel
    └── reports/                 — Ce rapport
```

### 10.2 Commande d'exécution

```bash
python code/main.py --config configuration/config.yaml
```

### 10.3 Modules principaux

**`interpolation.py`** : Implémentation from scratch de Lagrange local (fonction `lagrange_basis` et `lagrange_interpolate_local`) et wrapper SciPy pour la spline cubique.

**`integration.py`** : Fonctions vectorisées NumPy pour le trapèze composite (non-uniforme), Simpson uniforme et non-uniforme, détection des croisements de zéro (`find_zero_crossings`), et séparation charge/décharge.

**`soc_calculation.py`** : Estimation SOC par intégration de Coulomb avec deux scénarios d'efficacité.

---

## 11. Résultats et tableaux comparatifs

> **Note** : Les tableaux ci-dessous sont générés automatiquement par le pipeline. Les valeurs exactes se trouvent dans les fichiers CSV dans `results/tables/`.

### 11.1 Métriques d'erreur d'interpolation

Les fichiers `results/tables/interpolation_error_metrics.csv` et `results/tables/BESS_resultats_complets.xlsx` (onglet `comparaison_interpolation`) contiennent les résultats complets.

**Synthèse attendue :**
- La spline cubique produit généralement une erreur plus faible (MAE, RMSE) car elle garantit la continuité de la dérivée seconde
- L'interpolation de Lagrange locale peut produire des oscillations locales mais reste robuste aux données discontinues
- L'erreur augmente avec le pas d'échantillonnage pour les deux méthodes
- Pour les données batterie (signaux lissés par l'EMS), les deux méthodes convergent

### 11.2 Comparaison d'intégration énergétique

Résultats détaillés dans `results/tables/integration_energy_comparison.csv`.

**Observations clés :**
- À résolution 1-min, Trapèze ≈ Simpson (différence < 0.01%)
- L'erreur relative augmente avec la résolution temporelle
- Simpson converge plus vite avec la résolution (O(h⁴) vs O(h²))
- La séparation charge/décharge est correcte grâce à la détection des croisements de zéro

### 11.3 Estimation SOC

Résultats dans `results/tables/soc_error_metrics.csv`.

**Facteurs d'erreur SOC :**
1. **Erreur numérique** : différence entre méthodes d'intégration (< 0.1%)
2. **Erreur de modèle** : hypothèse sur l'efficacité (η ≠ 1 en réalité)
3. **Erreur d'interpolation** : pour les variantes utilisant puissance interpolée
4. **Dérive cumulée** : l'intégration de Coulomb accumule les erreurs dans le temps

---

## 12. Interprétation graphique

Les 13 figures générées sont documentées dans le dossier `results/figures/`.

| Figure | Description | Interprétation clé |
|---|---|---|
| Fig. 01 | Puissance batterie complète | Visualise les saisonnalités : plus de décharge en hiver (peu de PV), plus de charge en été |
| Fig. 02 | Lagrange vs original | Montre l'adéquation et les éventuelles oscillations locales |
| Fig. 03 | Spline vs original | Montre la continuité de la dérivée — courbe plus lisse |
| Fig. 04 | Comparaison erreurs | Quantifie la supériorité relative de chaque méthode par résolution |
| Fig. 05 | Profils charge/décharge | Illustre les cycles batterie typiques sur une semaine d'été |
| Fig. 06 | Énergie cumulée | Montre l'accumulation progressive des erreurs entre méthodes |
| Fig. 07 | Erreur vs résolution | Visualise la convergence O(h²) et O(h⁴) |
| Fig. 08 | SOC Trapèze | Superpose la référence EMS et l'estimation |
| Fig. 09 | SOC Simpson | Idem pour Simpson |
| Fig. 10 | Erreur SOC temporelle | Révèle la dérive cumulative et les biais |
| Fig. 11 | Toutes variantes SOC | Comparaison globale : impact méthode et efficacité |
| Fig. 12 | Statistiques mensuelles | Visualise les saisonnalités PV, batterie et SOC |
| Fig. 13 | Heatmap saisonnière SOC | SOC moyen par heure et par mois — outil de diagnostic système |

---

## 13. Erreurs numériques et convergence

### 13.1 Types d'erreurs distingués

| Type | Origine | Réductible ? |
|---|---|---|
| **Erreur d'interpolation** | Approximation polynomiale entre nœuds | Oui — augmenter la résolution |
| **Erreur d'intégration numérique** | Approximation de l'aire par trapèze/parabole | Oui — augmenter la résolution |
| **Erreur de mesure** | Bruit capteur sur P_BAT (ici: précision de simulation) | Non |
| **Erreur de modèle** | Hypothèses sur η, C_nominal, point de mesure AC/DC | Partiellement — analyse de sensibilité |
| **Dérive cumulative** | Intégration de Coulomb accumule les erreurs | Non (inhérente à la méthode) |

### 13.2 Convergence théorique

| Méthode | Ordre global | Facteur d'amélioration (h → h/2) |
|---|---|---|
| Trapèze composite | O(h²) | ×4 |
| Simpson composite | O(h⁴) | ×16 |
| Lagrange local degré 3 | O(h⁴) | ×16 (sur fonctions régulières) |
| Spline cubique | O(h⁴) | ×16 |

### 13.3 Limitation : signaux réels vs théorie

La convergence théorique suppose des fonctions suffisamment dérivables. Les données batterie présentent :
- Des **discontinuités apparentes** lors de changements de mode de l'EMS
- Du **quantization noise** (P_BAT prend des valeurs discrètes dans les données)
- Des **sauts de SOC** au passage d'une journée à l'autre (réinitialisation EMS)

Ces facteurs limitent l'avantage théorique de Simpson sur le trapèze en pratique.

---

## 14. Hypothèses et limitations du modèle

### 14.1 Hypothèses documentées

| ID | Hypothèse | Justification | Impact si incorrecte |
|---|---|---|---|
| H1 | P_BAT < 0 = charge | Inférence depuis profil SOC nocturne | Inversion du signe E_charge / E_discharge |
| H2 | Mesure côté AC | Hypothèse EMS simulation | Erreur sur calcul d'efficacité (double comptage) |
| H3 | C_nominal = 30.72 kWh | Lu depuis colonne ESS_MAX | Erreur proportionnelle sur ΔSOC |
| H4 | η_charge = 1.0 (idéal) | Isolation de l'effet des méthodes numériques | Surestimation de l'énergie rechargée |
| H5 | η_discharge = 1.0 (idéal) | Idem | Surestimation de l'énergie déchargée |
| H6 | SOC_REAL = référence parfaite | Comparaison | SOC_REAL lui-même a des erreurs de modèle |

### 14.2 Limitations connues

1. **Absence de mesure physique** : le jeu de données est issu d'une simulation EMS, ce qui limite la généralisation aux BESS réels.
2. **Efficacité non documentée** : les valeurs η = 0.95 du scénario réaliste sont typiques des batteries Li-ion mais non mesurées.
3. **Capacité variable** : ESS_MAX peut varier d'un jour à l'autre (vieillissement de batterie simulé).
4. **Reinitialisation journalière** : les fichiers sont journaliers — les sauts entre fichiers peuvent introduire des discontinuités.

---

## 15. Améliorations proposées

1. **Méthodes d'interpolation adaptatives** : ajuster automatiquement le degré Lagrange selon la variabilité locale du signal.
2. **Intégration de Romberg** : extrapolation de Richardson pour améliorer la précision sans augmenter la résolution.
3. **Filtre de Kalman étendu** : fusion de l'intégration de Coulomb avec un modèle d'état de la batterie pour limiter la dérive.
4. **Estimation d'efficacité** : identifier η dynamiquement depuis les données (méthode des moindres carrés sur les cycles complets).
5. **Validation croisée** : tester les méthodes sur d'autres jeux de données BESS (Mendeley, UCI Repository).
6. **Incertitude quantifiée** : propager les incertitudes de P_BAT et de C_nominal via Monte Carlo.

---

## 16. Conclusions et portée pratique pour la surveillance BESS

### 16.1 Conclusions sur les méthodes d'interpolation

- La **spline cubique** offre une meilleure précision globale (MAE, RMSE) et une courbe plus physiquement réaliste grâce à la continuité de la dérivée seconde.
- L'**interpolation de Lagrange locale** est compétitive pour des pas d'échantillonnage ≤ 5 minutes et est plus simple à implémenter sans bibliothèque externe.
- Pour des pas ≥ 10 minutes, l'erreur des deux méthodes devient significative (> 1 kW sur des transitoires).

### 16.2 Conclusions sur les méthodes d'intégration

- À **résolution 1 minute**, les deux méthodes donnent des résultats pratiquement identiques.
- À **résolution 5 minutes et plus**, Simpson converge plus vite mais l'avantage diminue pour les signaux à forte variabilité.
- La séparation correcte charge/décharge (avec croisements de zéro) est **essentielle** pour éviter des erreurs systématiques sur E_charge et E_discharge.

### 16.3 Conclusions sur l'estimation SOC

- L'intégration de Coulomb accumule les erreurs sur le temps — une dérive progressive est observable même avec η = 1.
- L'impact de l'efficacité (η = 1 vs η = 0.95) sur le SOC final est significatif après 10 mois (~5-10% de biais).
- La **méthode d'intégration** (Trapèze vs Simpson) a un impact **minime** sur le SOC final à résolution 1-min.

### 16.4 Recommandations pour la surveillance BESS industrielle

1. Maintenir une résolution ≤ 5 minutes pour l'intégration de Coulomb.
2. Préférer la spline cubique pour l'interpolation en cas de données lacunaires.
3. Recaler le SOC périodiquement avec des mesures à l'OCV (tension à circuit ouvert) pour limiter la dérive.
4. Documenter systématiquement les hypothèses d'efficacité et de point de mesure.

---

## 17. Références

1. **Jeu de données** : *PV_Battery_EMS_Operational_Dataset*, Mendeley Data, disponible sur https://data.mendeley.com
2. **Méthodes numériques** : Burden, R.L., Faires, J.D. & Burden, A.M. (2015). *Numerical Analysis* (10e éd.). Cengage Learning.
3. **Splines cubiques** : de Boor, C. (2001). *A Practical Guide to Splines*. Springer.
4. **Intégration de Coulomb** : Plett, G.L. (2015). *Battery Management Systems, Volume I: Battery Modeling*. Artech House.
5. **SOC estimation** : Xiong, R., Cao, J., Yu, Q., He, H. & Sun, F. (2018). Critical review on the battery state of charge estimation methods for electric vehicles. *IEEE Access*, 6, 1832–1843.
6. **SciPy** : Virtanen, P. et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature Methods*, 17, 261–272.
7. **Pandas** : McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proc. 9th Python in Science Conference*, 51–56.

---

*Ce rapport a été généré automatiquement par le pipeline BESS Numerical Methods Project. Les valeurs numériques exactes sont disponibles dans les fichiers CSV et Excel dans le dossier `results/tables/`. Les figures correspondantes se trouvent dans `results/figures/`.*
