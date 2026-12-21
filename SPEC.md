# SPEC.md — Fire Follows the Wind

**Wind-Equivariant Networks with Differentiable Huygens Propagation for Wildfire Spread Prediction**

---

## 1. Contexte et métadonnées académiques

* **Cours :** 3A-MDS-E2-DL (Deep Learning) — CentraleSupélec / Université Paris-Saclay (2026-2027).
* **Groupe :** 2 personnes.
* **Jalons impératifs :**
  * **3 décembre 2026 :** inscription du titre et du groupe (fait).
  * **28 décembre 2026 :** dépôt du PDF du poster.
  * **5 janvier 2027 (13h45–17h00) :** soutenance poster (Terrasse Michelin, bâtiment Eiffel).
  * **31 janvier 2027 :** rendu final (rapport de 5 pages max., code propre, poster, vidéo de 5 min).

---

## 2. Problématique et hypothèse scientifique

* **Tâche :** à partir du feu d'aujourd'hui, du relief, de la végétation et de la météo, prédire le masque binaire du feu du lendemain (segmentation pixel par pixel).
* **Manque visé :** un CNN standard
  1. traite le vent comme deux canaux scalaires indépendants et ignore que la physique ne change pas quand on tourne la carte ;
  2. réapprend la propagation à partir de zéro, alors que son principe est connu (Huygens).
* **Hypothèse :** imposer ces deux connaissances dans l'architecture (symétrie du vent et propagation physique) rend le modèle plus économe en données, plus robuste et interprétable.
* **Positionnement honnête :** les outils opérationnels (Technosylva/FireSim chez CAL FIRE, FireWatch en France) sont des simulateurs physiques fins, à quelques dizaines de mètres et à l'heure près. Notre jeu de données (1 km, 1 jour) est un **banc d'essai de recherche**. La contribution est **méthodologique** : des briques d'architecture qui rendent crédibles les modèles de substitution (émulateurs) des simulateurs, qui sont des centaines de fois plus rapides et permettent de lancer des ensembles de simulations pour estimer l'incertitude.

---

## 3. Données

### 3.1 Jeu de données principal : Next Day Wildfire Spread (NDWS)

* **Source :** Huot et al., IEEE TGRS 2022 — https://arxiv.org/abs/2112.02447
* **Téléchargement :** Kaggle — https://www.kaggle.com/fantineh/next-day-wildfire-spread (format TFRecord).
* **Échantillon :** patch de 64×64 pixels, environ 1 km par pixel.
* **Volume :** environ 15 000 échantillons d'entraînement, validation et test en proportion 8:1:1.
* **Cible :** `FireMask` (feu du lendemain). **Les pixels à −1 sont inconnus : à exclure de la perte ET des métriques.**
* **12 canaux d'entrée** (noms de clés TFRecord à vérifier dans le fichier téléchargé) :

| Clé | Variable | Type pour l'architecture A |
|---|---|---|
| `elevation` | relief | scalaire |
| `th` | direction du vent (GRIDMET, 4 km) | → vecteur (u, v) |
| `vs` | vitesse du vent, m/s (GRIDMET, 4 km) | → vecteur (u, v) |
| `tmmn`, `tmmx` | températures min. / max. | scalaire |
| `sph` | humidité spécifique | scalaire |
| `pr` | précipitations | scalaire |
| `pdsi` | indice de sécheresse de Palmer | scalaire |
| `erc` | Energy Release Component (indice de danger) | scalaire |
| `NDVI` | végétation | scalaire |
| `population` | densité de population | scalaire |
| `PrevFireMask` | feu du jour J | scalaire (état initial m₀ du module B) |

### 3.2 Conversion du vent (CRITIQUE)

GRIDMET fournit `wind_from_direction` en **degrés dans le sens horaire depuis le nord**. L'angle indique **d'où vient** le vent (convention météo). Le vecteur qui pointe là où le vent pousse le feu est :

```python
theta = np.deg2rad(th)
u = -vs * np.sin(theta)   # composante vers l'est
v = -vs * np.cos(theta)   # composante vers le nord
# En coordonnées image (ligne 0 = nord, axe vertical vers le bas) : dy = -v
```

* Convertir en (u, v) **avant** toute normalisation. Ne jamais normaliser un angle comme un nombre ordinaire.
* **Contrôle de cohérence obligatoire :** afficher (u, v) en flèches par-dessus `PrevFireMask` et `FireMask` sur une dizaine d'exemples. Le feu doit s'étendre plutôt dans le sens des flèches.
* Normaliser (u, v) par un **seul** facteur d'échelle commun aux deux composantes (pas de moyenne ou d'écart-type par composante), sinon l'équivariance est cassée.
* Limite à signaler dans le rapport : le vent est une moyenne journalière à 4 km, donc presque uniforme sur un patch de 64 km.

### 3.3 Jeu de données synthétique (validation du module B)

Générer des feux avec un automate cellulaire dont la **vraie carte de vitesse R\*(x)** et la vraie anisotropie sont connues (vent uniforme aléatoire, relief aléatoire lisse). Le but est de vérifier que le modèle B retrouve R\* (corrélation entre R appris et R\*). C'est aussi le pont avec l'usage réel comme émulateur de simulateur.

---

## 4. Modèles

### 4.0 Baselines

1. **Persistance :** feu de demain = `PrevFireMask` (plancher souvent difficile à battre).
2. **U-Net standard** (~1–2 M paramètres).
3. **U-Net + augmentation D4** (rotations de 90° et miroirs aléatoires). **Attention :** lors d'une rotation ou d'un miroir, il faut aussi transformer le vecteur (u, v), sinon le vent pointe dans la mauvaise direction.

### 4.1 Contribution A : U-Net équivariant au vent (D4)

Contrainte imposée par l'architecture, pour tout g du groupe D4 :

$$f\big(\rho_{\text{in}}(g)\,x\big) = \rho_{\text{out}}(g)\,f(x) \qquad \forall g \in D_4$$

* **Implémentation maison en PyTorch pur** (pas de bibliothèque externe type `escnn`), sur le principe des G-CNN (Cohen & Welling 2016) pour le groupe D4 (rotations de 90° et miroirs, 8 éléments). Objectif : maîtriser toute la structure et n'avoir aucune dépendance difficile à installer.
* Types d'entrée : 10 champs **scalaires** (représentation triviale) + 1 champ **vectoriel** (u, v) (représentation standard : rotation et miroir agissent sur (u, v) par une matrice 2×2).
* **Couche d'entrée (lifting) :** un seul filtre appris W ; pour chacun des 8 éléments g, on convolue avec le filtre transformé g·W (`rot90` / `flip` spatiaux, et en plus mélange des deux canaux du vent par la matrice 2×2 de g). La sortie a 8 sous-canaux par canal, un par élément du groupe (représentation régulière).
* **Couches cachées (convolutions de groupe) :** même principe ; transformer le filtre revient à le tourner ou le retourner spatialement **et** à permuter ses 8 sous-canaux selon la table de multiplication de D4. Moins de canaux qu'un U-Net classique (chaque canal compte 8 fois) pour garder un nombre de paramètres comparable.
* Non-linéarités ponctuelles (ReLU) : équivariantes telles quelles. Normalisation : statistiques partagées sur les 8 sous-canaux d'un même canal.
* Sous-échantillonnage et sur-échantillonnage : pooling 2×2 et suréchantillonnage ×2 sont **exactement** équivariants sur une grille de taille paire (64 → 32 → 16 → 8), de même que les convolutions à noyau impair avec padding « same ». Pas besoin d'antialiasing pour D4.
* Sortie : 1 champ scalaire (logit du feu), obtenu par moyenne sur les 8 sous-canaux. Pour le module B, un champ vectoriel w s'obtient par w = Σ_g ρ(g)·e₁·f_g, équivariant par construction.
* Les conventions (sens de rotation, action sur (u, v)) sont fixées une fois dans un module commun et **vérifiées par le test d'équivariance** f(g·x) ≈ g·f(x) sur les 8 éléments, pas supposées.
* Point théorique à discuter : la pente n'est pas une entrée. Le gradient du relief calculé par le réseau est automatiquement équivariant.
* Le modèle est un `torch.nn.Module` standard : aucune étape d'export n'est nécessaire pour l'inférence.
* Baseline complémentaire possible : symétrisation d'un U-Net quelconque, f_sym(x) = 1/8 · Σ_g g⁻¹·f(g·x) (exactement équivariant, mais 8 fois plus coûteux et sans partage de poids).

### 4.2 Contribution B : front de feu différentiable (Huygens)

L'encodeur (A) ne prédit pas le masque. Il prédit des **champs physiques** :

* `R(x) ≥ 0` : vitesse locale de propagation (softplus) ;
* `a_d(x)` : facteur d'anisotropie pour chacune des 8 directions voisines d, construit à partir d'un champ vectoriel équivariant prédit w(x) (par ex. a_d = exp(κ · ⟨w(x), −d̂⟩)).

Un module **sans paramètres appris** propage ensuite le feu en K pas (K = 16 : 86 % des allumages de la validation sont à moins de 16 pixels du feu de la veille, contre 67 % pour K = 8), avec m₀ = `PrevFireMask` :

$$m_{k+1}(x) = 1 - \big(1 - m_k(x)\big) \prod_{d \in \mathcal{N}_8} \big(1 - m_k(x+d)\, p_d(x)\big), \qquad p_d(x) = 1 - e^{-\Delta t\, R(x)\, a_d(x)}$$

* Sortie : m_K = probabilité de feu le lendemain. Tout est différentiable, donc entraînable de bout en bout.
* Si R et a viennent de l'encodeur équivariant et que le voisinage N₈ est symétrique, le modèle complet reste équivariant à D4.
* Interprétation : version discrète du principe de Huygens. À la limite des petits pas, le temps d'arrivée suit approximativement une équation eikonale anisotrope, et le front prend une forme d'ellipse étirée dans le sens du vent.
* Implémentation : 8 décalages (`torch.roll` avec masque de bord, ou `F.pad` + découpage), produit en espace log pour la stabilité numérique : log ∏(1 − ·) = Σ log1p(−·).
* Ajouter un terme `m_K ← max(m_K, ε·m₀)` n'est **pas** nécessaire : la formule garde déjà m croissant. En revanche, les feux s'éteignent aussi dans les données (pixels en feu à J, éteints à J+1). Prévoir une **extinction** apprise en option : m_K ← m_K · (1 − e(x)), avec e(x) ∈ [0, 1] prédit par l'encodeur.
* Figure clé du poster : carte R(x) apprise, superposée au vent et au relief.

---

## 5. Protocole expérimental

### 5.1 Comparaisons principales

| Modèle | Ce qu'il teste |
|---|---|
| Persistance | plancher |
| U-Net | référence CNN |
| U-Net + augmentation D4 | symétrie apprise par les données |
| U-Net équivariant (A) | symétrie imposée |
| A + propagation (B) | symétrie + physique |
| (option) U-Net + propagation (B sans A) | apport de la physique seule |

### 5.2 Ablations

* **Fraction de données :** 10 %, 25 %, 100 % du jeu d'entraînement × 3 graines aléatoires. Hypothèse : l'écart en faveur de A et B grandit quand les données manquent.
* **Budget d'entraînement :** 30 epochs, portées à au moins 1740 pas d'optimisation (`train.min_steps`), soit 76 epochs à 10 % : sinon les petites fractions seraient comparées avant convergence (meilleure epoch entre 22 et 30 sur 30 dès 25 % dans la comparaison des pertes). AdamW, taux d'apprentissage 1e-3 décroissant en cosinus jusqu'à 0 au fil des pas. Biais initial de la tête de `unet` et `equi` à −3,4, la meilleure prédiction constante pour la perte (taux de feu de 1,1 % sur l'entraînement). De même, l'extinction des modèles Huygens part de e = 0,75 (`model.e_init`) au lieu de 0,1 : 74 % des pixels en feu à J sont éteints à J+1, et avec 0,1 la perte initiale de validation valait 0,41 contre 0,17 pour `unet` (0,31 avec 0,75). Le reste de l'écart est structurel : 12 % des pixels en feu de la validation sont hors de portée de la propagation (logit borné à −30, environ la moitié de la perte initiale, sans gradient).
* **Module B :** K ∈ {8, 16, 32} (`configs/ablation_k.yaml`, `unet_huygens` à 100 %, 3 graines) ; avec et sans extinction. Part des pixels en feu à J+1 à moins de K pixels du feu de J, donc atteignables par la propagation (validation) : 73 % pour K = 8, 89 % pour K = 16, environ 98 % pour K = 32. K = 4 ne servirait qu'à montrer qu'un modèle bridé d'office est moins bon.
* **Test d'équivariance :** appliquer les 8 transformations de D4 aux entrées de test et mesurer l'écart entre les sorties. Il doit être ≈ 0 (erreur d'arrondi) pour A et A+B, et non nul pour le U-Net augmenté.
* **Synthétique :** corrélation entre R appris et R\*.

### 5.3 Métriques

* AUC-PR (métrique principale, classes très déséquilibrées), F1 et IoU sur la classe feu, au seuil optimisé sur la validation.
* **Pixels −1 exclus partout.**
* Les mêmes métriques sur les **seuls pixels qui changent d'état** entre J et J+1, pour ne pas récompenser la persistance.
* Optionnel : calibration (ECE), pour discuter de l'usage probabiliste.

### 5.4 Perte

BCE masquée, avec pondération de la classe positive (`pos_weight`) ou perte focale. Les comparaisons doivent utiliser la même perte pour tous les modèles.

**Choix retenu (21 déc. 2026) : BCE masquée, `pos_weight = 3`, pour tous les modèles** (valeur par défaut de `configs/base.yaml`).

Comparaison faite sur le U-Net de référence, avec 25 % des données d'entraînement, 30 epochs et 3 graines, mesurée sur la validation (`configs/loss_comparison.yaml`). Six pertes ont été testées : BCE avec `pos_weight` ∈ {1, 3, 10}, et focale avec γ = 2 et α ∈ {0,25 ; 0,5 ; 0,75}. Résultats : `results/loss_comparison.csv`. Figures : `results/figures/loss_comparison_*.png` (`scripts/plot_loss_comparison.py`).

* **Classement des pixels : pas de différence significative.** L'AUC-PR va de 0,283 à 0,294 ; l'écart entre pertes est de l'ordre du bruit entre graines (test t apparié : p ≥ 0,06). BCE w=3 a la meilleure moyenne (AUC-PR 0,294, AUC-PR ignition 0,251) et de loin la plus faible variance entre graines (écart-type 0,002, contre 0,006 à 0,010 pour les autres).
* **`pos_weight` déplace l'échelle des probabilités, pas le classement.** Le seuil F1 optimal suit le décalage théorique de log(w) sur le logit ; le F1 reste le même (0,361–0,362).
* **La calibration départage.**
  * La perte focale surestime le feu d'un facteur 6 à 9 (ECE 0,07–0,11), et BCE w=10 d'un facteur 4.
  * Ces trois pertes et la focale α = 0,5 ne font pas mieux que la persistance en score de Brier (0,0184).
  * BCE w=3 reste bien calibrée (Brier 0,0125, ECE 0,010) et converge plus vite que w=1.
* **Face à la persistance,** BCE w=3 multiplie par 4,9 l'AUC-PR (0,294 contre 0,060), par 22 l'AUC-PR ignition (0,251 contre 0,011, le niveau du hasard) et par 1,7 le F1 (0,362 contre 0,217).
* **Alternative si l'usage probabiliste prime :** BCE w=1, la mieux calibrée (ECE 0,003), à AUC-PR égale aux erreurs près.

**Remarque sur les métriques « pixels qui changent » (§5.3).** Sur ces pixels, brûler au jour J équivaut exactement à s'éteindre au jour J+1. Un modèle qui s'appuie, à juste titre, sur le feu du jour J y est donc poussé sous le niveau du hasard.
* Ce niveau, la part d'ignitions parmi ces pixels, vaut 0,603 sur la validation ; c'est le score de la persistance (0,605).
* Tous les U-Net obtiennent 0,49 à 0,53.
* Il faut donc lire cette AUC-PR par rapport à ce plancher. L'AUC-PR sur les pixels qui ne brûlent pas au jour J (`auc_pr_ignition`) mesure plus proprement l'apport au-delà de la persistance.

---

## 6. Structure du dépôt

```
fire-follows-the-wind/
├── SPEC.md
├── README.md
├── requirements.txt
├── configs/
│   ├── base.yaml
│   ├── unet.yaml / unet_aug.yaml / equi.yaml / equi_huygens.yaml
│   └── ablation.yaml
├── data/
│   ├── raw/            # TFRecords NDWS (non versionnés)
│   ├── processed/      # .npz ou .pt convertis (non versionnés)
│   └── synthetic/
├── src/
│   ├── prepare_data.py     # TFRecord → tenseurs, conversion du vent, normalisation
│   ├── dataset.py          # Dataset PyTorch, masques −1, augmentation D4 avec rotation du vecteur vent
│   ├── synthetic.py        # générateur d'automate cellulaire avec R* connu
│   ├── models/
│   │   ├── unet.py
│   │   ├── equi_unet.py    # G-CNN D4 implémenté en PyTorch pur
│   │   └── huygens.py      # module de propagation différentiable
│   ├── losses.py
│   ├── metrics.py          # AUC-PR, F1, IoU masqués ; métriques sur pixels qui changent
│   ├── train.py
│   ├── evaluate.py         # + test d'équivariance
│   └── visualize.py        # flèches de vent, cartes R(x), figures 300 DPI
├── tests/
│   ├── test_wind_conversion.py
│   ├── test_equivariance.py   # f(g·x) == g·f(x) pour les 8 éléments de D4
│   └── test_huygens.py        # monotonie, équivariance, gradients non nuls
├── notebooks/              # exploration et contrôle de cohérence du vent
└── results/
    ├── metrics.csv
    └── figures/
```

---

## 7. Commandes d'exécution (cible)

```bash
# 1. Installation
pip install -r requirements.txt   # torch, numpy, tfrecord (lecture sans TensorFlow), pyyaml, scikit-learn, matplotlib

# 2. Vérification rapide du pipeline (2 batchs, CPU)
python src/train.py --config configs/equi_huygens.yaml --dry-run
pytest tests/

# 3. Préparation des données
python src/prepare_data.py --raw data/raw --out data/processed
python src/synthetic.py --n 5000 --out data/synthetic

# 4. Entraînement et évaluation
python src/train.py --config configs/unet.yaml
python src/train.py --config configs/equi_huygens.yaml
python src/evaluate.py "runs/equi_huygens_*" --equivariance-test   # split test, seuil de la validation
python src/visualize.py fields runs/<run_name>                     # R(x), w(x), prédictions
python src/visualize.py curves                                     # métriques selon la fraction de données

# 5. Ablations (fractions de données × graines × modèles)
python src/train.py --ablation configs/ablation.yaml
```

---

## 8. Puissance de calcul

* **CPU de portable :** suffisant pour les baselines et le dry-run (de l'ordre de quelques minutes par epoch pour le U-Net, estimation à vérifier).
* **Version équivariante :** environ 4 à 8 fois plus coûteuse. À entraîner de préférence sur GPU.
* **GPU disponibles :**
  * **HubIA (DGX de CentraleSupélec)**, ouvert aux étudiants après création de compte et validation : https://hubia_dgx.pages.centralesupelec.fr/
  * **Kaggle Notebooks :** environ 30 h de GPU par semaine et par compte. Le jeu NDWS s'attache directement au notebook.
* Le module B est négligeable en calcul.

---

## 9. Feuille de route

| Période | Tâches | Responsable |
|---|---|---|
| 3–9 déc. | pipeline de données, conversion et contrôle du vent, persistance, U-Net, U-Net augmenté ; recherche bibliographique | P1 (données, baselines) · P2 (biblio, synthétique) |
| 10–16 déc. | U-Net équivariant (A) + test d'équivariance | P1 |
| 14–21 déc. | module de propagation (B) + validation synthétique | P2 |
| 17–23 déc. | ablations (fractions × graines), métriques sur pixels qui changent | P1 + P2 |
| 22–27 déc. | figures 300 DPI (vent, R(x), courbes de données) + poster | P1 + P2 |
| **28 déc.** | **dépôt du poster** | |
| 5 janv. | soutenance | |
| → 31 janv. | rapport de 5 pages, nettoyage du code, vidéo de 5 min | |

**Plan de repli (abandonné le 20 déc.) :** il prévoyait, si le module B n'était pas stable le 21 décembre, un poster reposant sur A seul. B est jugé stable : il passe le test d'équivariance sur les 8 éléments de D4, apprend un batch (F1 0,88 contre 0,34 pour la persistance) et bat la persistance en AUC-PR de validation dès un run court. Le poster présente donc A et B.

---

## 10. Risques et parades

| Risque | Parade |
|---|---|
| Masques MODIS bruités, scores publiés modestes | juger sur les écarts entre modèles, pas sur le score brut |
| La persistance est difficile à battre | métriques sur les pixels qui changent d'état |
| Module B instable, gradients qui s'éteignent après K pas | K petit, produit en espace log, initialisation de R faible |
| Les feux s'éteignent aussi (B ne fait que grandir) | terme d'extinction appris en option |
| Version équivariante lente (8 sous-canaux par canal) | D4 seulement, peu de canaux, GPU HubIA ou Kaggle |
| Bug de convention dans l'implémentation maison de l'équivariance | test d'équivariance sur les 8 éléments de D4, dès la première couche |
| Convention ou signe du vent faux | test unitaire + contrôle visuel avec flèches (§3.2) |
| Normalisation par composante qui casse l'équivariance | une seule échelle pour (u, v) |
| Nouveauté non garantie | recherche bibliographique semaine 1 ; sinon, mettre en avant B et l'étude en régime de peu de données |

---

## 11. Références clés

* Huot et al. (2022). *Next Day Wildfire Spread: A Machine Learning Dataset to Predict Wildfire Spreading From Remote-Sensing Data.* IEEE TGRS. https://arxiv.org/abs/2112.02447
* Cohen & Welling (2016). *Group Equivariant Convolutional Networks.* ICML. Principe des G-CNN utilisé pour notre implémentation.
* Weiler & Cesa (2019). *General E(2)-Equivariant Steerable CNNs.* NeurIPS. Cadre général (bibliothèque `escnn`, non utilisée).
* Rothermel (1972). *A Mathematical Model for Predicting Fire Spread in Wildland Fuels.* USDA Forest Service.
* Gerard et al. (2023). *WildfireSpreadTS: A dataset of multi-modal time series for wildfire spread prediction.* NeurIPS Datasets & Benchmarks.
* Bolt et al. (2023). *A Neural Emulator for Uncertainty Estimation of Fire Propagation.* https://arxiv.org/abs/2305.06139
* Cardil et al. (2023). *Performance of operational fire spread models in California.* Int. J. Wildland Fire.
