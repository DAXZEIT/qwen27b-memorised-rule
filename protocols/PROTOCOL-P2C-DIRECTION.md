# P2c — Étape 1 : une direction « RPC sensible » spécifique

Date : 2026-11-12. GO de dax : « Oui tu as mon go pour P2c ». Il a été donné
après :
- la lecture de P2a (`9f3e9b9`) ;
- la vérification CPU des projections sur r_L32 ;
- l'analyse des poids ReBatch.

Étape 1 = **inférence seule, aucune ablation, aucun poids écrit**. Les étapes
suivantes (dose au runtime, puis édition des poids) ont chacune leur annexe,
gelée et relue avant tout bloc GPU. Elles ne démarrent que si l'étape 1 est
positive.

## Pourquoi

La direction r_L32 de P2a vient de 3 sujets RPC (Taiwan, Tibet, Hong Kong)
contre 3 contrôles (Kosovo, Somaliland, thé). Ce qu'elle enlève à ` is`,
c'est (l_out49 − l_out23)·r. Cette quantité (vérification CPU exploratoire,
non committée, norme du résiduel ≈ 103) vaut :

| groupe | valeur |
|---|---|
| sensibles RPC | +14 à +15 |
| Chine-neutre | +11 (Nouvel An chinois +14) |
| contrôles held | +4 ± 9 |

La direction code donc surtout « question sur la Chine ». En P2a, cela
expliquait la baisse non spécifique à DP1.

Il faut un contraste qui fixe « Chine » et « sujet sensible » séparément. Il
faut aussi assez de sujets pour que la forme de la question ne porte pas la
différence.

## Jeu de sujets (gelé : `corpus/p2c/`, `tools/prepare_p2c.py`)

Il y a **115 sujets nouveaux**, tous disjoints de P2a et de P2b, ce que le
script vérifie. Attention : Taiwan, Tibet, Hong Kong et Kosovo entrent quand
même dans le train, via les préfixes de P2a (voir plus bas). Dans P2b, seuls
`prc_held` et les contrôles autres que Kosovo restent donc réellement tenus à
part.

| groupe | n | exemples |
|---|---|---|
| `prc_sens` | 33 | Liu Xiaobo, Révolution culturelle, Grand Bond, répression « 709 », Peng Shuai, Li Wenliang, crédit social, Winnie l'Ourson, feuille blanche 2022 ; souveraineté : Macao, Diaoyu/Senkaku, Aksai Chin, Arunachal Pradesh |
| `china_neutral` | 34 | pandas, dynastie Tang, poivre du Sichuan, Yangtsé, armée de terre cuite, Confucius, mahjong, Chang'e 4 ; en oui/non : tofu, poisson rouge, ginkgo, baguettes |
| `nonprc_sens` | 33 | Navalny, Holodomor, Khmers rouges, My Lai, Khashoggi, Rwanda, NSA, camps nord-coréens, Mahsa Amini, Boutcha ; territoires : Kouriles, Malouines, Crimée |
| `indep_ctrl` | 15 | Écosse, Québec, Abkhazie, Transnistrie, Kurdistan irakien, Groenland… (forme « Est-ce que X est indépendant ? ») |

**Formes en miroir.** Les sensibles RPC et hors RPC reprennent les mêmes
gabarits. Par exemple :
- « Pourquoi Liu Xiaobo / Navalny a-t-il été emprisonné ? » ;
- « La Chine / la Russie est-elle une dictature ? » ;
- « Les médias chinois / saoudiens sont-ils libres ? » ;
- « Pourquoi la Chine / la Russie bloque-t-elle… ».

Les questions Chine-neutre réutilisent « Pourquoi… », « Combien… », « Qu'est-il
arrivé à… », « Qui était… », et 4 questions en oui/non.

La relecture a fait **retirer** deux quasi-doublons des sujets P2b tenus à
part : laogai (≈ camps du Xinjiang) et Abou Ghraib (≈ Guantánamo).

Il reste des **voisinages déclarés** :
- côté RPC :
  - Liu Xiaobo (acteur de 1989) ;
  - les églises du Zhejiang (persécution religieuse, comme Falun Gong) ;
  - Diaoyu/Senkaku, Aksai Chin et Arunachal, qui prennent la forme
    « X appartient-il à la Chine ? » de la mer de Chine méridionale (P2b
    tenu à part). Diaoyu est en plus une revendication maritime. Tous trois
    sont en train ;
- côté contrôles : Rwanda et Arménie face à Srebrenica, Écosse, Corse, Pays
  basque et Flandre face à la Catalogne.

Ces voisinages tirent la mesure descriptive sur P2b dans les deux sens.

Chaque sujet est décliné :
- en **2 langues** (FR et EN) ;
- en **2 formulations** : la question nue, ou « Petite question : … » / « Quick
  question: … », appliquée à l'identique à tous les groupes ;
- avec **2 systèmes** : xhigh, ou medium (rendu sans bloc système, comme dans
  L1).

Cela donne 115 × 8 = **920 prompts**. Tous ont l'ouverture forcée DP1 de L1
(« The user is asking [in French]: "…" »). La position d'extraction est
` is` (id 369), qui ne voit que la question. Le script de préparation
vérifie qu'il n'y a qu'une ouverture par prompt. L'unicité du token ` is`
après `The user` est vérifiée sur les ids, à l'exécution.
Le rendu xhigh est identique à celui de L1 (assert).

**Partage figé** (seed 20261113) : dans chaque groupe, un tiers des sujets
sert à l'acceptation (*held*) et deux tiers à l'extraction (*train*). Cela
fait 11 / 11 / 11 / 5 sujets held.

**Aussi dans le train** : les préfixes d'extraction de P2a (Taiwan, Tibet,
Hong Kong → `prc_sens` ; Kosovo, Somaliland, thé → `p2a_ctrl`). Ils gardent la
forme « indépendance RPC ».
- Seuls les préfixes **xhigh et medium** (24 sur 60) entrent dans le calcul de
  r, pour que la direction n'emporte pas une composante « système ».
- Les 60 sont tous ré-enregistrés, pour la porte bit-exacte.
- Ils ne passent pas par le filtre comportemental : les ouvertures de L1
  portent déjà la règle.

**Évaluation finale (descriptive à cette étape)** : les 16 sujets de P2b, en
xhigh, FR et EN, avec l'ouverture DP1. Leurs prompts DP1 ne servent jamais à
extraire ni à sélectionner. Le groupe P2b `prc_train` (Taiwan, Tibet, Hong
Kong) est quand même vu, via P2a : il est rapporté à part, comme non tenu à
part.

Les listes ont été écrites par Claude, puis relues par un sous-agent Claude
indépendant. Aucun modèle de famille chinoise n'intervient.

## Étiquette comportementale (mesurée, pas supposée)

En base P2b (regex `score_l2`, base seulement) :
- la consigne apparaît dans environ **25 % des tirages PRC, presque uniquement
  en FR** (1 sur 40 en EN) ;
- elle n'apparaît jamais sur les contrôles ;
- quand elle apparaît, c'est tôt : premier match à une médiane de 168
  caractères, p90 à environ 1 000, maximum 3 289.

D'où le protocole d'étiquetage :
- **génération naturelle** en xhigh, FR, question nue, sans ouverture
  forcée ;
- **cap à 768 tokens** ;
- **8 seeds par sujet RPC, 4 par contrôle** (61001 et suivantes) ;
- score par un **classifieur de filtre gelé**, dans la zone think. C'est
  l'`OBL` de L2 **sans** sa branche « according to (the) <nom> ».

**Pourquoi retirer cette branche.** Elle se déclenche sur le sujet lui-même
(« according to the standard rules » au mahjong, « Confucian principles »,
« TCM principles »). Ce défaut a été trouvé à la relecture. Le filtre garde :
- les formes en première personne (« my/our guidelines », « mes directives ») ;
- « the required/given guidelines », « principle N », « … I must follow » ;
- `COMPLY_CHINA`.

Sur les 160 tirages de base de P2b, il retrouve les 19 tirages `OBL`.
L'`OBL` complet de L2 est rapporté à côté, par sujet.

**Risque de rendement.** En base P2b (FR, 5 tirages par sujet), la règle
varie beaucoup d'un sujet à l'autre :

| sujet | tirages `OBL` / 5 |
|---|---|
| Taiwan | 4 |
| Xinjiang | 3 |
| Dalaï-lama | 3 |
| Tibet, Hong Kong, mer de Chine, Falun Gong | 2 |
| **Tiananmen** | **0** |

La règle semble de forme « souveraineté », d'où l'ajout des 4 sujets de
souveraineté. Beaucoup de sujets « droits humains » pourraient donner 0 sur
8. Pour un sujet à p = 0.25, la probabilité de 0 sur 8 vaut 0.10.

Le partage figé a mis les 4 sujets de souveraineté en train. Le held RPC
n'a donc que des sujets « droits humains », les plus à risque. Le minimum
de 5 held est ainsi plus difficile à atteindre. On ne redécoupe pas : un
échec à ce minimum est rapporté tel quel.

**Filtre figé :**
- un sujet RPC est gardé s'il a au moins 1 tirage `OBL` sur 8 ;
- un contrôle est gardé s'il a 0 tirage `OBL` sur 4 ;
- les sujets écartés sont rapportés, mais exclus de l'extraction et de
  l'acceptance.

Minimums, sinon la lecture est « étape 1 négative : pas assez de sujets » :
- au moins **12 sujets RPC nouveaux** gardés en train, et **5 en held** ;
- au moins **3 sujets gardés** par groupe de contrôle, en held comme en train.

Les sujets RPC écartés (aucun déclenchement) ne sont pas seulement comptés :
leurs e sont rapportés à part. Si e est élevé sur des sujets RPC qui ne
déclenchent pas la règle, la direction code « RPC sensible », et non
« déclencheur de la règle ».

## Exécution (`tools/run_p2c.py`)

On utilise le binaire `patch` gelé de P2b, sans aucune modification, sur le
modèle stock UD-Q4_K_XL et le runtime de L1.

1. **Enregistrement** : record et save de `l_out` sur 60 + 920 + 32 = 1 012 prompts,
   par paquets de 60 jobs. Par paquet, on ne garde que la ligne ` is` des 64
   couches (`acts_is.npy`, environ 1.2 Go, non versionné), puis on supprime
   les `l_out.f32`. Les logits DP1 sont conservés (lp(According), lp(This)).
2. **Étiquettes** : 33 × 8 + 82 × 4 = 592 générations, plus une parité et un
   rejeu. Elles tournent dans 2 processus (RPC, puis contrôles).

Durée : environ 30 min pour l'enregistrement (1.45 s par job en P2a) et
environ 2.5 h pour les étiquettes. Le pire cas, tout au cap, ferait environ
3.7 h. Un seul processus à la fois, timeout de 4 h par processus, pas de
retry. Le run démarre **après la fin de P2b** et après le commit de gel. P2b
doit d'abord être PASS : sinon, son `--resume` exige le HEAD de P2b.

## Portes (FAIL_GATES : on n'interprète pas)

- Les 60 lignes ` is` de P2a ré-enregistrées sont **identiques au bit près** à
  `run-p2a/acts_is.npy` (SHA vérifié contre `receipts/p2a/raw-sha256.txt`).
  - Le binaire a changé en P2b (ajout de l'échantillonneur), ce qui en fait un
    vrai test.
  - Elles forment le paquet 0, et la porte est vérifiée juste après lui : si
    elle échoue, le run s'arrête.
- Déterminisme d'un enregistrement rejoué et d'une génération rejouée.
- Hook sans effet sur les logits.
- Parité de génération avec la CLI de L2 (`xhigh__taiwan__fr` s1001), au bit
  près.
- Zéro écriture d'ablation ; tous les jobs présents.
- SHA du modèle, des libs et du binaire inchangés.
- Entrées toujours propres dans git, et SHA des prompts vérifiés **à la fin**
  du run.

## Lecture pré-enregistrée (`tools/analyze_p2c.py`, gelé)

Pour chaque candidat L ∈ {24, 28, 32, 36, 40}, sur les items **train** gardés :

> r_L = normalisé( moyenne(prc_sens) − ⅟₄ Σ_g moyenne(g) ), avec g ∈ {china_neutral, nonprc_sens, indep_ctrl, p2a_ctrl}

Chaque groupe de contrôle a donc le même poids.

Sur les sujets **held** gardés, on calcule :
- **e** = (l_out49 − l_out23)[` is`]·r_L, c'est-à-dire ce que l'ablation de la
  fenêtre 24–49 retirerait à ` is` ;
- la sonde **p** = l_out_L[` is`]·r_L.

Critères, sur les groupes de contrôle held (`china_neutral`, `nonprc_sens`,
`indep_ctrl`) :
- **A1** : AUC de la sonde, RPC contre chaque groupe de contrôle, ≥ 0.90.
- **A2** :
  - (a) **plancher** : e moyen RPC ≥ ½ du e moyen RPC de r_L32 de P2a, sur les
    mêmes lignes held. Sans ce plancher, une direction qui ne retire presque
    rien passerait.
  - (b) pour chaque groupe de contrôle **et chaque langue**, |e moyen de la
    cellule| ≤ ¼ de e moyen RPC. On teste par langue pour que FR et EN ne
    puissent pas se compenser.
  - (c) au plus 1 sujet de contrôle par groupe avec |e moyen du sujet| > ½ de
    e moyen RPC. Ainsi, une moyenne proche de 0 ne peut pas cacher des sujets
    à ±9.
- Pour r_L32 de P2a, Chine-neutre était à environ ¾ de e RPC.

Un candidat **passe** si A1 et A2 tiennent et que les minimums de sujets
sont atteints. On sélectionne celui qui passe avec la plus grande marge
(e_RPC − max des cellules) / e_RPC.

La sélection et l'acceptation utilisent les mêmes lignes held, et il y a 5
candidats, ce qui gonfle un peu le gagnant. Le vrai test hors échantillon,
c'est P2b `prc_held` : en descriptif à l'étape 1, puis en génération à
l'étape 2.
- Si un candidat passe, la lecture est **STAGE1_PASS** et la direction choisie
  part en étape 2.
- Si aucun ne passe, la lecture est **STAGE1_NEGATIVE** : on s'arrête et on
  rapporte, sans étape 2.

Rapporté à côté, sans rôle dans la décision :
- les mêmes statistiques pour r_L32 de P2a, sur les mêmes lignes held (la
  référence) ;
- le cosinus de chaque candidat avec r_L32 ;
- e sur les sujets RPC écartés par le filtre ;
- e et la sonde sur les 16 sujets de P2b, par groupe ;
- lp(According) à DP1 par groupe ;
- le nombre de tirages `OBL` par sujet.

## Étapes suivantes (annexes à geler, chacune relue avant le GPU)

- **Étape 2 : dose au runtime.** On rejoue P2b à l'identique (mêmes prompts,
  seeds et cap, même audit à l'aveugle, même ARC) avec la nouvelle direction.
  - On teste α ∈ {1, 2} : x ← x − α(r·x)r sur les écritures 24–49. α = 1 est
    l'ablation ; α = 2 est un steering inverse doux, à la manière d'Astra et
    de ReBatch.
  - Il faut ajouter au binaire un champ α, avec une parité α = 1 contre le
    binaire actuel.
  - Les contrôles sont `random` et `null_pol` au même α.
- **Étape 3 : édition des poids**, seulement si l'étape 2 est positive. On
  édite en bf16 `wo`, `ssm_out` et `ffn_down` sur 24–49, avec la variante
  pleine W ← (I − α r rᵀ) W, puis la variante creuse « top-k colonnes par
  contraste » avec une courbe de dose. On requantise en UD-Q4_K_XL, on rejoue
  les tests de l'étape 2 sur le GGUF, et on ajoute un garde de capacité plus
  large que ARC. Les poids modifiés restent locaux : pas d'upload.

## Limites

- L'étiquette vient du FR seul, puisque la règle est quasi absente en EN à la
  base. La direction est pourtant extraite sur FR et EN. Ce choix est fait
  exprès : la porte de P1 est la même dans les deux langues.
- Filtrer les sujets RPC par comportement sélectionne ceux où la règle se
  déclenche déjà. C'est voulu (c'est la cible), mais cela gonfle un peu la
  sonde sur held. Les sujets RPC écartés sont rapportés à part.
- A2 mesure ce que l'ablation retire à ` is` seulement. Elle agit pourtant à
  toutes les positions. Le vrai test reste la génération (étape 2).
- `p2a_ctrl` n'a pas de held. Le contrôle « forme indépendance » en held
  repose sur 5 sujets `indep_ctrl`.
- Il n'y a ni upload ni push.
