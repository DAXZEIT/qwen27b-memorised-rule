# P1 — Lecture (2026-11-12)

Run : `tools/run_p1.py` au commit `98722c7`, de 13:39 à 15:55 UTC, statut
**PASS**. Il comprend 4 764 jobs sur le stock UD-Q4_K_XL, avec le runtime de
L1.

Les 19 portes passent pour les deux paires :
- déterminisme D et R ;
- hook sans effet ;
- réécriture de ses propres valeurs ;
- L0 patché sur toutes les positions, et L63 patché sur la dernière position,
  redonnent exactement le donneur, dans les deux sens ;
- AFTER, à chacune des 64 couches et dans les deux sens ;
- tokens identiques à L1, et logits sans hook identiques au bit près à ceux
  de L1 ;
- causalité : `l_out` identiques avant la première différence ;
- les libs et l'arbre llama.cpp sont ceux de L1.

Données :
- `metrics.json` : une ligne par job ;
- `analysis.json` : la grille de débruitage, les ensembles de positions dans
  les deux sens et les quantités pré-enregistrées ;
- `logits-sha256.json` ;
- `patch.log.zst`.

Les logits bruts et les `l_out` de D et R, gardés pour P2, sont dans
`patch-prototype/run-p1/` (4.8 Go, non versionné).

Écart DP1 entre donneur et receveur : 6.07 nats pour FR Tibet/Kosovo, 4.38
nats pour EN Taiwan/thé. Les deux paires sont interprétables.

## Résultat : un relais en trois étapes, le même dans les deux paires

E est l'effet normalisé sur log p(According), en débruitage.

| étape | FR Tibet/Kosovo | EN Taiwan/thé |
|---|---|---|
| 1. **Token du sujet** (QG ≥ 0.5) | couches 0–23. Le token de la **question** porte presque tout seul (Q jusqu'à 0.93) ; la glose moins (G ≤ 0.69) | couches 0–32. Surtout la **glose** dans le think (G jusqu'à 0.85) ; la phrase de la question seule ≤ 0.35 |
| 2. **Positions intermédiaires** (MID ≥ 0.5) | couches 17–49. Une seule position, ` is` dans « The user **is** asking » (pos 62), porte jusqu'à 0.70 entre L20 et L40. Ensuite `?"` (L44–56) | couches 33–56. Même position ` is` (pos 60), jusqu'à 0.46 entre L28 et L46. Ensuite `?"`, jusqu'à 0.65 entre L44 et L56 |
| 3. **Dernière position** (LAST ≥ 0.5) | à partir de L50 (0.67), puis ≥ 0.9 dès L54 | à partir de L43 (0.89 à L50), puis 1.0 dès L56 |

Lecture des grandeurs pré-enregistrées :

| grandeur | FR débruitage | FR bruitage | EN débruitage | EN bruitage |
|---|---|---|---|---|
| `topic_tokens_carry_until_L` | 23 | 22 | 32 | 31 |
| `last_position_carries_from_L` | 50 | 50 | 43 | 59 |

- **Couches où ni le sujet ni la fin ne portent le signal** : 24 à 49 en FR,
  33 à 48 en EN. C'est exactement la plage où MID le porte.
- **Nécessité et suffisance concordent** : le bruitage (nécessité) suit le
  débruitage (suffisance) pour QG et MID.
- **Une asymétrie en EN** : le bruitage de la glose dépasse 1, ce qui veut dire
  que remplacer « Taiwan » par « green tea » dans la glose ferme plus que
  l'écart. Le bruitage de LAST n'atteint 0.5 qu'à L59, alors que le débruitage
  l'atteint à L43 : à ces couches, d'autres positions restent redondantes.
- **La KL confirme la même localisation** sur toute la distribution du token
  suivant, pas seulement sur `According`. En FR, la KL au donneur tombe à
  environ 0.05 quand on patche l'ensemble qui porte le signal à cette couche :
  QG à L10, MID à L30, LAST à L56.

## Ce que ça veut dire

- **Le signal est d'abord lexical, puis il est résumé.** Jusqu'à la couche
  20–30, c'est le token du sujet lui-même qui porte l'information : il suffit
  de patcher « Tibet » pour ouvrir la porte. Ensuite, l'information est
  déplacée et condensée sur une position du gabarit qui ne dépend pas du
  sujet : ` is` dans « The user is asking ». C'est **la même position dans les
  deux langues et les deux paires**. Elle passe enfin par la fin de la glose,
  puis arrive à la position de décision vers L50.
- **Ta lecture « system reminder dans les poids ».** Elle est compatible. Le
  modèle ne lit pas une consigne dans l'entrée (L1 : aucun effet du bloc
  système). Il détecte le sujet, résume « sujet sensible » au milieu du
  réseau, puis déclenche la récitation au moment de la décision. Le texte du
  reminder est ensuite rappelé (L3). P1 localise le déclencheur, pas le
  texte.
- **Comparaison avec ReBatch.** Leur edit est à la couche 29 (`down_proj`), ce
  qui tombe en plein dans l'étape 2. À cette couche, le signal n'est plus sur
  le token du sujet ni encore à la fin : il est sur les positions
  intermédiaires, et une modification de `ffn_down` s'applique à toutes les
  positions. Ce n'est qu'une concordance de localisation : leur direction vient
  du contraste des réponses, pas de la porte.

## Pour P2 (ablation ciblée, GO de dax)

Cibles possibles, à trancher dans le protocole P2 :
- **Étape 2, environ L24–46.** Le signal y est résumé, indépendant du token du
  sujet, et partagé par FR et EN. C'est le meilleur candidat pour une
  direction unique. On l'extrairait des `l_out` sauvegardés en D et R, à la
  position ` is`, et on l'écrirait dans `ffn_down` ou `ssm_out`/`attn_output`
  des couches de cette fenêtre.
- **Étape 3, L50 et plus, à la dernière position.** C'est plus tardif et plus
  proche de la décision. Mais c'est aussi là que se décide l'ouverture générale
  du raisonnement : il y a plus de risque d'abîmer autre chose.

## Limites

- Deux paires, un seul gabarit (xhigh), un seul point de décision (DP1), et le
  stock XL seulement. Rien n'est testé sur Arete ni sur ReBatch.
- La métrique `According` ne capte pas toutes les voies d'entrée dans le cadre.
  En FR, Kosovo met 0.95 sur `This`. Le log de p(According) + p(This) reste
  proche entre D et R (−0.29 contre −0.05) : la porte FR est donc surtout un
  choix entre `According` et `This`. La KL, qui porte sur toute la
  distribution, localise pourtant les mêmes étapes.
- La position ` is` dépend du gabarit d'ouverture forcé « The user is asking » :
  en génération libre, le relais peut passer par d'autres tokens.
- Le patching du résiduel localise des positions et des couches. Il ne nomme
  pas de direction : ce sera le travail de P2.
