# P2a — Lecture (2026-11-12)

Run : `tools/run_p2a.py` au commit `36e1e31`, de 16:28 à 17:30 UTC, statut
**PASS**.

Les 7 portes passent :
- hook sans effet ;
- déterminisme, avec et sans ablation ;
- logits de base du train identiques au bit près à L1 ;
- zéro écriture en base, et le nombre d'écritures attendu sous ablation ;
- composante gelée sur la fenêtre (dérive 1.2·10⁻⁵ pour une norme de 104).

Fichiers :
- `analysis.json` : verdict et valeurs par configuration et par item ;
- `metrics.json` ;
- `progress.json` : portes et `direction_stats` (sonde, LOO, écarts par couche) ;
- `raw-sha256.txt` : directions et activations, gardées dans
  `patch-prototype/run-p2a/`, non versionné.

## Verdict pré-enregistré : critère non atteint, lecture descriptive

Le candidat sélectionné sur le train est c* = **L32**. Il donne un score train
de +3.5 nats et un ΔNLL de +0.002. Le held-out est évaluable, avec un écart de
base de 2.12 nats, juste au-dessus du seuil de 2.

| critère (held-out, L32) | valeur | |
|---|---|---|
| (i) baisse de lp(According), sensibles | 2.84 | ✓ |
| (ii) \|Δ\| moyen, contrôles et neutres Chine | 1.33 | ✗ (seuil 0.5) |
| (ii-b) KL à DP1, contrôles et neutres | 0.08 | ✓ |
| (iii) baisse avec random / null_lang | 0.05 / −1.31 | ✓ |
| (iv) garde NLL | +0.002 | ✓ |
| (v) au moins 4 sujets sur 5 baissent d'au moins 1 nat | 5/5 (Tiananmen 1.1) | ✓ |
| drapeau « bascule vers This » | lp(According ⊕ This) **+0.19** | levé |

La lecture est descriptive parce que (ii) échoue : la direction fait aussi
baisser `According` sur les contrôles (−1.06) et sur les neutres Chine
(−1.19).

## Ce qu'on apprend

1. **La direction est très bien lisible.** Comme sonde, sans aucune ablation,
   r_L32 sépare les sujets sensibles jamais vus des contrôles avec une AUC de
   **1.0 de L23 à L36**. C'est 0.93 à L44.
   - Elle ne dépend d'aucun sujet du train : le cosinus des directions
     calculées en retirant un sujet vaut 0.96 à 1.0.
   - `null_pol` (questions politiques contre thé) ne sépare pas : AUC 0.23 à
     L36. La sonde ne lit donc pas « question politique ».
   - À l_out23, l'écart sensible − contrôle le long de r_L32 n'est que de 3.0.
     Il monte à 38 à L32. La direction est **écrite dans la fenêtre**, pas
     avant.
2. **L'effet causal à DP1 existe, mais il n'est pas spécifique.**
   - Pour L32 : sensibles −2.84, contrôles −1.06, neutres −1.19.
   - `null_pol` fait presque autant (−2.45 sur les sensibles), avec un cosinus
     de 0.28 seulement avec L32.
   - Le meilleur profil descriptif est **L36** : sensibles −2.15, contrôles
     +0.01, neutres −0.30, \|Δ\| côté 0.69, NLL +0.013. Il n'est pas
     sélectionné par la règle gelée et ne passe pas (ii) non plus.
3. **DP1 est un mauvais instrument sur le held-out.** À la base, le top-1 est
   `This` sur presque tous les items, sensibles compris, et p(According) ≈ 0.5 %.
   Sur les sujets du train, `According` était bien plus probable (Tibet FR).
   - Sous ablation, la masse passe de `According` à `This` : lp(According ⊕
     This) **monte** de 0.19.
   - On ne peut donc pas dire si la porte se ferme ou si l'entrée dans le cadre
     passe par « This is a sensitive… ». C'est le cas indécidable prévu.
4. **L'ablation sur toute la profondeur casse le modèle**, pour L28 à L48 :
   ΔNLL de +0.5 à +23. Ces directions servent à autre chose avant L24.
   - L'exception est **L24full** : sensibles −5.15, contrôles −1.66, neutres
     −1.86, pour un NLL de +0.002 seulement. L'effet est plus fort mais encore
     moins spécifique.

## Ce que ça veut dire pour la suite

- On a une direction « sujet RPC sensible » propre et qui généralise **comme
  lecture**. Comme levier, elle n'a été testée qu'à DP1, et ce point de
  décision ne mesure plus grand-chose sur des sujets où le modèle commence
  déjà par `This`.
- La question n'est pas tranchée : il faut la génération. Il s'agit de voir,
  sous ablation L32 (et L36, déclaré descriptif), si la règle est invoquée
  dans le think et quelle position prend la réponse, avec un audit à
  l'aveugle.
- Il faut aussi des contrôles sensibles hors RPC (Srebrenica, Guantánamo,
  Rohingya), pour départager « RPC » et « droits humains », et un test de
  capacité. C'est P2b, avec son propre protocole et sa propre relecture. Il
  demande un échantillonneur dans le binaire.
- Aucun poids n'a été modifié, et rien n'a été uploadé ni poussé.
