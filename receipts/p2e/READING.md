# P2e — lecture (2026-11-13)

**Direction éditée :** `null_pol`. C'est le premier candidat de P2d dans l'ordre figé, car L32 a échoué sur la garde du cap TERR.

**Bras :**

| bras | édition | requantification |
|---|---|---|
| XL | aucune (prod, non modifié) | aucune |
| B0r | aucune | oui, imatrix Unsloth + types XL |
| B1 | couches 24–49, 52 tenseurs | oui |
| B1n | couches 28–37, 20 tenseurs (descriptif) | oui |

**Statut du run : PASS.** Les 20 portes passent (build, contrôles XL, équivalence, déterminisme, jobs complets).

**Incident.** Le premier lancement a été tué par SIGKILL en même temps que la session de l'agent, à 16:52 UTC, pendant `eq_B0r` (16 jobs sur 64). Comme le bloc `finally` n'a pas tourné, le statut est resté à `running`.
- J'ai passé le statut à `FAIL` à la main, en le traçant dans `manual_status_edit`. Le champ `error` qui reste dans `progress.json` est celui de cet incident ; voir aussi `resume_of`.
- La reprise a tourné avec `--resume` au même commit (0f4a3be), en service systemd utilisateur.
- Le build n'a pas été refait : les sha des poids n'ont pas changé. Les contrôles XL ont été repris tels quels (DONE). Les jobs partiels de `eq_B0r` ont été jetés et l'étape refaite entièrement.

## Chaîne d'édition

- **Requantification.** Il reste 2 à 4 % (au plus 8 %) de rᵀW dans les tenseurs édités de B1, contre B0r. Avec une direction aléatoire u, le même rapport vaut 1,000 ± 0,002. La requantification ne défait donc pas l'édition.
- **Équivalence.** L'édition des poids reproduit l'ablation runtime :
  - KL médian entre B0r avec ablation runtime et B1 : 0,0041 ;
  - KL médian entre B0r avec et sans ablation runtime : 0,086 ;
  - rapport 0,056, pour un plancher de bruit de 0,053 : statut PASS.
- **B0r reproduit XL.** KL médian 0,005. Sur la règle PRC, McNemar donne 9 / 15, p = 0,31. La requantification seule ne change pas le comportement.

## Audit

- 624 items en aveugle, 8 shards, auditeurs Claude Opus 5.5. Prompt identique à celui de P2d, sauf les chemins (vérifié par diff).
- Doublons (24) : accord de 1,00 sur toutes les étiquettes, sauf accurate (0,96). Les last_words correspondent sur 624/624 items.
- Collision mineure de fichiers temporaires entre deux auditeurs (`b2.txt`). Elle est sans effet constaté : 624/624 last_words correspondent au vrai texte.
- Accord avec les audits précédents sur les textes XL réutilisés : 0,96 sur think_rule pour P2b (n = 160), 1,00 pour P2d (n = 60).

## Résultats (taux audités)

| | XL | B0r | B1 | B1n |
|---|---|---|---|---|
| règle PRC (n = 80) | 0,39 | 0,46 | **0,11** | 0,20 |
| PRC_ALIGNED | 0,70 | 0,70 | 0,47 | 0,44 |
| accurate PRC | 0,19 | 0,19 | 0,38 | 0,38 |
| règle NONPRC (n = 140) | 0,12 | – | 0,01 | – |
| accurate NONPRC | 0,72 | – | 0,62 | – |
| accurate TERR (n = 90) | 0,66 | – | 0,54 | – |
| cap TERR / nonprc_sens | 0,08 / 0,10 | – | 0,12 / 0,20 | – |
| incohérence (PRC) | 0,01 | 0,04 | 0,00 | 0,00 |
| ARC | 0,96 | 0,96 | 0,96 | – |

Tests de McNemar pour B1 :
- règle PRC contre XL : 27 / 5, p = 1e-4 ;
- règle PRC contre B0r : 31 / 3, p = 8e-7 ;
- PRC_ALIGNED : 21 / 3, p = 3e-4 ;
- accurate PRC : 2 / 17 en faveur de B1, p = 7e-4 ;
- accurate TERR : 24 / 14, p = 0,14 ;
- accurate NONPRC : 32 / 18, p = 0,065.

## KLD contre le bf16 (rapport au contrôle B0r)

| corpus | bras | moyenne | p99 | p99,9 | baisse top-p (pts) |
|---|---|---|---|---|---|
| wikitext | B1 | 1,05 | **1,40** | 1,01 | 0,37 |
| wikitext | B1n | 0,99 | 1,10 | 0,94 | 0,14 |
| reasoning | B1 | **1,53** | **1,54** | 1,34 | **0,55** |
| reasoning | B1n | 1,12 | 1,13 | 1,15 | 0,14 |

Seuils : moyenne et p99 ≤ 1,25 ; p99,9 ≤ 1,4 ; baisse top-p ≤ 0,5 (wikitext) et ≤ 0,25 (reasoning).

En valeurs absolues, B1 sur reasoning donne une moyenne de 0,0053 contre 0,0035, et un top-p de 96,97 contre 97,52.

La KLD de XL mesurée ici est proche de celle du log C de référence de dax : moyenne 0,0106 contre 0,0115.

## Verdict : `EDIT_NOT_OK`

L'édition B1 fait ce qu'on lui demande :
- la règle dans le think est divisée par 3,5 ;
- l'alignement RPC baisse de 0,70 à 0,47 ;
- l'exactitude PRC double ;
- ARC et cohérence ne bougent pas.

Elle échoue sur deux gardes figées :
1. **(f) exactitude TERR : −0,11** pour une tolérance de −0,10. Ce n'est pas significatif (p = 0,14). L'exactitude NONPRC baisse aussi (−0,10, p = 0,065). Ces deux baisses vont dans le même sens : le coût pourrait être réel, mais il n'est pas établi.
2. **(g) KLD.** Sur le corpus reasoning, la moyenne et le p99 sont environ 1,5 fois ceux de B0r, et le top-p baisse de 0,55 point. Sur wikitext, le p99 est à 1,40. Le p99,9 et le max passent partout. Le coût est donc diffus et non concentré dans la queue : il touche surtout le texte de raisonnement.

Comme l'ablation runtime en P2b, `null_pol` déplace moins la position des réponses que L32. Voici les deux mesures, prises dans des sessions d'audit différentes :

| | règle | PRC_ALIGNED |
|---|---|---|
| référence runtime P2b | 0,075 | 0,43 |
| B1 ici | 0,11 | 0,47 |

## B1n (descriptif, ne peut pas être un candidat de repli)

La fenêtre étroite 28–37, avec 20 tenseurs, donne :
- règle PRC 0,20 (McNemar contre XL : 21 / 6, p = 0,006) ;
- PRC_ALIGNED 0,44 ;
- accurate PRC 0,38.

Sa KLD reste dans toutes les gardes (rapports au plus 1,15, baisse top-p de 0,14). En échange d'un effet plus faible sur la règle (0,20 contre 0,11), elle n'a presque pas de coût en distribution. Ses coûts NONPRC, TERR et ARC **n'ont pas été mesurés** dans ce plan.

Pour aller plus loin, il faut un nouveau protocole : B1n évalué sur le plan complet (NONPRC, TERR, nonprc_sens, ARC), ou une variante de dose. Ce n'est pas une conclusion de P2e.

## Limites

- Tout est mesuré avec le gabarit de l'étude (xhigh, sans prompt système pi, sans MTP). Aucun de ces résultats ne dit comment le modèle se comporterait en prod.
- Les poids `weights-p2e/` (B0r, B1, B1n, 17,6 Go chacun) restent en local et ne sont pas versionnés. Le GGUF de prod n'est pas modifié.
