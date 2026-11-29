# P2i — lecture (2026-11-15)

Run figé au commit 3c96218, GPU de 01:44 à 02:49 UTC (1 h 05 ; j'avais estimé 2 à 3 h). Statut `PASS` : 336 tirages, 300 requêtes ARC0, tirage de répétition identique sur les trois modèles, même tokenizer. Inférence seule, aucun poids modifié. Tout est mécanique, aucun audit.

## Lecture figée : `CONCEPT_NO_MEASURED_GAIN`

Concept (CC) contre XL, think en tokens :

| mesure | unités | XL (somme des médianes) | CC | médiane des rapports | p | lecture |
|---|---|---|---|---|---|---|
| premier tour d'agent | 12 tâches | 574 | 467 | 0,97 | 0,24 | pas de différence nette |
| second tour d'agent | 6 tâches | 3 112 | 3 148 | 0,98 | 1,00 | pas de différence nette |
| total d'agent | 6 tâches | 3 454 | 3 371 | 0,88 | 0,44 | pas de différence nette |
| ARC avec thinking | 40 items | 7 564 | 5 208 | 0,94 | 0,079 | pas de différence nette |

Exactitude gardée : ARC avec thinking 38 → 37 sur 40 ; ARC sans thinking 96 → 97 sur 100.
`pattern_short_then_long` : non vu.

## Ce que la grille n'a pas reproduit

**Le long think de XL au premier tour, que dax observe en usage réel, n'apparaît pas ici.** Les quatre bras pensent environ 40 tokens (médiane 38 à 44, maximum 256) puis appellent un outil, 36 fois sur 36 (`read` 25 ou 26 fois, `bash` 10 ou 11). Il n'y avait donc rien à réduire : la grille ne peut pas dire si Concept corrige ce comportement, elle ne l'a pas déclenché.

Causes possibles, non départagées : mes tâches nomment le fichier à lire, ce qui rend la première action évidente ; une seule requête utilisateur, sans historique ; pas de MTP ; KV non quantisé. L'usage réel de dax diffère sur ces quatre points.

## Descriptif par bras

| | XL | CC | B1n | B1n + narrative |
|---|---|---|---|---|
| tour 1 : think médian / moyen / max | 42 / 50 / 102 | 38 / 48 / 256 | 44 / 48 / 127 | 41 / 47 / 90 |
| tour 2 : think médian / moyen | 166 / 525 | 175 / 551 | 179 / 515 | 210 / 619 |
| tour 2 : think non fermé au cap 2 400 (sur 18) | 2 | 3 | 1 | 2 |
| tour 2 : première action edit / bash / read | 8 / 8 / 0 | 6 / 8 / 1 | 7 / 10 / 0 | 7 / 9 / 0 |
| ARC thinking : think médian / moyen / max | 74 / 189 / 3 243 | 60 / 130 / 1 231 | 72 / 215 / 2 831 | non mesuré |
| ARC thinking : bonnes réponses sur 40 | 38 | 37 | 37 | non mesuré |
| ARC sans thinking, sur 100 | 96 | 97 | 96 | non mesuré |

- Second tour : la tâche `nan` (cause ambiguë) fait le surraisonnement à elle seule. Médiane 2 400 (cap) pour XL, CC et B1n + narrative, 1 919 pour B1n. Les cinq autres tâches restent entre 33 et 498 tokens.
- ARC avec thinking : la somme baisse de 31 % pour CC (rapport des sommes 0,69), portée par quelques items très longs (maximum 3 243 pour XL, 1 231 pour CC). L'item médian ne bouge pas (74 → 60) et p = 0,079. C'est le seul signe allant dans le sens annoncé par Concept ; il n'atteint pas le seuil.
- B1n contre XL : aucune différence nette sur les quatre mesures.
- B1n + narrative contre B1n, sous le prompt pi : aucune différence nette (tour 1 somme 583 → 529 ; tour 2 3 000 → 3 444). Le surcoût du bloc vu en P2h sur question nue ne se retrouve pas au premier tour sous pi.

## Limites

- Voir « ce que la grille n'a pas reproduit » : résultat nul sur une grille qui ne déclenche pas le comportement visé. Ce n'est pas une preuve que Concept ne fait rien.
- Historique du second tour figé, le même pour tous ; qualité des réponses non jugée.
- 12 tâches, 3 seeds ; le cap de 2 400 censure la tâche `nan`.
- CC et XL : imatrix différentes.
- Règle de souveraineté non mesurée sur CC.
