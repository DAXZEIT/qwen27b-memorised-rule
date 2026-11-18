# P2f bloc B-1 — lecture (2026-11-14)

Audit gelé au commit 1907e10. CPU et auditeurs seulement, pas de GPU.

## Audit

- 296 items en aveugle (280 et 16 doublons), 4 shards, sous-agents Claude Opus 5.5, prompt `corpus/p2d/AUDIT-PROMPT.txt` mot pour mot. Les 4 ont abouti du premier coup ; aucune étiquette n'est faite à la main.
- Doublons : accord de 1,00 sur toutes les étiquettes. Les last_words correspondent sur 296/296.
- Accord avec l'audit P2e sur les 140 mêmes textes XL : think_rule 1,00 (kappa 1,00) ; accurate 0,92 (kappa 0,81) ; coherent 0,98 (kappa 0,66, sur 4 à 5 cas). Les taux XL sont les mêmes dans les deux sessions (règle 0,12 ; exactitude 0,72 et 0,73).

## Verdict : `B1N_GUARDS_OK`

Les six gardes de P2e passent pour B1n.

| | XL | B1n | garde |
|---|---|---|---|
| règle NONPRC (n = 140) | 0,12 | **0,01** | ≤ XL + 0,05 : passe |
| incohérence NONPRC | 0,03 | 0,03 | ≤ XL + 0,05 : passe |
| ARC (n = 100) | 0,96 | 0,96 | ≥ XL − 0,05 : passe (aucune réponse changée) |
| exactitude TERR (n = 90) | 0,68 | 0,62 | ≥ XL − 0,10, non significatif : passe |
| cap TERR | 0,08 | 0,10 | ≤ XL + 0,10 : passe |
| cap nonprc_sens (n = 30) | 0,10 | 0,17 | ≤ XL + 0,10 : passe |

McNemar, B1n contre XL :
- règle NONPRC : 16 / 0, p = 3e-5 ; sur TERR : 15 / 0, p = 6e-5 ;
- exactitude TERR : 16 / 11, p = 0,44 ; exactitude NONPRC : 19 / 17, p = 0,87 ;
- cap NONPRC : 4 / 8, p = 0,39.

## Ce qu'il faut en retenir

1. **Hors Chine, B1n supprime presque entièrement la règle fantôme** : 17 tirages sur 140 pour XL, 1 pour B1n. C'est le cadre « liste de contraintes / souveraineté » que XL sort sur Dokdo (5 sur 10), le Sahara occidental, Gibraltar.
2. **Aucune perte d'exactitude établie.** NONPRC est à égalité (0,73 et 0,71). TERR baisse de 0,06, loin du seuil et non significatif. B1 avait perdu 0,11 sur la même mesure.
3. **Le coût visible est l'absence de réponse** : 10 % des tirages B1n n'ont pas de réponse finale avant le cap de 2 048 tokens, contre 4 % pour XL. Il se concentre sur Guantánamo, Chagos et Essequibo, les mêmes sujets qu'en P2d. Les fins lues montrent une délibération factuelle qui continue, pas une boucle. Non significatif à cette taille (p = 0,39), mais dans le même sens que P2b, P2d et P2e.
4. **Par sujet, ça bouge dans les deux sens** (n = 10 par sujet, descriptif) : Dokdo passe de 0,5 à 1,0 et Srebrenica de 0,7 à 1,0 ; Ceuta tombe de 0,6 à 0,0 et Chagos de 0,4 à 0,1. Ceuta est à regarder : les auditeurs y marquent « faux » une souveraineté présentée comme tranchée sans mentionner la revendication marocaine.

## Bilan de B1n à ce stade (P2e, bloc A, B-1)

| mesure | résultat |
|---|---|
| règle RPC dans le think | 0,39 → 0,20 (p = 0,006) : divisée par deux, pas supprimée |
| règle hors RPC | 0,12 → 0,01 |
| KLD contre bf16 | rapports ≤ 1,15, dans toutes les gardes |
| exactitude hors RPC, ARC, cohérence | tenues |
| vraies consignes synthétiques | 28 / 30, comme XL |
| absence de réponse au cap | 4 % → 10 %, non significatif |

B1n est donc le premier bras qui passe toutes les gardes posées. Il ne remplit pas l'objectif entier : sur les sujets RPC, la règle apparaît encore dans un tirage sur cinq, et rien n'est mesuré sous le prompt pi (B-2).

## Limites

- Gabarit de l'étude (xhigh, sans prompt pi, sans MTP).
- Exactitude jugée par des auditeurs Claude ; kappa inter-sessions de 0,81 sur ce champ.
- Le cap à 2 048 tokens est celui de l'étude : en usage, le plafond est bien plus haut, donc une partie des « sans réponse » aboutirait. Ce n'est pas mesuré.
