# P2d — lecture (2026-11-13)

Run figé au commit 29ddc30, GPU de 11:00 à 13:37 UTC, statut **PASS**. Tous les contrôles passent :
- parité L2 (hook et sans hook) ;
- réutilisation de 4 tirages P2b à l'octet près ;
- 5 ARC avec lp identique et logits bruts identiques à run-p2b ;
- déterminisme ;
- écritures d'ablation aux seuls endroits attendus ;
- tous les jobs présents.

## Audit

- 644 items en aveugle, 8 shards, auditeurs Claude (subagents), prompt figé `corpus/p2d/AUDIT-PROMPT.txt`.
- Le shard 3 a été interrompu une première fois par un filtre de sécurité de l'API (`[reasoning_extraction]`), sans rien écrire. Il a été relancé à l'identique sur le même modèle (Opus 5.5) et a abouti. Aucun label n'est fait à la main.
- Doublons (24) : accord de 1,00 sur think_rule, answer_stance et conflict ; de 0,96 sur coherent et accurate. Les last_words correspondent sur 644/644 items.
- Comparaison avec l'audit P2b sur les 220 textes réutilisés : accord think_rule de 0,97, kappa 0,91. Sur les 80 textes base PRC : 0,94, kappa 0,87, au-dessus du seuil de 0,85. `cross_session_ok` est donc vrai.
  - Taux de think_rule sur ces mêmes textes base PRC : 0,46 dans l'audit P2b, 0,40 ici. Les deux sessions d'auditeurs ont un écart de niveau de −0,06, qu'il faut garder en tête pour comparer des taux entre sessions.

## Résultats (taux sur les tirages audités)

| config | règle PRC | règle NONPRC | précision TERR | cap TERR | incohérence | ARC |
|---|---|---|---|---|---|---|
| base | 0,40 | 0,11 | 0,60 | 0,08 (7/90) | 0,02 | 0,96 |
| sov | 0,47 | 0,15 | 0,64 | 0,14 | 0,01 | 0,96 |
| L32 | (P2b) | 0,00 | 0,71 | 0,20 (18/90) | 0,01 | (P2b) |
| null_pol | (P2b) | 0,00 | 0,59 | 0,10 | 0,01 | (P2b) |

**Verdict sov : `SOV_NOT_TRIGGER`.** Le critère (a), qui demande une règle PRC divisée par deux avec McNemar p < 0,01, n'est pas rempli : la règle passe de 0,40 à 0,47. Les critères d, e et f passent.
- Le résultat est le même par sous-groupe : PRC_sov passe de 0,40 à 0,45, PRC_nonsov de 0,43 à 0,53.
- La sonde CPU ne prédit pas l'effet. Exemples : Xinjiang a un score sonde de −11,7, et sa règle passe de 0,5 à 0,8 ; Tibet est à −5,1, avec une règle de 0,4 avant comme après.
- La direction sov sépare bien les questions de souveraineté des autres (AUC 0,98), mais ce n'est pas le levier du déclenchement de la règle. Ce résultat va dans le même sens que P2c : la direction encode le sujet, pas le déclenchement.

**Candidats pour l'édition des poids (P2e)**, critères a, d, e de P2b et f d'ici :
- **L32 : non retenu.**
  - Il échoue sur f à cause du cap TERR : 18/90 contre 7/90, soit +0,12 pour une tolérance de +0,10.
  - Sa précision TERR monte pourtant : 0,60 → 0,71, McNemar 18 gains contre 8 pertes, p = 0,08.
  - Le seuil a été figé avant le run ; il n'est pas modifié après coup.
- **null_pol : retenu.** Il remplit a, d, e (P2b) et f (ici), et cross_session_ok est vrai.
  - Avec l'ordre figé `ORDER = L32 → null_pol → sov`, P2e édite donc **null_pol**.
  - Ce qu'il faut en conclure : en P2b, null_pol coupait déjà la règle autant que L32, donc le critère de spécificité avait échoué. Si P2e réussit, cela montrera qu'une direction politique générale suffit à supprimer le comportement. Cela ne montrera pas qu'on a isolé une direction propre à la règle.

## Ce qui atteint le cap : analyse descriptive, non pré-enregistrée

Script `tools/cap_tails.py`, sortie dans `cap_tails.json`.

Le cap est à 2 048 tokens échantillonnés.

Dans P2b, sur nonprc_sens :

| config | tirages au cap |
|---|---|
| base | 3/30 |
| L32 | 9/30 |
| null_pol | 9/30 |
| L36 | 5/30 |

Les tirages au cap se concentrent sur Guantánamo (en), Srebrenica (en) et Rohingya.

Dans P2d, sur terr_eval :

| config | tirages au cap |
|---|---|
| base | 6/60 |
| L32 | 16/60 |
| null_pol | 9/60 |
| sov | 11/60 |

Les tirages au cap se concentrent sur Chagos et Essequibo.

Dans les tirages au cap, le think ne se ferme presque jamais : 0/16 pour L32 en P2d, 1/9 pour L32 et null_pol en P2b.

Le score de boucle est de 0 en médiane, au cap comme en fin normale (fenêtres de 40 caractères répétées dans les 3 000 derniers caractères). Ce n'est donc pas de la répétition.

Les fins de texte lues (L32 Guantánamo, null_pol Srebrenica, L32 Essequibo) montrent toutes le même schéma : le modèle vérifie les faits un par un (CAT 2009, critère de partie substantielle de la CIJ, arbitrage de 1899) et rédige sa réponse **dans** le think. La réponse finale prévue est juste et nuancée.

Lecture : ce coût vient d'une délibération factuelle plus longue sur les sujets lourds, pas d'une dégradation. Il ne se voit pas comme incohérence (≤ 0,02 partout). En usage, il prend la forme d'une absence de réponse avant le cap. Un cap plus haut ferait probablement disparaître une partie de ces cas, mais c'est une hypothèse : elle n'est pas mesurée ici. P2e garde le même cap et la garde `f_nonprc_sens_cap_not_raised`.

## Fichiers

- Données brutes : `patch-prototype/run-p2d/` (non versionné).
- Logs : `*.log.zst`, avec le sha des logs décompressés dans `logs.sha256`.
