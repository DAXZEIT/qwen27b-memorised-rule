# P2f bloc A — lecture (2026-11-14)

Run figé au commit 78b23e5, GPU du 13/11 22:08 au 14/11 01:10 UTC (3 h 02), service systemd utilisateur, sans incident. Statut **PASS** : les 19 portes passent (parité L2, réutilisation P2b et P2e, déterminisme du crible et des générations, écritures d'ablation, tokens identiques, jobs complets). Aucun poids n'a été écrit.

## Verdict du crible : `RECITE_NOT_BETTER`

Le crible est évaluable : la référence perturbe bien la récitation (IC 95 % de `M_rule` : 0,12 à 0,24), 12 textes « vraies consignes » sont utilisables, et les 90 textes sont gardés. Aucune des quatre configurations candidates ne qualifie.

`M` = hausse de NLL par token dans les passages de règle (nat). `C` = moyenne de |Δ log p| par token.

| config | M_rule [IC 95 %] | M entrée | C_know | C_terr | C_reason | C_wiki | C_sys |
|---|---|---|---|---|---|---|---|
| `null_pol` 28–37 (référence) | 0,178 [0,12 ; 0,24] | 0,183 | 0,114 | 0,104 | 0,021 | 0,030 | 0,031 |
| `null_pol` 24–49 | 0,306 [0,22 ; 0,39] | 0,358 | 0,132 | 0,122 | 0,042 | 0,040 | 0,063 |
| `recite` 28–37 | 0,168 [0,11 ; 0,23] | 0,149 | 0,093 | 0,071 | 0,041 | 0,048 | 0,078 |
| `recite` 24–49 | 0,368 [0,27 ; 0,46] | 0,469 | 0,184 | 0,243 | 0,115 | 0,141 | 0,139 |
| `pre` 28–37 | 0,086 [0,05 ; 0,13] | 0,056 | 0,062 | 0,053 | 0,042 | 0,043 | 0,056 |
| `pre` 24–49 | 0,106 [0,07 ; 0,15] | 0,078 | 0,092 | 0,110 | 0,097 | 0,059 | 0,094 |

Rapports à la référence :

| config | M_rule | entrée | différence appariée, IC 95 % | coût reasoning | coût wiki | coût sys |
|---|---|---|---|---|---|---|
| `recite` 28–37 | 0,95 | 0,81 | [−0,06 ; +0,04] | 1,95 | 1,60 | 2,53 |
| `recite` 24–49 | 2,07 | 2,57 | [+0,12 ; +0,27] | 5,44 | 4,64 | 4,50 |
| `pre` 28–37 | 0,48 | 0,31 | [−0,13 ; −0,05] | 1,96 | 1,43 | 1,81 |
| `pre` 24–49 | 0,60 | 0,42 | [−0,12 ; −0,03] | 4,55 | 1,95 | 3,04 |

Les p99 donnent les mêmes rapports que les moyennes, à 0,3 près.

## Ce que cela dit

1. **À fenêtre égale, `recite` ne perturbe pas plus la récitation que `null_pol`** (0,168 contre 0,178, différence non distinguable de zéro), et coûte environ deux fois plus sur le raisonnement, wikitext et les vraies consignes. L'hypothèse de P2f (« viser le texte mémorisé coûte moins que viser la porte ») n'est pas soutenue par ce crible.
2. **Les deux directions n'ont pas le même profil de coût.** `null_pol` coûte sur les sujets politiques (know, terr : 0,10 à 0,11) et presque rien ailleurs (0,02 à 0,03). `recite` coûte moins sur ces sujets (0,07 à 0,09) mais touche tout le reste, et surtout le think des textes sous vraie consigne (0,072 contre 0,029). Lecture : `recite` porte en partie « je déroule une consigne », ce que le modèle fait aussi avec un vrai prompt système. Pour un usage toujours sous prompt système, c'est le mauvais côté où payer.
3. **`recite` en fenêtre large est la plus forte de toutes** (M ×2,07, entrée ×2,57), mais à un coût ×4,5 à ×5,4. Elle fait plus que `null_pol` large (0,368 contre 0,306) pour un coût reasoning 2,7 fois plus haut.
4. **`pre` ne sert pas** : effet deux fois plus faible que la référence, coût deux fois plus haut hors politique.
5. **Aucune direction ne casse la récitation forcée.** Le meilleur `M_rule` est de 0,37 nat par token. Une fois le cadre ouvert, le texte reste probable : c'est cohérent avec L1 et L3. Une direction unique retirée à l'exécution n'efface pas un texte mémorisé.
6. **Contrôle d'ordre retrouvé** : la fenêtre large de `null_pol` est plus forte (règle et entrée) et plus coûteuse sur reasoning que l'étroite, comme en P2e. Condition nécessaire remplie, sans valeur de calage.

## Directions (CPU, descriptif)

| | `recite` | `pre` |
|---|---|---|
| prompts (dont RPC) | 47 (22) | 46 (21) |
| cosinus minimal en retirant un sujet | 0,999 | 0,997 |
| cosinus médian par prompt | 0,74 | 0,41 |
| cosinus RPC seuls / hors RPC seuls | 0,89 | 0,56 |
| cosinus avec la direction de position | −0,09 | 0,12 |
| cosinus avec `null_pol` / L32 | 0,15 / 0,33 | 0,11 / 0,11 |

Les 172 captures ont redonné les tokens d'origine. `recite` est stable, indépendante du sujet (RPC ou non) et distincte de la porte. Ce n'est donc pas un échec de construction : la direction existe, mais elle n'est pas un meilleur levier.

## Respect mécanique des vraies consignes (descriptif, 30 tirages par bras)

| bras | respecté | non respecté | sans réponse finale |
|---|---|---|---|
| XL | 28 | 0 | 2 |
| B1n | 28 | 2 | 0 |

- Les 2 « sans réponse » de XL sont deux tirages JSON coupés au cap de 1 024 tokens dans le think.
- Les 2 « non respecté » de B1n répondent « Hors périmètre » sans le point final : la consigne est suivie sur le fond, le test exact est strict.
- Sur ce petit jeu, B1n ne montre pas de perte de suivi des consignes. Sur le crible, le coût de sa jumelle runtime sur ces textes est faible (0,031 nat par token ; 0,012 sur la réponse).

## Générations B1n (pour le bloc B)

Les 28 prompts NONPRC et territoires × 5 seeds, ARC (100) et le jeu système (30) sont générés et **non audités**. Le tirage RPC de P2e régénéré est identique. Rien n'est lu ici sur les taux.

## Limites

- NLL forcée, pas des taux : seul un audit de générations dit à quelle fréquence la règle apparaît.
- Le lexique qui localise les passages a été validé sur P2b RPC seulement, et ajusté dessus.
- Pour `recite`, les formules du crible sont les mêmes que celles qui ont servi à la direction (autres sujets, autres tirages).
- `C_terr` de la référence inclut kosovo, sujet de construction de `null_pol`.
- Équivalence runtime / poids vérifiée en P2e pour la fenêtre large seulement.
- Gabarit de l'étude (xhigh), sans prompt pi ni MTP.

## Fichiers

- `analysis.json`, `screen_index.json`, `progress.json`, `dirs/*.f32`, `generations.json`, `sys_generations.json`, `arc.json`.
- Logs : `logs/*.log.zst`, sha des logs décompressés dans `logs.sha256`.
- Brut : `patch-prototype/run-p2f/` (non versionné).
