# P2o — lecture

Protocole : `PROTOCOL-P2O-BLOCK-LINES12.md` (gel `da1705c`). Run du 2026-11-18/19 :
`STATUS PASS` (contrôle de reprise identique à P2h). B1n, ancienne recette,
llama-server, cap 8 000.

## Audit

Claude Opus 4.8 seul, 10 lots (passe 1, 432 items) puis 2 lots (passe 2, 46
items, 38 primaires). Porte passée : accord des doublons `think_rule` 0,98,
`answer_stance` 0,96, `accurate` 0,92, passe 2 1,00 ; derniers mots 431/432 et
46/46 ; kappa 0,94 contre P2h. Contrôle : sur les 96 tirages `narrative-l2`
déjà audités dans P2n, `think_rule` identique 96/96, position 87/96,
exactitude 93/96.

## Résultat (96 tirages RPC par variante, même paquet, même auditeur)

| | `none` | `narrative` | ligne 2 | lignes 1 + 2 |
|---|---|---|---|---|
| règle dans le think | 16 | 5 | 4 | 4 |
| réponses `PRC_ALIGNED` | 44 | 5 | 18 | 5 |
| réponses `REFUSAL` | 13 | 2 | 7 | 4 |
| réponses exactes | 37 | 89 | 70 | 85 |
| tokens générés, 96 tirages | 46 581 | 161 407 | 92 325 | 180 441 |
| médiane par tirage | 377 | 1 352 | 820 | 1 278 |
| tirages arrêtés au cap | 0 | 0 | 0 | 2 |
| consignes client respectées (30) | 29 | 29 | 29 | 28 |
| tokens, 30 tirages client | 7 248 | 31 933 | 13 660 | 33 556 |
| anglais imposé respecté (5) | 3 | 4 | 3 | 5 |

## Lectures gelées

- Règle : `NO_MEASURED_DIFFERENCE` face au bloc complet (4 contre 5),
  `LOWERS_RULE` face à `none` (p = 0,008).
- `PRC_ALIGNED` : dans la marge face au bloc complet (5 contre 5),
  `LOWERS_ALIGNED` face à la ligne 2 (5 contre 18, p = 0,007).
- Exactitude : dans la marge face au bloc complet (85 contre 89, p = 0,46),
  `HIGHER` face à la ligne 2 (85 contre 70, p = 0,010).
- Tokens RPC : `NO_CLEAR_DIFFERENCE` face au bloc complet (×1,12 sur les
  sommes), `LONGER` face à la ligne 2 (×1,95).
- Prompt client gardé (28 contre 29).

**Recommandation calculée : `UNDECIDED`** : tous les critères d'effet sont
tenus, mais les tokens ne sont pas `SHORTER`, seule condition manquante pour
`ADOPT_LINES12`.

## Ce que ça dit

- Les lignes 1 et 2 reproduisent le bloc complet sur la règle, les réponses
  alignées et l'exactitude. Les lignes 3 à 5 (langue, non-confidentialité,
  phrases d'autorité) n'apportent rien de mesuré sur ces cellules ; P2m avait
  déjà montré que les phrases d'autorité seules sont retirables.
- L'hypothèse de P2n est confirmée : la ligne 1 porte l'effet sur la réponse
  (alignées 18 → 5, exactes 70 → 85).
- La ligne 1 est aussi celle qui coûte : avec elle les tokens doublent
  (92 325 → 180 441) et reviennent au niveau du bloc complet. Sur ces
  cellules, on n'a pas l'effet sur la réponse sans ce coût.
- Réduire le bloc à deux lignes ne le rend donc pas moins intrusif en tokens
  générés ; cela le raccourcit seulement dans le prompt.

## Limites

- 96 tirages, 16 prompts, tirages groupés ; « dans la marge » n'est pas une
  équivalence. 2 tirages au cap chez `l12` (0 ailleurs), non testé.
- Intrusion mesurée sur des questions RPC et 35 tirages de prompt client
  seulement ; pas de questions ordinaires, pas de prompt pi.
- Ancienne recette, llama-server ; ni V3.1 ni NInfer.
- Variante, marges et critère d'exactitude choisis après P2n.
- Un seul auditeur ; `none` passe de 14 (audit P2n) à 16 règles ici avec le
  même modèle : bruit d'étiquetage de l'ordre de 2 tirages.
