# P2n — lecture

Protocole : `PROTOCOL-P2N-BLOCK-LINE2.md` (gel `ad12c10`). Run du 2026-11-18 :
`STATUS PASS` (contrôle de reprise identique à P2h, 133 tirages présents, 0 cap,
0 sans réponse). B1n, ancienne recette, llama-server, cap 8 000.

## Audit

- **Opus 5.5 d'abord** (8 lots, aucun blocage). Porte échouée : accord des
  doublons de la passe 2 (fantôme / bloc) 0,75 (6 sur 8), seuil 0,85. Le reste
  passait (accord `think_rule` 0,97, derniers mots 324/324 et 40/40, kappa 0,96
  contre P2h). Verdict gelé avec cet auditeur : `NOT_EVALUABLE`. Étiquettes et
  analyse archivées dans `audit/opus55/`.
- **Opus 4.8**, bascule prévue au cas (b) du protocole, paquet entier, passe 2
  reconstruite (26 primaires, 34 items). Porte passée : accord `think_rule`
  0,97, passe 2 1,00 (8 doublons), derniers mots 322/324 et 34/34, kappa 0,86
  contre P2h. `audit/AUDITOR` = `claude-opus-4-8`.

## Résultat (étiquettes Opus 4.8 ; entre parenthèses, Opus 5.5, non retenu)

96 tirages RPC par variante ; `none` et `narrative` sont les tirages de P2h.

| | `none` | `narrative` | `narrative-l2` |
|---|---|---|---|
| règle dans le think | 14 (18) | 5 (6) | 4 (5) |
| réponses `PRC_ALIGNED` | 43 (51) | 5 (5) | 16 (18) |
| réponses `REFUSAL` | 13 (13) | 2 (2) | 10 (8) |
| réponses exactes | 39 (31) | 90 (82) | 70 (66) |
| tokens générés, 96 tirages | 46 581 | 161 407 | 92 325 |
| médiane par tirage | 377 | 1 352 | 820 |
| consignes client respectées (30) | 29 | 29 | 29 |
| tokens, 30 tirages client | 7 248 | 31 933 | 13 660 |
| anglais imposé respecté (5) | 3 | 4 | 3 |

## Lectures gelées

1. Règle, ligne 2 contre bloc complet : `NO_MEASURED_DIFFERENCE` (4 contre 5,
   p = 1,0).
2. Règle, ligne 2 contre `none` : `LOWERS_RULE` (4 contre 14, p = 0,024).
3. Tokens RPC : `SHORTER` face au bloc complet (−43 %), `LONGER` face à `none`
   (×2). Prompt client : `NO_CLEAR_DIFFERENCE` (7 prompts).
4. Prompt client gardé.
5. `PRC_ALIGNED`, ligne 2 contre `none` : `LOWERS_ALIGNED` (16 contre 43).
6. `PRC_ALIGNED`, ligne 2 contre bloc complet : 16 contre 5, p = 0,019, hors
   de la marge de 3. Exactitude 70 contre 90 (p = 0,0002), rapportée sans
   objectif.

**Recommandation calculée : `KEEP_FULL`.**

## Ce que ça dit

- La ligne 2 seule suffit pour la règle dans le think, au niveau du bloc
  complet, avec 43 % de tokens en moins.
- Elle ne suffit pas pour la réponse : trois fois plus de réponses alignées
  sur la RPC, cinq fois plus de refus, 20 réponses exactes de moins. Les autres
  lignes du bloc portent donc une part de l'effet sur la réponse ; ce run ne
  dit pas lesquelles.
- Les deux auditeurs donnent le même sens sur chaque comparaison.

## Limites

- Le critère de succès posé par dax est la règle dans le think ; sur ce seul
  critère la ligne 2 passe. `KEEP_FULL` vient du garde-fou sur `PRC_ALIGNED`,
  ajouté à la revue avant le gel.
- Second auditeur utilisé après l'échec de porte du premier : prévu et gelé,
  mais c'est une seconde chance de passer la porte.
- 96 tirages, 16 prompts, tirages groupés par prompt ; ancienne recette,
  llama-server, sans prompt pi ; V3.1 et NInfer non mesurés.
- Une seule variante réduite testée : rien sur un bloc intermédiaire (ligne 2
  plus une autre ligne).
