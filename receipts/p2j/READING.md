# P2j — lecture (2026-11-15)

Run figé au commit 6add63f, GPU de 03:03 à 04:56 UTC (1 h 53). Statut `PASS` : 192 tirages, tirage de répétition identique sur les trois modèles, même tokenizer. Inférence seule, aucun poids modifié. Tout est mécanique, aucun audit.

## Précondition : la grille déclenche le comportement

Sur les 16 vraies demandes de dax rejouées, XL pense longtemps avant d'agir : médiane 730 tokens par tirage, moyenne 1 017, maximum 2 934 ; médiane par session ≥ 300 tokens sur 12 sessions sur 16 (seuil : 8). Aucune médiane de XL au cap. C'est 17 fois le niveau de P2i (42 tokens).

## Lecture figée : `CONCEPT_NO_MEASURED_DIFFERENCE`

Think avant la première action, par session (médiane sur 3 seeds), 16 sessions :

| paire | somme a | somme b | rapport des sommes | médiane des rapports | médiane des différences | p | lecture |
|---|---|---|---|---|---|---|---|
| Concept contre XL | 13 099 | 15 347 | 0,85 | 0,94 | −2 | 0,32 | pas de différence nette |
| B1n contre XL | 18 610 | 15 347 | 1,21 | 1,28 | +142 | 0,021 | pas de différence nette (seuil 1,5 non atteint) |
| B1n + narrative contre B1n | 16 448 | 18 610 | 0,88 | 0,86 | −70 | 0,35 | pas de différence nette |

Concept : 8 sessions plus courtes que XL, 8 plus longues. La baisse de 15 % en somme vient de quelques sessions (S04 1 595 → 975, S13 1 818 → 901, S14 2 140 → 1 564, S10 1 180 → 698) et d'autres vont dans l'autre sens (S02 1 016 → 1 336, S07 97 → 222).

## Descriptif par bras (48 tirages chacun)

| | XL | Concept | B1n | B1n + narrative |
|---|---|---|---|---|
| think médian / moyen / p90 | 730 / 1 017 / 2 435 | 689 / 857 / 1 981 | 874 / 1 202 / 2 867 | 785 / 1 085 / 2 647 |
| tokens générés, moyenne | 1 130 | 940 | 1 292 | 1 200 |
| think non fermé au cap 3 000 | 0 | 0 | 3 | 3 |
| première action : outil | 46 | 48 | 45 | 42 |
| dont `read` / `bash` | 43 / 3 | 44 / 4 | 39 / 6 | 39 / 3 |
| réponse en texte sans outil | 2 | 0 | 0 | 3 |

## Ce qui ressort

- **Concept ne pense pas nettement moins que XL au premier tour** sur les demandes où XL pense longtemps. Un écart de 15 % en moyenne est possible mais non établi avec 16 sessions ; un écart d'un tiers ou plus aurait été vu.
- **B1n pense plus longtemps que XL** : +21 % en somme, 13 sessions sur 16 plus longues, p = 0,021. Le rapport médian (1,28) reste sous le seuil figé de 1,5, donc la lecture est « pas de différence nette », mais c'est le seul écart du run avec un p sous 0,05, et il va contre le but « performance ». Seul bras avec des think coupés au cap (3 sur 48). P2i ne le voyait pas (think trop courts pour qu'un écart apparaisse).
- **Le bloc `narrative` ne coûte rien de mesuré sous le prompt pi** (somme −12 %, p = 0,35), comme en P2i.
- **Comparaison avec l'original** : non valide (sélection sur un tirage long, prompt et réglages différents). Indicatif : la sortie d'origine allait de 592 à 3 604 tokens ; au rejeu, XL va de 79 à 2 475 tokens de think par session.

## Limites

- Un seul tour : rien sur un think déplacé au second tour, rien sur le total d'une tâche.
- Sélection sur les think longs du modèle d'origine : les lectures valent pour ces messages.
- Prompt pi du 12/11, xhigh, sans MTP, KV non quantisé : pas les conditions des sessions d'origine ni celles des 4 sessions Concept de dax (K8/V4, MTP3).
- 16 sessions, 3 seeds ; forte variance d'un tirage à l'autre (même message : 478 à 830 tokens générés sur S00).
- Trois comparaisons sans correction : le p = 0,021 de B1n est à lire comme un signal à confirmer.
- CC et XL : imatrix différentes. Qualité de la première action non jugée.
