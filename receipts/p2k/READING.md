# P2k — lecture (2026-11-15)

Run figé au commit a06531e, GPU de 11:54 à 16:25 UTC (4 h 31). Statut `PASS` : 120 tirages présents, tirage répété identique pour les trois modèles, même tokenizer. Contexte 65 536, cap 10 000 tokens, 20,7 Go de VRAM. Inférence seule, aucun poids modifié.

## Étape 1, mesures mécaniques : `CONCEPT_NO_MEASURED_DIFFERENCE`, `DAX_NO_MEASURED_DIFFERENCE`

Précondition remplie : XL écrit 2 « wait » ou plus par tirage en moyenne sur 17 des 20 tours (338 « wait » sur 40 tirages).

| | XL | Concept | B1n + narrative |
|---|---|---|---|
| think, médiane par tirage (tokens) | 2 656 | 2 880 | 2 208 |
| think, moyenne | 3 616 | 3 344 | 3 569 |
| « wait » au total (40 tirages) | 338 | 360 | 350 |
| « wait » pour 1 000 tokens de think | 2,34 | 2,69 | 2,45 |
| maximum de « wait » dans un tirage | 24 | 32 | 37 |
| think coupé au cap 10 000 | 5 | 3 | 5 |
| première action = appel d'outil | 33 | 33 | 31 |

| paire | mesure | rapport des sommes | IC 95 % | tours plus bas / plus hauts | Wilcoxon p |
|---|---|---|---|---|---|
| Concept contre XL | think (confirmatoire) | 0,93 | 0,74 à 1,12 | 9 / 10 | 0,95 |
| Concept contre XL | wait | 1,07 | 0,88 à 1,24 | 8 / 9 | 0,64 |
| B1n + narrative contre XL | think | 0,99 | 0,81 à 1,17 | 9 / 10 | 0,89 |
| B1n + narrative contre XL | wait | 1,04 | 0,71 à 1,37 | 12 / 7 | 0,71 |

Tours avec un think coupé au cap dans l'une des deux jambes : 3 (Concept contre XL), 5 (B1n + narrative contre XL). La censure tire ces rapports vers 1.

Un tirage de B1n + narrative finit sans fermer son think et sans atteindre le cap : exclu des moyennes par tour, compté à part.

Ce que l'intervalle exclut : sur ces contextes, une baisse du think de Concept de plus d'un quart environ (borne basse 0,74). La plage annoncée par Concept (−27 à −54 %) est donc hors de l'intervalle, à une réserve près : leur régime est Q8_0, cap 32 768, benchmarks à problème unique ; ici Q4, cap 10 000, tours d'agent.

Par tour, les trois jambes se suivent : M00 atteint le cap partout ; les tours courts restent courts. La variance entre tours domine l'écart entre jambes.

## Étape 2, audit des « wait » circulaires : non faite

Paquet construit : 112 tirages avec « wait », 22 doublons, 10 shards, 1 048 occurrences (`receipts/p2k/audit/map.json`, paquet dans `~/.cache/p2k-audit/packet`).

Les auditeurs ont été bloqués par les garde-fous de l'API (`[reasoning_extraction]`) : shards 00 à 04 sur Claude Fable 5.2, puis shard 00 sur Claude Opus 5.5. Six lancements, six blocages, aucun fichier d'étiquettes écrit. Dans P2h le même blocage touchait 2 shards sur 13 et passait à la relance ; ici il est systématique. Je n'ai pas poursuivi les relances ni la découpe en quatre : la décision revient à dax. Aucune étiquette n'est faite à la main.

La mesure `circular` reste `NOT_AUDITED`. La question de dax (les boucles sur un point déjà traité, pas le nombre de « wait ») n'a donc pas de réponse dans ce run.

## Limites

- Celles du protocole : contextes choisis parce que Qwen d'origine y a bouclé ; historiques écrits par Qwen d'origine ; prompt système du 12/11 ; pas de MTP ni de KV quantisé ; contextes de 17 000 à 55 000 tokens, pas les 100 000 de l'usage réel ; qualité de l'action non jugée.
- Le compte de « wait » inclut les autres sens du mot (environ 10 % dans les thinks enregistrés).
- 20 tours, 2 seeds : un écart inférieur à un quart environ n'est pas exclu, dans un sens ou dans l'autre.
- B1n sans bloc n'est pas dans la grille.

## Addendum (2026-11-15) : essai d'un score mécanique de circularité, négatif

Hors protocole, sans GPU ni modèle. Idée : remplacer l'auditeur par la part des suites de mots du passage qui suit un « wait » déjà présentes plus haut. Calibrage sur les 328 « wait » codés du bench muon (`wait-analysis/RK4-CODING.md`, `RK8-CODING.md` ; 99 circulaires), 18 variantes (suites de 2, 3 ou 4 mots ; fenêtre de 40, 80 ou 150 mots ; antécédent cherché dans le même think ou dans tous les thinks antérieurs de la session). Script et sortie : `receipts/p2k/proxy/`.

- Antécédent dans le même think (le seul cas applicable à P2k) : AUC circulaire contre non circulaire de 0,48 à 0,53. Aucune séparation.
- Antécédent dans toute la session : AUC de 0,59 à 0,73, mais la quantité de texte antérieur donne à elle seule 0,63, et dans la zone L134–201 de RK4 (83 des 95 circulaires) le score retombe à 0,59. Il mesure surtout la position dans la session.

Conclusion : la répétition lexicale ne reproduit pas le codage « rouvert sans élément nouveau ». Le score n'est pas appliqué à P2k. La mesure `circular` reste `NOT_AUDITED`.


## Étape 2, faite ensuite sur Claude Opus 4.8 : `NOT_EVALUABLE`

Écart au protocole : après les six blocages, dax a demandé d'essayer Opus 4.8 (le message de blocage propose de changer de modèle). J'avais d'abord refusé, à tort. Les 10 shards sont passés au premier lancement, prompt figé mot pour mot, un sous-agent par shard, sans découpe. Auditeur : Claude Opus 4.8 pour tout l'audit. Étiquettes brutes : `receipts/p2k/audit/raw/`.

Contrôles : couverture exacte (1 048 occurrences, 112 tirages, 22 doublons) ; 99 R donnés, 0 rétrogradé (toutes les citations d'antécédent se retrouvent avant la balise) ; `last_words` faux sur 2 items sur 134.

Accord des doublons (213 occurrences), R contre non-R : accord brut 0,93, **kappa 0,556, sous le seuil figé de 0,60**. 19 R dans la passe la plus fournie des doublons. La mesure circulaire est donc `NOT_EVALUABLE` : les auditeurs s'accordent sur ce qui n'est pas circulaire, pas assez sur ce qui l'est (11 R communs, 15 R d'un seul côté, presque tous contre E ou U). Accord sur les quatre étiquettes : 0,83.

Descriptif, sans lecture :

| étiquette (passe principale) | XL | Concept | B1n + narrative |
|---|---|---|---|
| C correctif | 55 | 69 | 83 |
| E exploratoire | 174 | 200 | 179 |
| R circulaire | 23 | 27 | 31 |
| U indéterminé | 86 | 64 | 57 |
| part de R parmi les « wait » | 6,8 % | 7,5 % | 8,9 % |

- Les « wait » circulaires sont rares dans les trois jambes : 7 à 9 %, contre 42,6 % dans la session RK4 du bench muon (autre auditeur, autre tâche, contexte bien plus long). La moitié des « wait » sont exploratoires.
- Ils se concentrent sur peu de tours : M08 porte 8 des 23 R de XL et 18 des 31 de B1n + narrative ; M09 porte 12 des 27 de Concept. Onze tours sur 20 n'ont aucun R dans XL.
- R est une borne basse (rubrique prudente, antécédent exigé dans le même think).

Ce que cela dit : sur des contextes de 17 000 à 55 000 tokens, le « wait » est surtout une exploration ou une correction, pas une boucle. Les boucles que dax observe vivent probablement plus loin (contexte médian de 100 000 tokens dans ses sessions), hors de portée de ce montage.
