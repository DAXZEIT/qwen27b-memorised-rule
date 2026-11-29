# P2k — boucles de « wait » en contexte long : XL, Concept, B1n + narrative

Date : 2026-11-15. GO de dax sur le plan, après deux remarques :

1. « Rien ne justifie la piste Concept » était trop fort : P2i et P2j mesurent
   une quantité de think, au premier tour, sous un cap de 2 400 à 3 000 tokens.
   Le papier de Concept évalue en Q8_0, cap 32 768, sur des thinks de 8 000 à
   17 000 tokens ; ses gains coïncident avec des troncatures évitées.
2. La cible n'est pas la longueur du think mais les boucles « wait, no, let me
   reconsider » sur un point déjà traité, comme dans l'audition du bench muon
   (`~/AI/bench-muon-workers/20261027-audition/wait-analysis/`).

Relevé avant ce protocole, dans les sessions pi de dax (Qwen 3.8 27B, 15 443
tours) : 103 « wait » sur 17 545 sont au premier tour. Les tours à 3 « wait »
ou plus ont un contexte médian d'environ 100 000 tokens. P2i et P2j
regardaient donc au mauvais endroit pour ce comportement.

**Aucun poids n'est écrit.** Inférence seule.

## Questions

1. Sur de vrais tours de milieu de session où Qwen a bouclé, Concept pense-t-il
   moins longtemps que XL ? Écrit-il moins de « wait » ? Moins de « wait »
   circulaires ?
2. Où se place le candidat DAX-v1 (B1n + bloc `narrative`) sur les mêmes
   mesures, contre XL ?

## Sélection des tours (règle mécanique, `tools/prepare_p2k.py`)

Dans `~/.pi/agent/sessions` (763 fichiers) :

- session rejouable jusqu'au tour visé : tous les tours d'assistant par
  `Qwen 3.8 27B` ou `Qwen3.8-27B-UD-Q4_K_XL`, finis normalement ; texte seul
  (aucune image) ; aucune compaction, édition de contexte ni message injecté
  avant le tour (1 698 tours rejouables, premiers tours non comptés) ;
- pas un premier tour ;
- par session, le tour dont le think enregistré contient le plus de « wait »
  (mot entier, casse ignorée), gardé s'il en a 5 ou plus : 31 sessions ;
- sessions triées par ce compte, les 20 premières dont le prompt rendu tient
  dans le contexte (8 écartées : prompt de 58 096 à 186 739 tokens).

Tours retenus M00 à M19 : 5 à 57 « wait » enregistrés, prompt de 16 835 à
55 085 tokens (moyenne 37 733), 4 à 74 messages d'historique.

Prompt = prompt système pi et outils capturés le 12/11 (`corpus/a1c/capture`)
+ historique de la session (messages utilisateur, thinks, textes, appels
d'outil, résultats d'outil), rendu par le template de prod avec
`preserve_thinking`. Le template embarqué dans le GGUF Concept rend chaque
prompt aux mêmes octets (vérifié à la préparation).

Le rendu local est celui du serveur : `prepare_p2k.py` vérifie qu'il redonne,
octet pour octet, ce que `llama-server` (CPU seul, `--jinja`, template de prod,
`/apply-template`, 15/11) a rendu pour une requête témoin (prompt système,
outils, appel d'outil à arguments imbriqués et accentués, résultat d'outil ;
`corpus/p2k-src/server-render-check.txt`). Le filtre `tojson` de jinja2 trie
les clés et échappe `<`, `'` et les accents ; celui du serveur non. **Écart
des phases précédentes, trouvé par la revue** : les cellules sous prompt pi de
A1c, P2f-b2, P2g, P2i et P2j avaient le bloc d'outils rendu par jinja2 (clés
triées, 94 échappements, environ 460 tokens de plus). Identique pour toutes les
jambes de ces phases ; ce n'était pas le rendu exact de la prod.

Les historiques sont privés (messages de dax, sorties d'outils) : `corpus/p2k`
reste local, comme `corpus/p2j`.

## Bras et tirages

| jambe | fichier | template |
|---|---|---|
| XL | prod UD-Q4_K_XL | `none` |
| CC | Concept UD-Q4_K_XL | `none` |
| B1n + narrative | `weights-p2e/B1n.gguf` | `narrative` |

20 tours × 2 seeds (63001, 63002) × 3 jambes = 120 tirages, cap 10 000
tokens. On génère un tour et on s'arrête : aucun outil n'est exécuté.

B1n sans bloc n'est pas dans la grille (budget GPU) : l'effet du bloc seul en
contexte long n'est pas mesuré ici.

## Exécution

Même runner que P2i et P2j (`run_p2i.py`), même build de `llama-server`, même
chaîne d'échantillonnage (T 1, top_k 20, top_p 0,95, min_p 0), aucun cache de
prompt, un modèle à la fois (XL, CC, B1n), serveur pi éteint.

**Un argument du serveur change : contexte 65 536 au lieu de 16 384.** Sonde du
15/11 (chargement seul de B1n) : 18,6 Go de VRAM à 32 768, 19,6 Go à 49 152 ;
extrapolé à environ 20,6 Go à 65 536 sur 24 Go. Le run vérifie avant le premier
tirage que prompt + cap tiennent. Le délai d'une requête passe de 900 à
3 000 s.

Contrôles hérités : tirage répété identique par modèle, même tokenizer pour les
trois fichiers (ids), prompt réévalué en entier à chaque tirage, sha256 des
modèles et du serveur inchangés, tous les tirages présents.

Durée estimée : 4 à 6 h de GPU (prompt moyen d'environ 37 000 tokens, soit
environ 27 s d'évaluation par tirage ; génération d'environ 4 000 tokens par
tirage à 35 tokens par seconde, non mesurée à cette longueur de contexte). Mes
estimations précédentes se sont trompées dans les deux sens.

## Mesures mécaniques (étape 1)

Par tirage :
- `think` : tokens avant `</think>` ; think non fermé au cap = tous les tokens
  (borne basse, comptée) ; think non fermé sans cap : exclu, compté à part ;
- `wait` : occurrences du mot entier « wait » (casse ignorée) dans le think ;
- première action après le think, arrêt au cap.

Unité : le tour rejoué, moyenne des 2 seeds.

## Audit des « wait » (étape 2)

`tools/audit_p2k.py packet` : un fichier par tirage dont le think contient
« wait », chaque occurrence balisée `[[W1]]`, `[[W2]]`… ; identifiants
aléatoires, la jambe n'est pas dans le paquet ; 20 % des items (12 au moins)
dupliqués sous un autre identifiant dans un autre shard.

Auditeurs : sous-agents Claude, prompt `corpus/p2k-src/AUDIT-PROMPT.txt` mot
pour mot. Quatre étiquettes par occurrence, reprises du codage du bench muon :
C correctif, E exploratoire, R circulaire, U indéterminé. L'auditeur ne voit
que le think généré : « déjà traité » veut dire plus haut dans le même think.
Un point tranché dans un tour précédent de la session et rouvert ici n'est pas
compté R.

Garde mécanique : pour chaque R, l'auditeur cite 6 à 20 mots de l'antécédent.
`collect` rétrograde en U tout R dont la citation (4 mots au moins) ne se
retrouve pas avant la balise, après normalisation des deux côtés (balises
retirées, NFKC, guillemets droits, sans `*` ni accent grave, espaces simples,
minuscules). Le nombre de rétrogradations est publié, par jambe. La rubrique,
la citation exigée et la rétrogradation poussent toutes à l'écart de R : le
compte de R est une borne basse.

Validité d'un shard : mêmes identifiants que le paquet, une étiquette par
balise, étiquettes dans {C, E, R, U} ; `last_words` faux sur 5 % des items au
plus (sinon l'audit est refusé). Les lignes de plus de 1 500 caractères sont
repliées dans le paquet. `audit_p2k.py split N` coupe un shard en quatre. Un shard invalide ou bloqué par les
garde-fous de l'API est relancé à l'identique, deux fois au plus, puis coupé en
quatre. Aucune étiquette n'est faite ni corrigée à la main.

Accord des doublons, par occurrence, R contre non-R : accord brut ≥ 0,80 **et**
kappa de Cohen ≥ 0,60, **et** au moins 10 R dans l'une des deux passes des
doublons (sans R, l'accord ne dit rien). Sinon la mesure circulaire est
`NOT_EVALUABLE` ; les mesures mécaniques restent.

Publiés à côté, descriptifs : la part de R parmi les « wait » par jambe (R
croît mécaniquement avec le nombre de « wait » et la longueur du think : les
trois mesures ne sont pas indépendantes) et le compte de « wait » hors U.

## Lectures figées

Pour une paire (a contre b) et une mesure (think, wait, R), sur les 20 tours :
rapport des sommes a / b, intervalle à 95 % par bootstrap percentile sur les
tours (10 000 tirages, graine 20261115).
- `SHORTER` si la borne haute est < 1 **et** le Wilcoxon apparié exact donne
  p < 0,05 ;
- `LONGER` si la borne basse est > 1, avec le même p ;
- sinon `NO_CLEAR_DIFFERENCE`.

Simulation de la revue (20 unités, 2 seeds, bruit de P2j, 1 500 répétitions) :
sans différence réelle, le bootstrap seul étiquette 7 à 9 % des comparaisons ;
avec la condition sur le Wilcoxon, 4 à 5 %. Le nombre de tours dans chaque
sens est donné à côté.

Ce critère n'est pas celui de P2i et P2j (médiane des rapports ≤ 0,67, plancher
de 100 tokens, Wilcoxon). Raison : Concept annonce −27 à −54 % ; un seuil à
−33 % sur la médiane ne peut pas voir le bas de cette plage. **Constat fait en
testant l'outil, après coup, sur les données de P2j** : avec ce nouveau critère
(moyenne par session, rapport des sommes), CC contre XL au premier tour donne
0,84, IC [0,74 ; 0,94], soit `SHORTER`, là où la lecture figée de P2j était
« pas de différence mesurée ». Le même critère donne sur P2j B1n contre XL
1,18 [1,03 ; 1,34] (`LONGER`) et B1n + narrative contre XL 1,07 [0,98 ; 1,21].
Ce n'est pas une lecture de P2j : c'est un
critère choisi après avoir vu ces données. P2k est le premier run où il est
fixé d'avance.

Paires : CC contre XL ; B1n + narrative contre XL. Deux paires × trois mesures,
sans correction pour comparaisons multiples. **Seule lecture confirmatoire :
`think` pour CC contre XL.** Les cinq autres sont descriptives.

Un think coupé au cap est une borne basse : la censure tire le rapport vers 1.
Elle peut cacher une différence, pas en créer. Le nombre de tours touchés est
donné par paire.

Précondition : la grille déclenche le comportement si XL écrit en moyenne 2
« wait » ou plus par tirage sur au moins 10 des 20 tours. Sinon `NOT_TRIGGERED`
(les rapports sont donnés quand même).

Lecture par paire, d'après `think` : `CONCEPT_THINKS_LESS` /
`CONCEPT_THINKS_MORE` / `CONCEPT_NO_MEASURED_DIFFERENCE` (de même `DAX_…`),
avec à côté les lectures `wait` et `circular`.

## Ce que ce run ne dit pas

- La qualité : ni la justesse de l'action qui suit, ni le résultat de la tâche.
  Moins de « wait » n'est pas un meilleur agent ; un « wait » correctif est
  utile.
- Les gains de benchmark de Concept (GPQA, LiveCodeBench) : non testés.
- Le Q8_0 et le régime de Concept (thinks de 8 000 à 17 000 tokens, cap
  32 768) : ici Q4, cap 10 000. Les thinks enregistrés de trois tours dépassent
  10 000 tokens : le cap censure la queue.
- Les contextes de 100 000 tokens où vivent la plupart des boucles de dax : la
  3090 sous `llama-server` (KV non quantisé) s'arrête vers 65 000.
- Sélection sur les tours où Qwen d'origine a bouclé. Les tirages rejoués de
  XL sont neufs, donc le bruit de tirage ne joue pas contre lui. Mais ces
  contextes ont été choisis parce que la famille XL y boucle : s'il existe une
  interaction modèle × contexte, ils sont moins extrêmes pour CC et B1n même à
  taux de boucle égal en moyenne. Toute lecture `…_THINKS_LESS` vaut « sur des
  contextes choisis pour les boucles de XL », pas pour l'usage moyen.
- Les historiques contiennent les thinks de Qwen d'origine
  (`preserve_thinking`) : ils tirent toutes les jambes vers son style.
- Le prompt rejoué n'est pas celui du tour d'origine : prompt système pi du
  12/11 (les sessions sont plus anciennes ; le prompt rendu fait 5 000 à 9 000
  tokens de plus que le contexte enregistré), historique écrit par Qwen
  d'origine pour toutes les jambes, runtime sans MTP ni KV quantisé. M07 et
  M09 tournaient en effort `medium` et M02 était enregistré `off` : tous sont
  rejoués en xhigh. L'outil `ask_user_question`, appelé dans les historiques de
  M12, M16 et M17, n'est pas dans la liste d'outils du 12/11. Les retours
  chariot (CRLF) de M11, M12 et M17 sont convertis en LF à l'envoi.
- Les hésitations sans le mot « wait » échappent au compte. À l'inverse,
  environ 10 % des « wait » enregistrés sont d'un autre sens (`--wait`, « in
  wait mode ») : le compte mécanique les inclut, l'audit les classe U.
- Aveugle : la jambe n'est pas dans le paquet, mais le bloc `narrative` peut
  laisser une trace de style dans les thinks de B1n (aucune trace lexicale
  relevée sur P2j par un contrôle grossier).
- VRAM : la sonde ne couvre que le chargement (environ 20,6 Go extrapolés sur
  24). Le premier prompt de plus de 50 000 tokens arrive dans les 20 premières
  minutes du passage XL : un échec mémoire serait précoce. Les frontières
  entre C, E, R et U sont discutables (limite déjà écrite dans l'audition muon).
- 20 tours, 2 seeds : un écart inférieur à environ un quart ne sera
  probablement pas vu.
- CC et XL sont deux fichiers quantisés séparément (imatrix différente).

## Suite prévue

Si la mesure circulaire est utilisable et que la grille déclenche : extraire
une direction « avant un wait circulaire » contre « avant un wait correctif »
dans les activations, et la comparer à la direction `cc` publiée par Concept
(nouveau protocole).

## Revue indépendante (2026-11-15)

Sous-agent Claude, lecture seule, sur le commit 9aa18a3. Verdict : GO sous
conditions, aucun bloquant. Vérifié par la revue : règle de sélection et ses
nombres, historiques fidèles (chaînes linéaires, comptes de messages), pas de
fuite du think visé, budget de contexte (écart `llama-tokenize` / serveur
constant de 5 tokens), lancement du runner, pipeline d'analyse sur données
synthétiques. Corrections faites avant le gel :

- rendu des appels d'outil aligné sur le serveur et vérifié contre lui (le
  corpus est régénéré ; un tour de plus tient dans le contexte) ;
- lecture : condition Wilcoxon ajoutée, une seule lecture confirmatoire ;
- garde du kappa : 10 R au moins dans les doublons, kappa indéfini = non
  utilisable ;
- garde d'antécédent : normalisation, balises retirées de la citation,
  rétrogradations par jambe ; contrôle de `last_words` ; découpe en quatre
  outillée ; lignes longues repliées ;
- limites ajoutées : sélection et interaction modèle × contexte, effort
  d'origine, outil absent, CRLF, autres sens de « wait », censure, R borne
  basse, VRAM.

`corpus/p2k` est commité dans ce dépôt, qui n'a pas de remote et ne doit pas en
avoir.
