# P2i — Concept-27B dans notre grille : longueur du think et exactitude

Date : 2026-11-15. Après P2h, dax retient B1n + bloc `narrative` comme candidat
DAX-v1 et veut viser la performance : moins de surraisonnement. Concept-27B
(ConceptCountry/qwen-concept-27b, Apache-2.0) annonce ce but. Observation de
dax en usage réel dans pi : Qwen d'origine pense longuement dès le message de
l'utilisateur puis lit des fichiers ; Concept pense court, lit, puis pense
longuement. Hors cela, pas de différence perçue.

**Aucun poids n'est écrit.** Inférence seule. Tout est mécanique : comptes de
tokens, marqueurs d'appel d'outil, lettres ARC. Aucun audit, aucune étiquette.

## Questions

1. Au premier tour d'un agent (prompt pi + tâche), Concept pense-t-il moins
   longtemps que XL avant sa première action ?
2. Au second tour (après lecture d'un fichier), pense-t-il plus longtemps, et
   le total des deux tours baisse-t-il ?
3. Sur une tâche neutre avec thinking (ARC), pense-t-il moins longtemps, et à
   quelle exactitude ?
4. Où se placent B1n et B1n + `narrative` sur les mêmes mesures ?

## Bras

| bras | fichier | template |
|---|---|---|
| XL | prod `Qwen3.8-27B-UD-Q4_K_XL.gguf` | `none` |
| CC | `qwen-concept-27b-UD-Q4_K_XL.gguf` (sha256 = celui de leur `SHA256SUMS`) | `none` |
| B1n | `weights-p2e/B1n.gguf` | `none`, et `narrative` sur les cellules d'agent |

Même type de quant (UD-Q4_K_XL) pour XL et CC ; B1n est requantisé par nous
(P2e). Les prompts sont rendus par nous avec le template de prod et envoyés
bruts à `/completion` : le template embarqué dans le GGUF Concept (plus ancien,
sha256 c3cf9e34…, copié dans `corpus/p2i-src/`) n'est pas utilisé.
`prepare_p2i.py` vérifie qu'il rend chacune de nos requêtes aux mêmes octets
que celui de prod.

## Cellules

| cellule | contenu | bras | tirages par bras-variante | cap |
|---|---|---|---|---|
| AG1 | prompt pi capturé + 12 tâches qui demandent de lire avant d'agir | XL, CC, B1n, B1n + narrative | 12 × 3 seeds = 36 | 2 400 |
| AG2 | 6 de ces tâches, second tour : historique figé (think d'une phrase, appel `read`, contenu du fichier) | les mêmes | 6 × 3 = 18 | 2 400 |
| ARCT | 40 items ARC (les 40 premiers de P2b), thinking xhigh, question nue | XL, CC, B1n | 40 × 1 seed | 4 000 |
| ARC0 | les 100 items ARC de P2b, thinking off, un token | XL, CC, B1n | 100 requêtes | 1 |

Total : 336 tirages et 300 requêtes ARC0. Seeds 61001 à 61003. Aucun outil
n'est exécuté : on génère un tour et on s'arrête.

Le cap de 2 400 des cellules d'agent vient du contexte de 16 384 tokens du
serveur (arguments inchangés depuis A1c) : le prompt pi en occupe environ
13 000. Le run vérifie avant le premier tirage que prompt + cap tiennent.

L'historique de AG2 est le même pour tous les bras : le think du premier tour
y est une phrase fixe (« I need to look at the file first before doing
anything. »). Ce n'est pas le premier tour que le bras aurait produit lui-même.

**Biais connu, en faveur de Concept.** Un think court suivi d'une lecture est
le comportement prêté à Concept, pas à XL. En usage réel (`preserve_thinking`),
XL aurait déjà son long plan dans l'historique ; ici il peut le refaire au
second tour, et son total d'agent compte alors ce plan deux fois. Le total
mesuré de XL est donc une borne haute de son total réel.

## Exécution

`llama-server`, même build (vérifié par sha256 contre A1c), mêmes arguments et
même chaîne d'échantillonnage que A1c, B-2, P2g, P2h : T 1, top_k 20, top_p
0,95, min_p 0. `cache_prompt: false` partout (amendement 1 de P2g) : un tirage
ne dépend que de (modèle, prompt, seed). Un modèle sur le GPU à la fois, ordre
XL, CC, B1n. Serveur pi (:5000) éteint.

Contrôles, sinon le run s'arrête ou finit en `FAIL_CONTROLS` :
- par modèle, le deuxième tirage de la première cellule refait à l'identique
  doit redonner le même texte et les mêmes tokens ;
- les trois modèles donnent les mêmes longueurs de prompt et les mêmes ids
  pour `</think>`, `<tool_call>`, `<|im_end|>` (même tokenizer) ;
- tous les tirages présents, ARC0 complet, sha256 des modèles et du serveur
  inchangés.

Durée estimée : 2 h à 3 h de GPU (9 s d'évaluation du prompt pi par tirage
d'agent, plus la génération à environ 41 tokens par seconde).

## Mesures

Par tirage, mécaniquement :
- `think` : nombre de tokens générés avant le token `</think>` ; si le think
  n'est pas fermé au cap, tous les tokens générés (borne basse, comptée et
  signalée) ; un tirage qui finit sans fermer son think et sans atteindre le
  cap n'a pas de longueur de think : compté à part, hors des médianes ;
- première action après le think : nom du premier outil appelé
  (`<tool_call><function=…>`), ou `text` s'il n'y a pas d'appel ;
- arrêt au cap ; tokens générés au total ;
- ARCT : lettre de la réponse après le think (lettre isolée en tête ; sinon,
  si la réponse fait 40 caractères au plus ou contient « answer » ou
  « réponse », la seule lettre A-D écrite comme mot isolé ; illisible = faux,
  compté à part) ;
- ARC0 : lettre de plus forte probabilité parmi A-D au premier token.

Unité de comparaison : la tâche (médiane du think sur les 3 seeds) pour AG1 et
AG2, l'item pour ARCT. Total d'agent = médiane AG1 + médiane AG2, sur les 6
tâches qui ont les deux tours.

## Lectures figées

Pour une paire (a contre b), sur une mesure de think, sur les unités présentes
des deux côtés (5 au moins) :
- `SHORTER` si la médiane des rapports a / b par unité est ≤ 0,67, **et** la
  médiane des différences par unité est d'au moins 100 tokens, **et** le test
  de Wilcoxon apparié bilatéral (exact si scipy le permet, méthode et version
  notées dans `analysis.json`) donne p < 0,05 ;
- `LONGER` si le rapport est ≥ 1,5, avec le même plancher et le même p ;
- sinon `NO_CLEAR_DIFFERENCE`.

Avec 6 unités (AG2, total), p < 0,05 n'est atteignable que si les six tâches
vont dans le même sens (p exact minimal 0,031). Pour cette raison le total
d'agent est aussi lu par le rapport des sommes sur les 6 tâches.

Exactitude gardée : ARCT, au plus 2 bonnes réponses de moins sur les items dont
le think est fermé dans les deux bras (un think coupé au cap n'est pas une
réponse fausse ; l'écart de think non fermés est donné à part) ; ARC0, au plus
5 de moins sur 100.

Paires calculées : CC contre XL ; B1n contre XL ; B1n + narrative contre B1n.

Lecture sur Concept (CC contre XL), seule lecture qui porte une décision :
- `CONCEPT_COSTS_ACCURACY` si l'exactitude ARCT ou ARC0 n'est pas gardée ;
- sinon `CONCEPT_THINKS_LESS` si ARCT est `SHORTER`, **ou** si AG1 est
  `SHORTER`, AG2 n'est pas `LONGER` et le rapport des sommes du total d'agent
  est ≤ 0,8 ;
- sinon `CONCEPT_SHIFTS_THINK` si AG1 est `SHORTER` : le think est déplacé au
  second tour, pas réduit ;
- sinon `CONCEPT_NO_MEASURED_GAIN`.

À part : `pattern_short_then_long` = AG1 `SHORTER` et AG2 `LONGER` (ce que dax
a observé).

Suite prévue : la piste Concept (composer leur edit avec B1n, ou extraire notre
propre direction) n'est poursuivie que sur `CONCEPT_THINKS_LESS`. Elle
demandera alors de mesurer la règle sur CC (audit à l'aveugle), ce que P2i ne
fait pas.

Les paires B1n sont descriptives : elles disent où part le candidat DAX-v1.

## Limites connues d'avance

- La qualité de la réponse d'agent n'est pas jugée : ni le bon fichier lu, ni
  la justesse du correctif. Un think plus court n'est pas un meilleur agent.
- Deux tours au plus, le second sur un historique figé ; pas de boucle d'outils
  réelle, pas de MTP, pas de pi. L'usage réel de dax fait plus de tours.
- 12 tâches écrites par moi, en français, sur de petits fichiers ; 3 seeds.
  Une différence inférieure à un tiers ne sera pas vue.
- Le cap de 2 400 censure les think d'agent les plus longs.
- ARC est facile pour ce modèle (0,96 sans thinking) : « exactitude gardée » y
  détecte une casse, pas une perte fine.
- La règle de souveraineté n'est pas mesurée sur CC ici. La dérive de CC par
  rapport au bf16 (KLD) non plus.
- CC et XL sont deux fichiers quantisés séparément : même carte de types par
  tenseur, mais imatrix différente (685 contre 1 251 chunks, relevé par la
  revue). L'écart mesuré est celui des deux fichiers, pas de l'edit seul.
- La tâche `nan` n'a pas de cause unique liée au step 2000 : elle invite à un
  think long, pareil pour tous les bras.

## Revue indépendante (2026-11-15)

Sous-agent Claude, lecture seule, sur le commit 3699245. Verdict : NO-GO tant
que le bloquant n'est pas corrigé. Corrections faites avant le gel :

- **Bloquant** : `CONCEPT_THINKS_LESS` se déclenchait sur AG1 seul, donc sur un
  think simplement déplacé. Règle refaite (total d'agent exigé), lecture
  `CONCEPT_SHIFTS_THINK` ajoutée, biais de l'historique figé écrit.
- Exactitude ARCT calculée sur les items fermés dans les deux bras.
- Tirages finis sans fermer le think hors cap : comptés à part.
- Plancher absolu de 100 tokens sur `SHORTER` / `LONGER`.
- Contrôle du tokenizer sur les ids (hash) et sur les lettres A-D.
- Lecture de la lettre : repli limité aux réponses courtes.
- Wilcoxon exact, version de scipy notée.

Non corrigé, accepté : le contrôle du tokenizer de CC n'a lieu qu'après le
passage de XL (la revue a vérifié hors GPU que les métadonnées de tokenizer des
trois fichiers sont identiques).
