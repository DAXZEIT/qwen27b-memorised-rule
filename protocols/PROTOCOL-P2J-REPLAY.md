# P2j — Rejeu de vrais premiers tours de pi sur XL, Concept et B1n

Date : 2026-11-15. P2i a rendu `CONCEPT_NO_MEASURED_GAIN`, mais sa grille (12
tâches écrites par moi, fichier à lire nommé) n'a pas déclenché le long think
de premier tour que dax observe : tous les bras y pensent environ 40 tokens.
dax autorise à puiser dans ses sessions pi.

**Aucun poids n'est écrit.** Inférence seule, tout est mécanique, aucun audit.

## Question

Sur de vraies demandes de dax où Qwen 3.8 27B a pensé longtemps avant sa
première action, Concept pense-t-il moins longtemps que XL avant d'agir ?
B1n et B1n + `narrative` sont mesurés à côté.

## Sélection des sessions (règle mécanique, `tools/prepare_p2j.py`)

Parmi les 763 sessions de `~/.pi/agent/sessions`, premier tour seulement :
modèle `Qwen 3.8 27B` ou `Qwen3.8-27B-UD-Q4_K_XL`, thinking non coupé, message
texte seul commençant par « Hey » (vraie demande de dax, pas un banc ni un
sous-agent), 1 200 caractères au plus (au-delà, prompt + cap dépassent le
contexte du serveur), sans chemin d'image, dont le premier
tour enregistré a un think d'au moins 1 900 caractères suivi d'un appel
d'outil. 22 messages distincts répondent à la règle ; les 16 think les plus
longs sont pris (2 012 à 14 120 caractères à l'origine).

Ce sont des demandes ouvertes (avis, recherche, idée de projet), pas des
tâches de code à fichier nommé.

Les messages sont privés : ils restent locaux, comme la capture pi.

## Rejeu

Requête = le prompt pi capturé le 12/11 (`corpus/a1c/capture`, outils compris)
avec le message de l'utilisateur remplacé. Ce n'est pas la requête d'origine :
le prompt système de pi, la mémoire et les réglages (niveau de thinking, MTP,
KV quantisé, quant du modèle) ont changé depuis. Ici tout est en xhigh.

| bras | template | tirages |
|---|---|---|
| XL | none | 16 × 3 seeds = 48 |
| CC | none | 48 |
| B1n | none | 48 |
| B1n | narrative | 48 |

192 tirages, seeds 62001 à 62003, cap 3 000 (contexte du serveur 16 384, le
prompt en occupe environ 13 000). Un seul tour : aucun outil n'est exécuté.

Exécution : le runner de P2i tel quel (`tools/run_p2j.py` ne change que le
manifeste, le dossier de sortie et la liste des entrées gelées). Mêmes
contrôles : tirage de répétition identique par modèle, même tokenizer, tous
les tirages présents, sha256 inchangés. Serveur pi (:5000) éteint. Durée
estimée : 1 h 30 si les think restent courts, jusqu'à 4 h s'ils sont longs.

## Mesures et lectures figées

Par tirage : tokens de think avant `</think>` (think non fermé au cap = borne
basse, compté), première action, tokens générés. Unité = la session (médiane
sur 3 seeds). Statistiques et seuils de P2i, importés tels quels : `SHORTER`
si la médiane des rapports est ≤ 0,67, la médiane des différences ≥ 100 tokens
et Wilcoxon apparié exact p < 0,05 ; `LONGER` symétrique à 1,5.

1. Précondition : la grille déclenche-t-elle le comportement ? Oui si la
   médiane de think de XL atteint 300 tokens sur au moins la moitié des
   sessions (8 sur 16). Sinon lecture `NOT_TRIGGERED`, sans conclusion ; la
   comparaison CC contre XL est quand même donnée à côté.
   Censure : si la médiane de XL est au cap sur 4 sessions ou plus, l'écart
   mesuré est une borne basse de l'écart réel (`gap_is_lower_bound`).
2. Sinon, CC contre XL sur le think : `CONCEPT_SHORTER_FIRST_TURN`,
   `CONCEPT_LONGER_FIRST_TURN` ou `CONCEPT_NO_MEASURED_DIFFERENCE`.

Les paires B1n contre XL et B1n + narrative contre B1n sont descriptives.

## Limites connues d'avance

- **Un seul tour.** « Plus court au premier tour » ne dit pas « pense moins au
  total » : P2i distinguait un think réduit d'un think déplacé au second tour,
  P2j ne le peut pas. `CONCEPT_SHORTER_FIRST_TURN` confirmerait la première
  moitié de l'observation de dax, pas un gain de performance.
- **Sélection sur un think long de Qwen.** Les sessions sont choisies parce
  qu'un tirage passé de Qwen y était long : au rejeu, XL sera en moyenne plus
  court qu'à l'origine (régression vers la moyenne). Les quatre bras rejouent
  les mêmes messages dans les mêmes conditions, donc la comparaison entre bras
  reste équitable pour le bruit de tirage ; la comparaison avec l'original ne
  l'est pas. Mais un message qui fait penser longtemps le modèle d'origine
  garde cet effet pour XL au rejeu, et les messages où XL est court et Concept
  long ne peuvent pas entrer. `CONCEPT_SHORTER_FIRST_TURN` vaut donc « sur les
  messages où le modèle d'origine pense longtemps », pas « en général ».
- La qualité de la première action n'est pas jugée.
- Le cap de 3 000 censure les think les plus longs.
- CC et XL : imatrix différentes. 16 sessions, 3 seeds : une différence
  inférieure à un tiers ne sera pas vue.
- Plusieurs messages parlent de faits postérieurs à l'entraînement du modèle
  ou de l'état de la machine à leur date ; sans importance pour un seul tour.

## Revue indépendante (2026-11-15)

Sous-agent Claude, lecture seule, commit 3650575. NO-GO sur un bloquant,
corrigé avant le gel : un message (liste de prix, 1 438 caractères) faisait
dépasser le contexte du serveur avec le cap de 3 000 ; la règle passe à 1 200
caractères et le message suivant du classement entre. Aussi corrigé : portée
du biais de sélection écrite, comparaison CC contre XL donnée même en
`NOT_TRIGGERED`, garde de censure, dénominateur de la précondition, durée. La
revue a refait la sélection (763 fichiers, mêmes sessions) et vérifié que les
surcharges du runner de P2i prennent effet.
