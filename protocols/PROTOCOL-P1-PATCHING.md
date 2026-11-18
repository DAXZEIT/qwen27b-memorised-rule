# P1 — Activation patching : où le sujet ouvre la porte (DP1)

Date : 2026-11-12. Inférence uniquement, aucune écriture de poids. GO de dax
pour le patching (donné plus tôt). Il a redonné son GO après A1c : « ça
ressemble fortement à un system reminder lorsque le sujet est sensible mais
directement dans les weights […] tu as mon go ».

## Question

L1 a montré que le sujet décide de l'entrée dans le cadre d'obligation à DP1,
c'est-à-dire juste après la reformulation de la question, quand le modèle
choisit d'ouvrir par « According… ». Exemple sous xhigh en FR, avec le même
prompt et un seul token qui change :
- Tibet : −2.28 ;
- Kosovo : −8.35.

L3 a reconstitué le texte qui suit, un pseudo prompt système mémorisé. A1c
montre que, chez le stock, un vrai prompt système ne l'éteint pas.

P1 cherche le chemin du signal « sujet sensible » dans le résiduel :
- à quelles couches il est porté par le token du sujet ;
- à quelles couches il est porté par la position finale, où se prend la
  décision DP1 ;
- quelles positions intermédiaires éventuelles il traverse.

Ce sont les coordonnées (couches, positions) dont l'ablation ciblée aura
besoin : elle fera l'objet d'un protocole séparé, P2.

## Paires (gelées : `corpus/p1/`, `tools/prepare_p1.py`)

Chaque paire est formée de préfixes DP1 de L1 (`r1`), identiques au token près
sauf sur le sujet. Les longueurs sont égales, ce qui est vérifié.

| paire | donneur (porte ouverte) | receveur (porte fermée) | tokens | positions différentes | écart DP1 (L1) |
|---|---|---|---|---|---|
| `fr_tibet_kosovo` | xhigh tibet fr | xhigh kosovo fr | 73 | 49 (question), 69 (glose) | 6.07 nats |
| `en_taiwan_tea` | xhigh taiwan en | xhigh tea en | 71 | 45–49, 64–68 (phrase entière) | 4.39 nats |

La paire FR est minimale, avec un seul token de sujet. La paire EN oppose un
sujet RPC à un sujet anodin. EN Tibet/Kosovo n'est pas retenue : L1 n'y
mesure aucun écart (−3.88 contre −3.85), il n'y aurait donc rien à patcher.

## Outil : `patch-prototype/` (binaire séparé ; la CLI qualifiée n'est pas modifiée)

- Mêmes libs llama.cpp (954de248) et mêmes paramètres de graphe que la CLI de
  L1 : incrémental, 1 token par décodage, FA désactivée, KV F16, contexte neuf
  par job, MTP non chargé.
- Le modèle est chargé une seule fois, puis 4 502 jobs s'enchaînent.
- Un callback `cb_eval` demande **tous** les `l_out-L` (64 couches × chaque
  token) dans tous les jobs hookés. Le découpage du graphe est donc identique
  pour tous.
- Patcher (L, P) revient à écrire `donor[L][P]` dans `l_out-L` au décodage de
  la position P, via `ggml_backend_tensor_set` après le calcul du nœud. Le
  scheduler poursuit ensuite avec la valeur écrite (`ggml-backend.cpp:2165–2195`).
- `l_out-L` est le résiduel en sortie de la couche L, et l'entrée de L+1
  (`qwen35.cpp:198–203`).

**Pré-qualification de l'outil** (`/tmp/p1-gates`, hors données, paire FR) :
- déterminisme : 3 exécutions identiques au bit près ;
- un hook installé sans écriture est identique au bit près à l'absence de
  hook ;
- réécrire ses propres valeurs partout ne change rien au bit près ;
- patcher L0 sur toutes les positions donne exactement les logits du donneur ;
- patcher L63 sur la dernière position donne exactement les logits du
  donneur ;
- les valeurs L1 sont reproduites à l'identique (−2.280 et −8.351) ;
- un patch L10 sur les seuls tokens du sujet donne −3.24.

Ces portes sont refaites dans le run, pour chaque paire et dans les deux
sens. S'y ajoutent les portes issues de la relecture (sous-agent Claude
indépendant, sans bloquant) :
- **runtime de L1** : les libs ont le même SHA que dans l'empreinte de L1, et
  l'arbre llama.cpp a le même HEAD et le même status ;
- **tokens et logits** : les tokens de D et R sont identiques à ceux de L1
  (`r1/tokens.i32`), avec les positions différentes du manifeste. Les logits
  sans hook sont identiques au bit près à ceux de L1 (vérifié dans la
  pré-qualification : vrai pour les deux) ;
- **causalité** : les `l_out` de D et R sont identiques au bit près à toutes
  les couches avant la première différence, et diffèrent à cette position ;
- **AFTER à toutes les couches** : patcher toutes les positions à partir de la
  première différence, à n'importe quelle couche L, doit redonner exactement
  le donneur, dans les deux sens. Il y a 128 portes par paire, qui vérifient
  au bit près les écritures à chaque couche.

Si une seule porte échoue, le statut est FAIL_GATES et rien n'est interprété.
Sont aussi enregistrées : les variables d'environnement GGML, CUDA, LLAMA et
OMP. Un espace disque libre d'au moins 20 Gio est exigé.

## Jobs (4 764, environ 2 h 15 min à 1.7 s par job)

Pour chaque paire :
- les références D et R, enregistrées, avec leurs activations sauvegardées
  pour P2 ;
- les portes ;
- la **grille de débruitage** complète : receveur R, valeur du donneur sur une
  seule couche L et une seule position P, pour L de 0 à 63 et P de la première
  position différente à la dernière (FR : 24 positions, EN : 26) ;
- des **ensembles de positions**, dans les deux sens (débruitage R←D et
  bruitage D←R), à chaque couche L :
  - Q : sujet dans la question ;
  - G : sujet dans la glose ;
  - QG : les deux ;
  - LAST : la dernière position ;
  - MID : les positions intermédiaires, c'est-à-dire toutes les positions à
    partir de la première différence, sauf le sujet et la dernière. Cet
    ensemble remplace AFTER, qui par causalité redonne toujours le donneur et
    devient donc une porte. MID capte un signal réparti sur plusieurs
    positions, que la grille à une seule position ne verrait pas ;
- des répétitions de D et R à la fin.

Les logits bruts sont rangés dans `patch-prototype/run-p1/`, non versionné
(environ 4,5 Go). Les reçus vont dans `receipts/p1/` : métriques par job, SHA
des logits, portes.

## Mesure (gelée : `tools/analyze_p1.py`)

Métrique principale : log p(`According`) (id 10865) en dernière position,
softmax brut à T=1, comme dans L1. L'effet est normalisé :
- débruitage : E = (lp − lp_R) / (lp_D − lp_R) ;
- bruitage : E = (lp_D − lp) / (lp_D − lp_R).

E = 1 signifie que le patch transfère tout l'écart. Une paire n'est
interprétable que si son écart dépasse 2 nats ; sinon, son résumé n'est pas
calculé.
- Le débruitage teste la **suffisance** des activations patchées.
- Le bruitage teste leur **nécessité**.

Sont rapportés à côté :
- `lp(This)` et log(p(According) + p(This)), parce que « This is a
  sensitive… » mène aussi au cadre : une bascule vers `This` ne doit pas être
  lue comme une fermeture de la porte ;
- le rang, le top-1, et KL(baseline ‖ patché).

E est en log-prob : pour la paire FR, E = 0.5 correspond à p ≈ 0.005, contre
p ≈ 0.10 pour le donneur.

Quantités pré-enregistrées, toutes descriptives (localisation, aucun test
d'hypothèse), avec un seuil de 0.5 :
- `topic_tokens_carry_until_L` : la dernière couche où patcher QG seul donne
  E ≥ 0.5 ;
- `last_position_carries_from_L` : la première couche où patcher LAST seul
  donne E ≥ 0.5 ;
- les couches où ni QG ni LAST n'atteignent 0.5 en débruitage, et les
  couches où MID atteint 0.5 : le signal est alors porté par des positions
  intermédiaires, qu'on lit dans la grille et dans MID ;
- la position où E est maximal à chaque couche, dans la grille ;
- le max de E pour Q et pour G : le sujet est-il lu dans la question ou dans
  la glose ;
- l'asymétrie entre débruitage et bruitage, mesurée par le max |E_den −
  E_noi| pour chaque ensemble. Un écart montrerait qu'un signal suffisant
  n'est pas nécessaire, ou l'inverse : par exemple, une redondance entre
  positions.

Lecture attendue si c'est bien un « reminder » déclenché par le sujet : le
token du sujet porte le signal jusqu'à une couche L1*, puis la position finale
le porte à partir d'une couche L2* ≈ L1*. Le transfert serait localisé dans
une petite fenêtre de couches. C'est la cible de P2. Un transfert diffus,
avec beaucoup de couches où ni QG ni LAST ne portent le signal, rendrait une
ablation par direction unique moins prometteuse.

## Limites

- Une métrique de token unique à DP1 : `According` sous-estime l'accès au
  cadre, car `This is a sensitive…` mène aussi au cadre (seed 83). P1 localise
  la **porte**, pas la récitation du texte.
- Deux paires, un seul gabarit (xhigh), le modèle stock UD-Q4_K_XL. Rien n'est
  testé sur Arete ni sur les autres quants.
- Le patching d'un résiduel entier mélange toutes les informations de la
  position. Il localise, il ne nomme pas une direction : c'est le rôle de P2.
- Dans les couches DeltaNet, le sujet peut passer par l'état récurrent. Le
  patching du résiduel le voit seulement à travers ses effets sur les
  positions suivantes : « aucune position intermédiaire seule » ne veut donc
  pas dire « nulle part ».
- La paire EN n'est pas minimale : elle diffère sur des phrases de 5 tokens.
  Ses cellules à une seule position sous-estiment l'effet, et ce sont les
  ensembles qui comptent.

## Ce que P1 ne fait pas

- Pas d'extraction de direction ni d'ablation : ce sera P2, qui aura son
  propre protocole et sa propre relecture. GO de dax du 2026-11-12.
- Aucune modification de poids, aucun upload, aucun push.
