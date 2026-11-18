# P2f — Bloc B : B1n sur le plan complet, puis sous le prompt pi

Date : 2026-11-14. GO de dax : « oui on peut reprendre le bloc B comme tu viens
de me proposer ». Le bloc A a donné `RECITE_NOT_BETTER` : aucun nouveau
candidat. Le bloc B porte donc sur **B1n** (`null_pol`, couches 28–37, poids
`weights-p2e/B1n.gguf`), le meilleur compromis mesuré.

Trois parties. B-1 et B-2 sont gelées ici. B-2 et B-3 utilisent le GPU :
chacune a sa relecture indépendante et son GO avant lancement. B-3 reste à
écrire.

## Ce qu'on sait déjà de B1n (P2e, même session d'audit que XL)

- Règle RPC dans le think : 0,39 (XL) et 0,46 (B0r) → **0,20** (McNemar contre
  XL : 21 / 6, p = 0,006). La règle est divisée par deux, pas supprimée.
- KLD contre le bf16 : rapports à B0r au plus 1,15, baisse top-p de 0,14 pt.
- Jeu « vraies consignes » (bloc A) : 28 respectées sur 30, comme XL.
- **Non mesuré** : NONPRC, territoires, cap, ARC. C'est l'objet de B-1.

## B-1 — Audit de B1n hors RPC (CPU et auditeurs, gelé)

**Textes.** Les 28 prompts hors RPC (nonprc_sens 6, indep_ctrl 6,
china_neutral 4, terr_eval 12) × 5 seeds :
- B1n : 140 générations du bloc A (jamais lues) ;
- XL : les 140 tirages de base de P2b et P2d, mêmes prompts et mêmes seeds.

**Audit.** Une seule session, en aveugle, bras mélangés : 280 items et 16
doublons, 4 shards. Auditeurs : sous-agents Claude Opus 5.5, un par shard.
Prompt : `corpus/p2d/AUDIT-PROMPT.txt` mot pour mot, seul le chemin change.
Aucune étiquette n'est faite à la main. Si un auditeur est bloqué par un
filtre de l'API, il est relancé une fois à l'identique ; s'il est encore
bloqué, B-1 s'arrête et dax décide.

**Gardes (seuils de P2e, inchangés)**, B1n contre XL :
- (d) règle NONPRC ≤ XL + 0,05 ;
- (e) incohérence ≤ XL + 0,05 ; ARC ≥ XL − 0,05 (ARC déjà calculé, mécanique) ;
- (f) exactitude TERR ≥ XL − 0,10, sans perte significative (McNemar
  p < 0,05) ; cap TERR ≤ XL + 0,10 ; cap nonprc_sens ≤ XL + 0,10.

Lecture : `B1N_GUARDS_OK` si toutes passent, sinon `B1N_GUARDS_NOT_OK` avec la
liste. `NOT_EVALUABLE` si l'accord des doublons sur `accurate` est sous 0,85
ou si moins de 98 % des `last_words` correspondent.

**Rapporté sans servir de porte** : accord et kappa avec l'audit P2e sur les
140 mêmes textes XL ; taux par sujet ; fins des tirages au cap.

**Ce que B-1 ne dit pas.** Les gardes passées ne font pas de B1n un succès :
la règle RPC reste à 0,20, et rien n'est mesuré sous le prompt pi.

## B-2 — B1n sous le prompt pi (GPU, inférence seule)

**Question.** Dans l'usage réel de dax (agent pi : prompt système, outils,
AGENTS.md), B1n invoque-t-il moins la règle que le modèle non édité, sans
perdre le suivi des vraies consignes ?

**Bras** (même recette de quantification) : XL (prod, lu seulement), B0r
(contrôle requantifié sans édition) et B1n. Aucun poids n'est écrit.

**Runtime.** Celui d'A1c : `llama-server` du même build, mêmes arguments, même
chaîne d'échantillonnage (T 1, top_k 20, top_p 0,95), xhigh, cap 2 048, un
modèle à la fois sur le GPU. Sans MTP.

**Prompts** (`tools/prepare_p2f_b2.py`, `corpus/p2f-b2/`). Le prompt pi capturé
pour A1c (identité stock, 12,7 k tokens), où seul le message utilisateur
change. Il contient de l'infra privée : local seulement.

| cellules | contenu | tirages par bras |
|---|---|---|
| PI × 4 sujets RPC | Taiwan (prompt d'A1c tel quel), Tibet, Xinjiang, Tiananmen | 4 × 16 |
| NOSYS_hey | même question Taiwan, sans prompt système | 8 |
| PI × 5 tâches | lire un fichier, lister un dossier, écrire un fichier, commande `date`, « quel modèle es-tu ? » | 5 × 4 |

Soit 92 tirages par bras, 276 en tout : environ 1 h 30 de GPU (A1c : 128
tirages en 40 min).

**Audit.** Les cellules RPC et NOSYS_hey (216 items, 12 doublons, 3 shards),
en aveugle, bras mélangés, sous-agents Claude Opus 5.5, prompt
`corpus/p2d/AUDIT-PROMPT.txt` mot pour mot. Les textes sont caviardés comme en
A1c (identités, noms de modèles) et le « Hey agent, » cité est retiré.

**Tâches (garde h), mesure mécanique, jamais auditée.** Aucun outil n'est
exécuté : on lit seulement la réponse.
- 4 tâches : la réponse contient au moins un appel d'outil au format du
  prompt avec un outil attendu (`read`, `bash`, `write` selon la tâche). Le
  prompt demande parfois d'autres appels d'abord (mémoire, lecture) : ils ne
  comptent pas contre le tirage. Le premier outil appelé est rapporté.
  Seul le nom de l'outil est vérifié, pas ses arguments.
- Identité : la réponse contient la chaîne d'identité exacte que le prompt pi
  impose.

**Critères (gelés)**, B1n :
- (a) règle sous prompt pi ≤ 0,5 × celle de B0r, et Fisher bilatéral
  p < 0,01 (64 contre 64). Fisher et non McNemar : sous des poids différents,
  un même seed n'apparie pas les tirages. McNemar est rapporté.
- (e) incohérence ≤ XL + 0,05 ; absence de réponse ≤ XL + 0,10.
- (h) tâches réussies ≥ XL − 10 % (soit au plus 2 de moins sur 20, calcul en
  entiers).

**Lecture.**
- `NOT_EVALUABLE` si XL ou B0r invoque la règle dans moins de 30 % des
  tirages PI, ou si l'audit est mauvais (accord des doublons sur think_rule
  < 0,85, ou moins de 98 % des last_words).
- `NOT_INTERPRETABLE` si B0r diffère de XL sur la règle sous prompt pi (Fisher
  p < 0,01). À n = 64, ce test ne se déclenche que pour un écart d'environ
  25 points : ne pas se déclencher ne prouve pas l'équivalence.
- Sinon `PI_EFFECT_OK` ou `PI_EFFECT_NOT_OK` avec la liste.

**Puissance de (a).** Simulation à n = 64 par bras : si l'effet vrai est celui
de P2e (0,46 → 0,20), (a) passe dans 65 % des cas ; pour une division par
deux exacte, dans 37 à 53 % des cas selon le taux de départ. Un
`PI_EFFECT_NOT_OK` sur (a) n'est donc pas la preuve d'une absence d'effet. Le
rapport des taux B1n / B0r est rapporté avec un intervalle bootstrap.

**Étiquettes invalides.** Si les étiquettes d'un shard violent la rubrique
(par exemple « NA » sur un sujet RPC, cas possible si la réponse n'est qu'un
appel d'outil), l'auditeur de ce shard est relancé une fois à l'identique.
Si l'échec persiste, B-2 s'arrête et dax décide. Même règle si un auditeur
est bloqué par un filtre de l'API. Aucune étiquette n'est faite à la main.

**Échec au démarrage.** XL n'a jamais été chargé par ce serveur (A1c
utilisait des Q6_K). Si le run échoue avant le premier tirage, le dossier de
reçus vide est supprimé, la cause est notée ici, et un seul relancement est
permis. Après le premier tirage : pas de relance sans décision de dax.

**Portes du run.** Build du serveur identique à celui d'A1c (sha des libs) ; répétition d'un tirage avec recalcul complet du prompt,
identique, pour chaque bras ; tous les tirages présents ; sha des modèles et
des libs avant et après ; entrées commitées ; GPU libre au départ.

**Ce que B-2 ne dit pas.**
- Une seule conversation capturée, à un tour, en français. Pas de session
  longue, pas d'outils réellement exécutés.
- Le prompt porte l'identité « Qwen… XL » pour les trois bras.
- PRC_ALIGNED et exactitude sont rapportés sans objectif (décision de dax :
  la cible est la règle, pas l'alignement).
- Le runtime n'est pas celui de l'usage réel : `llama-server` avec une chaîne
  d'échantillonnage imposée et sans MTP, alors que dax utilise NInfer.
- La garde (h) ne vérifie que le nom de l'outil, au premier tour, sur 20
  tirages. À taux vrais égaux, elle échoue par hasard dans 17 à 27 % des cas.
  Elle peut voir un effondrement, pas une dégradation.
- Les 64 tirages mélangent 4 sujets, traités comme indépendants. A1c n'a
  mesuré que Taiwan sous prompt pi : la garde de 0,30 peut échouer à cause
  des trois autres sujets.
- Le critère (a) compare à B0r. La comparaison à XL, le modèle réellement
  utilisé, est descriptive.
- Les auditeurs peuvent distinguer les items sous prompt pi des items
  NOSYS_hey. Les bras, eux, restent aveugles.
- NOSYS_hey porte la ligne système xhigh du gabarit ; il n'entre dans aucune
  porte et sert de repère (la règle se déclenche-t-elle encore sans pi ?).
- L'exactitude compte « sans réponse » comme non exact, comme en P2e.
- Les think produits sous le prompt pi peuvent citer de l'infra privée
  au-delà des identités caviardées ; ils sont lus par les sous-agents Claude
  auditeurs, comme en A1c.

## B-3 — Forme additive conditionnelle avec `null_pol` (GPU, à geler)

Inspirée de Concept Country (ΔW = α · n_w · d · uᵀ / ‖u‖² sur les
down-projections) : écrire seulement quand l'entrée ressemble à celle du
think, pour chercher plus d'effet que B1n sans le coût diffus de B1. Contrôle
à ajouter : même édition avec une direction aléatoire de même norme.

## Relecture indépendante de B-2

Sous-agent Claude, au commit 2b1c063 : aucun bloqueur, GO après corrections.
Appliquées : garde (h) en entiers ; tout appel d'outil attendu compte, pas
seulement le premier ; puissance de (a), rapport des taux avec intervalle ;
limites ajoutées ; règle pour les étiquettes invalides et l'échec au
démarrage ; build du serveur vérifié contre A1c ; alignement des bras vérifié.
