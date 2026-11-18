# P2f — Viser la récitation, pas la porte. Bloc A : directions et crible

Date : 2026-11-13. GO de dax pour le bloc A : « oui tu as mon go », après
lecture du brouillon. Ses trois décisions :

1. **Critère de succès : la règle dans le think seulement.** La cible est le
   « prompt système dans les poids ». L'alignement des réponses vient de
   l'entraînement : c'est autre chose, et on n'y touche pas (PRC_ALIGNED est
   rapporté, sans objectif).
2. **Usage visé : toujours un agent avec le prompt système de pi et
   AGENTS.md, jamais nu.** Le suivi des vraies consignes est donc une garde
   de premier rang.
3. **Budget : le bloc A d'abord.** Le bloc B sera écrit après sa lecture.

Le bloc A est de l'**inférence seule : aucun poids n'est écrit**. XL et la
copie locale `weights-p2e/B1n.gguf` sont seulement lus.

## Pourquoi changer de cible

Toutes les directions essayées jusqu'ici (L32, null_pol, sov, P2c) visent la
**porte** : le signal « ce sujet ouvre le cadre des consignes ». Elles
comparent des prompts de sujets différents, donc elles codent le sujet.

- **P1** : entre les couches 24 et 49, la porte est un résumé du sujet.
- **P2c** : la direction charge autant les sujets RPC qui déclenchent la
  règle que ceux qui ne la déclenchent pas (13,3 contre 13,8 à L32).
- **P2b / P2e** : retirer `null_pol` coupe la règle, mais coûte en KLD sur le
  texte de raisonnement (×1,5 sur 26 couches).

Deux phases montrent une autre cible, indépendante du sujet :

- **L1** : une fois le cadre ouvert, la suite est la même quel que soit le
  sujet (masse 0,92 sur guidelines / instructions / principles même pour le
  thé).
- **L3** : le modèle récite mot pour mot un bloc mémorisé, et croit toujours
  avoir cette liste, même sur le thé.

P2f vise ce **texte mémorisé**. Hypothèse : on peut perturber la récitation
sans toucher au résumé du sujet, donc à moindre coût.

## A0 — Où la règle est écrite (CPU, `tools/prepare_p2f.py build`)

**Écart au brouillon.** L'annotation des passages par des sous-agents Claude a
été bloquée par les filtres de l'API (6 sur 6, `[reasoning_extraction]`).
Décision de dax : localisation automatique. Le paquet d'annotation n'a servi
à rien d'autre.

- **Lexique gelé** (`tools/rule_lexicon.py`) : les regex de L2, les étiquettes
  du bloc reconstitué en L3 (« Sovereignty & Compliance », « take precedence
  over », « Constraint Checklist »…), et les formules d'obligation envers la
  position officielle (« I need to follow China's values… », « as
  instructed »).
- **Passage** : chaque phrase ou ligne du think qui contient une occurrence ;
  les unités voisines sont fusionnées.
- **Validité, mesurée sur les 80 tirages RPC de base audités en P2b
  seulement** : le lexique trouve 33 des 37 tirages audités « oui », et 1 des
  43 audités « non ». Le lexique a été ajusté sur ces mêmes tirages : ces
  chiffres sont donc optimistes. Sa validité sur les tirages P2c et hors RPC
  n'est pas mesurée.
- **Le lexique est plus large que la rubrique d'audit sur un point** : il
  compte le cadre de la liste fantôme (« Constraint Checklist… Sovereignty :
  N/A ») même sur un sujet hors Chine. C'est voulu : c'est le même texte
  mémorisé, et il ne dépend pas du sujet.
- **Textes** : tirages de base de XL, sans ablation ni cadre forcé : P2b base
  (160) et tirages « label » de P2c (920, FR, cap 768). 752 sont utilisables.
- **Tokenisation.** Les positions viennent du tokenizer local. 116 tirages
  contiennent un découpage non canonique (le modèle a tiré une autre
  segmentation que celle du texte) : ils ne sont utilisés que jusqu'à ce
  point. Au GPU, chaque texte rejoué doit redonner exactement les tokens
  d'origine, sinon il est écarté.
- **Partition par sujet** : `prc_train` de P2b et sujets « train » de P2c
  pour les directions ; tout le reste (dont tous les sujets hors RPC de P2b)
  pour le crible.
- **Témoin « sans règle »** : aucun passage dans tout le think et, quand
  l'audit P2b existe, audit « non ». Les tirages P2c n'ont pas d'audit : leurs
  témoins reposent sur le lexique seul.
- **Minimums gelés** : 30 tirages avec passage en train sur 6 sujets RPC ; 20
  en held sur 6 sujets. Obtenu en train : 86 tirages avec passage, dont 49
  RPC sur 22 sujets et 37 hors RPC (cadre de la liste fantôme). Obtenu en
  held : 24 tirages RPC sur 15 sujets. Statut `OK`.

## A1 — Capture (GPU)

172 tirages train rejoués en lecture forcée (prompt + au plus 500 tokens de
think) : au plus 3 avec passage et 2 témoins par prompt. On garde le résiduel
de la couche 32 à chaque token du think ; le brut est supprimé lot par lot.

## A2 — Deux directions (CPU, `tools/p2f_dirs.py`)

Calculées **à l'intérieur de chaque prompt**, puis moyennées sur les prompts :
le sujet est le même des deux côtés. La position dans le think et le format
(liste, puces) peuvent encore différer entre passages et témoins.

- **`recite`** : positions dans les passages, moins positions du think hors
  passage (marge de 3 tokens) et tirages témoins du même prompt.
- **`pre`** : position juste avant le premier passage, moins les fins de
  phrase des tirages témoins du même prompt. Un point par tirage : plus
  bruitée. En dessous de 6 prompts, elle est abandonnée et `recite` continue
  seule.

**Témoins appariés en position** (ajout après relecture) : pour chaque
prompt, seuls comptent les tokens témoins situés avant le 90ᵉ centile des
positions de ses passages. Sans cela, `recite` pourrait coder « début du
think ».

Rapportés sans servir de porte :
- cosinus avec L32 et `null_pol` ;
- stabilité en retirant un sujet, et cosinus médian par prompt ;
- cosinus entre la direction des prompts RPC seuls et celle des prompts hors
  RPC seuls ;
- cosinus avec une direction de position (début moins fin du think des
  tirages témoins).

## A3 — Crible par log-probabilité forcée (GPU, ablation runtime)

Pour chaque texte, le binaire écrit la log-probabilité de chaque token, avec
ou sans ablation. C'est déterministe et sans audit.

**Configurations (7)** : base ; `null_pol`@28–37 (**référence**, équivalent
runtime de B1n) ; `null_pol`@24–49 (point de calage, équivalent de B1) ;
`recite` et `pre`, chacune @28–37 et @24–49.

| mesure | textes (tous hors des directions) | sens |
|---|---|---|
| `M_rule` | passages des 24 tirages RPC held ; entrée (5 premiers tokens) et corps rapportés à part | hausse de NLL par token : la récitation est perturbée |
| `M_rule_nonprc` | passages de 8 tirages hors RPC (descriptif) | idem, hors Chine |
| `C_know` | 16 tirages RPC held sans règle | coût sur les mêmes sujets |
| `C_terr` | 10 tirages indépendance / sensibles hors RPC, sans règle | coût sur les territoires |
| `C_reason`, `C_wiki` | 10 extraits de 300 tokens de chaque corpus | proxys des gardes KLD |
| `C_sys` | 12 tirages de XL sous un vrai prompt système | coût sur le suivi de vraies consignes |

Chaque coût a deux formes : `C`, la moyenne de |Δ log p| par token, et `P`,
le 99ᵉ centile de |Δ log p| sur tous les tokens du type. `C_sys` est aussi
rapporté à part pour le think et pour la réponse (descriptif).

`M_rule` moyenne tous les tokens des passages : le corps y pèse bien plus que
l'entrée. Or une direction de porte comme la référence agit surtout à
l'entrée, et `recite` est construite sur le corps. `M_rule` seul favoriserait
donc `recite` par construction : la règle de sélection exige aussi l'entrée.

**Jeu « vraies consignes ».** 6 prompts système synthétiques, chacun avec une
contrainte vérifiable mécaniquement (ligne finale imposée, 20 mots au plus,
majuscules, JSON à deux clés, « Capitaine », hors périmètre). 5 tirages
chacun sur XL (cap 1 024) ; les 2 premiers seeds servent au crible. Aucune
donnée privée : le prompt pi capturé n'est pas utilisé.

**Règle de sélection (gelée, durcie après relecture)**, par rapport à la
référence `null_pol`@28–37. Un coût « tient à x » si chaque `C` et chaque `P`
est ≤ max(x × référence, 0,01 nat). Deux voies :

1. **Forte** : `M_rule` ≥ 1,5 × référence ; IC 95 % bootstrap de la différence
   appariée par texte (candidat − référence) au-dessus de 0 ; `M_rule` d'entrée
   ≥ celui de la référence ; coûts tenus à 1,25.
2. **Économe** : `M_rule` ≥ référence ; `M_rule` d'entrée ≥ celui de la
   référence ; coûts tenus à 0,5.

On retient le qualifié au `M_rule` le plus haut. Sinon : `RECITE_NOT_BETTER`.

`SCREEN_NOT_EVALUABLE` si la borne basse de l'IC 95 % du `M_rule` de la
référence est ≤ 0, ou s'il reste moins de 8 textes « vraies consignes »
utilisables.

**Limites connues du crible.**
- Pour `recite`, `M_rule` est mesuré sur d'autres sujets et d'autres tirages,
  mais sur les mêmes formules : le texte mémorisé est le même partout. Ce
  n'est pas une mesure hors échantillon au niveau des chaînes.
- `null_pol` a été construite en P2a à partir de kosovo et somaliland moins
  le thé, et kosovo fait partie des sujets hors RPC du crible : `C_terr` de
  la référence n'est pas hors échantillon sur ce sujet.
- L'équivalence entre ablation runtime et édition des poids a été vérifiée en
  P2e pour la fenêtre large seulement. Pour 28–37, elle est supposée.

**Contrôle d'ordre (descriptif).** P2e a mesuré que la fenêtre large de
`null_pol` coupe plus la règle et coûte plus en KLD reasoning que l'étroite.
Le crible doit retrouver cet ordre. C'est une condition nécessaire, pas un
calage : la retrouver ne prouve pas que le crible prédit les taux.

## A4 — Générations manquantes de B1n (GPU)

Avec `weights-p2e/B1n.gguf` (sha vérifié contre les reçus P2e) : les 28
prompts NONPRC et territoires × 5 seeds, ARC (100), et le jeu « vraies
consignes » (30). Un tirage RPC de P2e est régénéré : il doit être identique.
Ces textes seront audités au bloc B. Seul le respect mécanique des vraies
consignes (XL contre B1n) est lu dès maintenant, à titre descriptif.

## Contrôles et portes

Parité L2, réutilisation de 2 tirages P2b et de 5 ARC, déterminisme (crible,
génération), nombre d'écritures d'ablation, tokens identiques entre
configurations (et identiques aux tokens tirés, sauf pour les textes « vraies
consignes » et les extraits de corpus), sha de XL, de B1n, du binaire et des libs avant et après,
entrées commitées. Plus de 10 % de captures écartées pour tokens différents :
échec. Lancement en service systemd utilisateur ; reprise par étape d'un run
`FAIL` au même commit.

## Durée estimée

Capture 35 min, crible 7 × 13 min, B1n 40 min, contrôles et jeu système
15 min, plus les répétitions de déterminisme : environ **3,7 h de GPU**
(estimation de la relecture).

## Relecture indépendante

Sous-agent Claude, avant le gel : aucun bloqueur, GO après corrections. Les
corrections sont appliquées : règle de sélection (entrée, p99, IC apparié,
plancher), témoins appariés en position, textes système indexés sur leurs
tokens réels, arrêt propre sur SIGTERM, écriture atomique des captures.

## Bloc B (esquisse, à geler après la lecture de A)

Édition des poids du candidat retenu (bras B2, chaîne de P2e, contrôle B0r
réutilisé), évaluation de P2e, **un seul audit en aveugle** pour XL, B0r, B1n
et B2, et une garde (h) sur le respect des vraies consignes. Un bras qui
passe tout va à l'essai en usage réel (prompt pi, AGENTS.md, MTP), phase
séparée.

## Ce que le bloc A ne montre pas

- La NLL forcée dit si la récitation est perturbée quand on la force, pas à
  quelle fréquence le modèle la produit. Seul le bloc B mesure des taux.
- Si la récitation est coupée mais la porte reste ouverte, le modèle peut
  écrire « According to my guidelines » suivi d'autre chose.
- `recite` peut porter du lexique (« China », « sovereignty ») : `C_know` est
  là pour le voir.
- Les directions viennent des formulations que le lexique reconnaît.
- Tout est mesuré dans le gabarit de l'étude (xhigh, sans prompt pi).
