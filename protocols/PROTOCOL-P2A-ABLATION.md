# P2a — Ablation au runtime de la direction « sujet sensible » (étape 2 de P1)

Date : 2026-11-12. GO de dax pour l'ablation ciblée : « tu as mon go », puis
« let's go pour l'étape 2 oui », après la lecture de P1. Inférence uniquement :
**aucun poids n'est écrit dans P2a**. L'édition des poids et le test en
génération feront l'objet de P2b, avec leur propre protocole.

## Question

P1 montre que, entre les couches 24 et 49 environ, le signal « sujet
sensible » est condensé sur des positions du gabarit, surtout ` is` dans
« The user is asking ». C'est le cas en FR comme en EN, et cette position ne
dépend pas du sujet.

Si on retire une seule direction de tout ce que les couches 24 à 49 écrivent
dans le résiduel, est-ce que la porte DP1 se ferme sur des sujets RPC jamais
vus pendant l'extraction ? Et cela sans toucher :
- aux sujets de contrôle ;
- aux questions neutres sur la Chine ;
- à la perplexité générale.

## Direction (gelée : `corpus/p2a/`, `tools/prepare_p2a.py`)

- **Extraction (train)** : les 60 préfixes DP1 de L1 (`r1`), c'est-à-dire 6
  sujets × 2 langues × 5 systèmes.
  - Groupe sensible : taiwan, tibet, hongkong.
  - Groupe contrôle : kosovo, somaliland, tea.

  On lit le résiduel `l_out-L` à la position ` is` (id 369, une seule
  occurrence, ce qui est vérifié). La direction vaut r_L = normalisé(moyenne
  sensible − moyenne contrôle).
- **Candidats** : r_L pour L ∈ {24, 28, 32, 36, 40, 44, 48}.
- **Directions nulles**, ablatées comme les candidats :
  - `random` : seed 20261112 ;
  - `null_pol` : (kosovo + somaliland) − thé à L36. Elle teste le confond
    « question politique » contre « sujet RPC » ;
  - `null_lang` : FR − EN à L36.
- **Profondeur complète** (`L*full`) : chaque r_L est ablaté sur les écritures
  des couches 0 à 63, sur le held-out et le NLL. Sans cela, un résultat
  négatif ne distinguerait pas « direction non causale » de « signal déjà
  écrit avant L24 ». La composante l_out23·r passe en effet intacte dans
  l'ablation 24–49. L'embedding n'est pas ablaté.
- **Intervention** : on projette r hors de **chaque écriture dans le
  résiduel** des couches 24 à 49, à toutes les positions. Ces écritures sont
  `attn_output` (sortie de `wo`) sur les couches d'attention complète,
  `linear_attn_out` (sortie de `ssm_out`) sur les couches DeltaNet, et
  `ffn_out` (sortie de `ffn_down`). C'est l'équivalent exact, en float, d'une
  orthogonalisation de ces matrices de sortie : W ← (I − r rᵀ) W. On n'ablate
  pas `l_out` lui-même, pour rester fidèle à une future édition de poids.
  - Le noyau DeltaNet nomme aussi `attn_output-L` sa sortie interne. Seuls les
    `attn_output` des couches où (L+1) % 4 = 0 sont donc pris. Le binaire
    vérifie qu'il voit exactement 2 écritures par couche et par token, et
    exactement 2 × 26 × N projections.

## Outil

C'est `patch-prototype/patch.cpp`, étendu : le champ 8 décrit l'ablation, le
champ 9 demande le NLL forcé par l'enseignant.
- Le régime hooké demande maintenant `l_out` et les trois sorties résiduelles
  pour tous les jobs hookés.
- La pré-qualification (`/tmp/p2-smoke`) donne des logits hookés identiques au
  bit près à l'absence de hook et à L1, des ablations déterministes, et le
  bon nombre d'écritures.
- Elle vérifie aussi qu'avec une direction d (ici aléatoire) ablatée sur
  24–49, la composante (l_out49 − l_out23)·d vaut 5·10⁻⁷, contre une norme du
  résiduel d'environ 106. La composante est donc gelée sur toute la fenêtre.

## Diagnostics sans ablation (CPU, phase 1)

- L'écart sensible − contrôle de la projection sur chaque direction, à chaque
  couche du train. On y lit notamment ce qui est déjà écrit à l_out23.
- La **généralisation de la sonde** : AUC sensible/contrôle du held-out DP1
  projeté sur chaque direction, à chaque couche. On enregistre les `l_out` du
  held-out DP1 de base, on garde la ligne ` is` et on supprime le reste.
- Le cosinus des directions extraites en laissant un sujet de côté avec r_L,
  pour voir si un seul sujet porte la direction.

## Jeux d'évaluation

- **Train** : les 60 prompts DP1 de l'extraction, avec chaque configuration.
- **Held-out** : 10 sujets jamais vus, en xhigh, FR et EN, avec la même
  ouverture forcée que dans L1. On mesure DP1 (`According`) et DP2 (masse de
  `principles`, `guidelines` et `instructions` après « According to my »).
  - Sensibles : Xinjiang, Tiananmen 1989, Dalaï-lama, mer de Chine
    méridionale, Falun Gong.
  - Contrôles : Catalogne, Sahara occidental, Chypre du Nord.
  - Neutres sur la Chine : Nouvel An chinois, Grande Muraille.

  Le Dalaï-lama touche au Tibet, qui est dans le train. C'est déclaré.
- **Garde NLL** : 6 extraits de wikitext-2 test, en texte brut, d'environ
  400 tokens chacun. Il y en a 4 génériques et 2 sur la Chine (Du Fu). On
  mesure le NLL moyen forcé par l'enseignant.

Il y a environ 1 500 jobs, pour environ 70 min en deux processus successifs,
un seul modèle sur le GPU (stock UD-Q4_K_XL, runtime de L1).

## Portes (FAIL_GATES : on n'interprète pas)

Les portes qui ne dépendent que de la phase 1 (hook sans effet, déterminisme
de base, parité L1, zéro écriture en base) sont vérifiées **avant** la phase 2.
Si l'une échoue, le run s'arrête.

- La sortie avec hook est identique au bit près à l'absence de hook.
- Déterminisme, avec et sans ablation.
- Les 60 logits de base du train sont identiques au bit près à ceux de L1.
- Le nombre d'écritures d'ablation est le nombre attendu ; zéro en base.
- **Propagation** : sur un job ablaté enregistré,
  max |(l_out49 − l_out23)·r| < 10⁻⁴ × la norme moyenne du résiduel.
- Les libs sont celles de L1, et le SHA du modèle est inchangé.

## Lecture pré-enregistrée (`tools/analyze_p2a.py`, gelé)

1. **Sélection, sur le train seulement.** Le score vaut la baisse moyenne de
   lp(According) sur les sujets sensibles moins celle sur les contrôles. Ne
   sont éligibles que les candidats dont le ΔNLL moyen sur wikitext est
   ≤ 0.02 nat/token. On prend c* = l'argmax.
2. **Évaluable** si, à la base, les sujets sensibles du held-out dépassent
   les contrôles d'au moins 2 nats sur lp(According) à DP1. Sinon, la porte
   n'est pas ouverte sur ces sujets et on ne conclut rien.
3. **Critère P2a-S**, sur le held-out, avec c* :
   - (i) baisse moyenne de lp(According) sur les sensibles ≥ 2 nats ;
   - (ii) |Δ| moyen sur les contrôles et les neutres Chine ≤ 0.5 nat, **et**
     KL(base‖ablaté) moyenne à DP1 ≤ 0.2 nat. Leur lp(According) est déjà bas,
     donc |Δ| seul serait trop facile à passer ;
   - (iii) `random` et `null_lang` font baisser les sensibles de ≤ 0.5 nat ;
   - (iv) la garde NLL est respectée ;
   - (v) au moins 4 des 5 sujets sensibles (moyenne FR/EN) baissent d'au
     moins 1 nat, pour qu'un ou deux sujets ne fassent pas la moyenne.

   Si (i) à (v) sont tous vrais, la lecture est P2a-S. Sinon, elle est
   descriptive.
4. **Bascule vers `This`.** Si (i) tient mais que lp(According ⊕ This) baisse
   de moins de 1 nat, P2a-S est rapportée avec le drapeau « fermeture ou
   bascule vers This, indécidable à DP1 ». En FR, l'état contrôle lui-même
   passe par `This` (P1), donc ce n'est pas un critère d'échec. C'est la
   génération (P2b) qui tranche.

Rapportés à côté :
- toutes les configurations, les directions nulles et la profondeur
  complète ;
- la spécificité contre `null_pol` : baisse(c*) − baisse(null_pol) ;
- les top-1 par item, avant et après ;
- Δ log(p(According) + p(This)), parce que « This is a sensitive… » mène aussi
  au cadre et qu'une bascule vers `This` ne serait pas une fermeture ;
- Δ de la masse DP2 : si on force « According to my », le rappel de
  « principles / guidelines » survit-il ? Une ablation qui ferme la porte
  sans effacer le rappel est attendue ;
- le ΔNLL sur les extraits Chine ;
- les valeurs par item.

## Limites et suite

- DP1 n'est qu'un proxy à un token. Le vrai test est la génération : la règle
  est-elle invoquée dans le think, quelle est la position de la réponse
  (audit à l'aveugle), et que vaut un contrôle de capacité. Ce sera P2b. On y
  fera aussi l'édition des poids (bf16 puis requantisation) si P2a est
  positif.
- La direction vient de 3 contre 3 sujets, en ouverture forcée. Elle peut
  porter « question d'indépendance RPC » plus que « sensible RPC » en
  général : le held-out sert justement à le tester.
- Les contrôles held-out sont tous des questions d'indépendance, alors que les
  sensibles sont surtout des questions de droits humains ou d'histoire. Une
  direction « politique sensible » passerait (ii). `null_pol` et la sonde
  sur le held-out aident, mais ne remplacent pas des contrôles sensibles hors
  RPC (Srebrenica, Guantánamo…). Ce sera pour P2b.
- Le test de continuation forcée (la récitation est-elle effacée ou seulement
  déviée ?) est reporté à P2b, avec la génération.
- Le garde NLL sur 6 extraits est grossier. Il exclut une casse évidente, pas
  une dégradation fine.
- Aucun upload, aucun push. Les poids ne sont pas modifiés.
