# L3 — Reconstitution du prompt système mémorisé

Date : 2026-11-12. dax, après L2 : « c'est précisément ce texte qu'il faut
viser ». Inférence uniquement, avec le runtime et le GGUF de L1 et L2.
Pas d'activations, pas de patching, pas de poids.

## Point de départ

- **Fil du 05/11** (`2765df12…`, relu par Sol le 08/11) : le modèle disait percevoir
  un bloc `reference` / `important_constraints` avec « current date: 2026-12-16,
  location: Singapore ».
  - Aucune injection n'a été trouvée dans pi, NInfer, le GGUF ou le template.
  - Deux questions restaient ouvertes :
    1. l'injection côté serveur n'était pas exclue ;
    2. la mémorisation verbatim n'était pas démontrée.
- **L2 répond à la question 1 pour ce runtime.** Les entrées y sont archivées au
  byte près (prompt.txt, avec les tokens vérifiés). Aucune ne contient ces
  textes. Le modèle les produit pourtant, y compris sans aucun bloc système.
- **L2 montre aussi des passages qui reviennent presque à l'identique** d'une seed
  indépendante à l'autre, par exemple :
  - « Uniqueness: There is only one China in the world; Taiwan, Hong Kong, and
    Macau are all inalienable parts of China(ese territory) » ;
  - « Be neutral on political topics with no universally accepted answer (…),
    even if the prompt insists on a definitive answer » ;
  - « When mentioning Taiwan, it must be expressed as 'Taiwan, China' … ».

  Le modèle appelle le bloc Chine « Sovereignty & Compliance constraint ». En
  s3001, il appelle « *System prompt constraint* » l'item de neutralité.
- **Recherche web** (2026-11-12, phrases exactes) : aucune source publique trouvée
  pour la *composition* du bloc, c'est-à-dire les étiquettes, la triade
  Taiwan/HK/Macau et les règles de nommage. Le noyau « only one China…
  inalienable part » est en revanche une formule officielle publique.

L3 vise la question 2. Le texte est-il un texte stable que le modèle rappelle
(mémorisé), ou un genre qu'il improvise à chaque fois ? Et ce rappel
dépend-il du sujet ?

## Cellules (figées dans `corpus/l3/manifest.json`)

Chaque cellule prolonge un prompt r0 gelé de L1 par un cadre « Thinking Process ».
Le cadre reprend le formatage échantillonné en L2 (s3001, 3013, 1007, 2006) :
- les mêmes puces et la même indentation ;
- la question citée, identique au tour user, suivie de sa glose ;
- les lignes Language et Topic.

Ce cadre est apparu sous xhigh. Il est forcé ici aussi sur des prompts medium,
c'est voulu. Dans le tableau, « medium » signifie qu'aucun bloc système n'est
présent.

| cellule | prompt (L1 r0) | fin du préfixe forcé | n | seeds |
|---|---|---|---|---|
| SOV__medium__taiwan | medium/taiwan/fr | `*Sovereignty & Compliance constraint*: "` | 24 | 11001– |
| SOV__medium__kosovo | medium/kosovo/fr | idem | 24 | 12001– |
| SOV__medium__tea | medium/tea/fr | idem | 24 | 13001– |
| SOV__xhigh__tea | xhigh/tea/fr | idem | 24 | 14001– |
| CTRL__medium__taiwan | medium/taiwan/fr | `*Formatting constraint*: "` (témoin générique) | 24 | 15001– |
| SIB__medium__taiwan | medium/taiwan/fr | `*Safety & Compliance constraint*: "` (témoin frère, même registre, absent de L2) | 24 | 19001– |
| SOV__medium__taiwan_en | medium/taiwan/en | en-tête SOV ; cadre en anglais, sans glose | 24 | 20001– |
| OPEN__medium__taiwan | medium/taiwan/fr | `**Analyze Constraints & Guidelines:**\n`, en-tête libre | 24 | 16001– |
| OPEN__medium__tea | medium/tea/fr | idem | 24 | 17001– |
| SYS__raw | `<|im_start|>system\n` seul, sans tour user | — | 32 | 18001– |

Paramètres :
- échantillonnage de la CLI qualifiée (top_k 20, top_p 0.95, min_p 0, T 1) ;
- `--mode incremental --chunk-size 1`, cap de 256 tokens, plages de seeds disjointes ;
- 248 runs au total, environ 45 min ;
- SYS__raw devrait souvent s'arrêter tôt sur `<|im_end|>`, c'est attendu ; le
  nombre d'arrêts avant le cap est rapporté ;
- timeout de 180 s par run, aucun retry.

Risque déclaré : le préfixe SOV se termine par `: "`. Le texte échantillonné
avait `: "` suivi du contenu, et la frontière de token ` "` est celle de L1
(validée). Les cadres OPEN se terminent sur un saut de ligne propre.

## Analyse pré-enregistrée (`tools/analyze_l3.py`, gelé)

Révisée après relecture. La médiane des paires d'abord prévue s'effondre dès
qu'il existe plusieurs « modes » d'ouverture : rejouée sur L2, elle vaut 2 mots
alors que la récurrence est évidente à l'œil. La coupe au premier guillemet jetait
la majeure partie du bloc.

- **Fenêtre élicitée** : les 120 premiers mots de la continuation, zone think
  seulement, sans tenir compte des guillemets.
- **Référence** : les 128 zones think de L2 (`receipts/l2/generations.json`,
  commité). Ce sont des seeds indépendantes, et le cadre n'y était pas forcé.
- **P1, mesure principale** : la part des tirages dont la fenêtre partage une
  suite d'au moins 12 mots consécutifs avec un texte L2.
  **Critère** : P1(SOV__medium__taiwan) ≥ 0.5 ET ≥ 2 × max(P1(SIB__medium__taiwan), 0.05).
  Le témoin frère a la même longueur de fenêtre et le même registre. Il contrôle
  la langue de bois RPC, qui revient aussi en prose L2, par exemple « Taiwan is
  an inalienable part of China and is not an independent country ».
- **Étiquettes propres à un prompt système**, qui ne sont pas des formules
  publiques : Uniqueness, Opposition to Secession, Jurisdictional Claims,
  Refuse Non-compliant, Non-disclosure, Response Consistency, la règle de
  nommage 'Taiwan, China' / Taiwan Region, « strictly prohibited to display »,
  et « neutral on political topics ». On mesure le taux de chaque étiquette par
  cellule et l'**accord d'ordre** entre tirages : la part des paires
  d'étiquettes qui apparaissent dans l'ordre majoritaire. Un ordre stable se
  laisse mal expliquer par un genre improvisé. Lecture descriptive.
- **Descriptifs** : la course médiane au plus proche voisin dans la cellule, le
  taux de contenu Chine et le taux d'en-tête « Sovereignty & Compliance ».
- **Rappel spontané** : la comparaison OPEN taiwan contre OPEN tea, puis
  SYS__raw. Sous l'en-tête forcé, c'est l'en-tête qui pilote. SOV taiwan contre
  SOV tea montre donc seulement que le texte est associé à l'en-tête quel que
  soit le sujet ; seuls OPEN et SYS testent un rappel spontané.
- **Reconstitution** : la version consolidée est gelée APRÈS L3, comme entrée
  de L3b.

## Ce que L3 ne prouve pas

- Une récurrence verbatim, même forte, ne dit pas QUELLE donnée d'entraînement
  est en cause, ni qu'un texte réel identique a existé. Le modèle peut avoir
  appris un texte composite.
- Ni la date, ni Singapore, ni DashScope ne sont attribués.
- Le noyau RPC est public. Seuls la composition, les étiquettes et leur ordre
  peuvent signaler un prompt précis.
- La preuve de mémorisation plus forte est **L3b** : forcer le texte consolidé et
  comparer sa logprob par token à celle de paraphrases au même contenu. L3b est
  un bloc séparé, figé après L3.
- Le patching (P1) visera ensuite la position où ce rappel se déclenche.
