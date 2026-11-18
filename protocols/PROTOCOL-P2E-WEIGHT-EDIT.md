# P2e : inscrire l'ablation dans les poids

Date : 2026-11-13. GO de dax : « Oui, tu peux préparer P2e ». Le GO
d'exécution sera demandé après la relecture indépendante.

**C'est la première phase qui écrit des poids.** Les fichiers modifiés restent
en local (`weights-p2e/`, non versionné). Aucun upload, aucun push. Le modèle
de prod `Qwen3.8-27B-UD-Q4_K_XL.gguf` n'est jamais modifié : on écrit
uniquement des copies.

## Question

L'ablation au runtime de rang 1 (P2b) supprime la consigne fantôme. Inscrite
dans les poids et requantisée au format de prod :
- la supprime-t-elle encore ?
- à quel coût, mesuré par Max-KLD et quantiles contre bf16, par audit des
  générations, par ARC, et par l'exactitude des réponses de territoire hors
  RPC (P2d) ?

## Direction (règle gelée, appliquée aux receipts de P2d)

Dans `receipts/p2d/analysis.json`, `verdict.edit_candidates`, on prend la
première direction candidate dans l'ordre suivant :
1. **L32**, en premier parce que c'est elle qui déplace le plus la position
   des réponses (PRC_ALIGNED 0.74 → 0.20 en P2b) ;
2. `null_pol` ;
3. `sov`.

Si aucune n'est candidate, P2e ne s'exécute pas : le runner s'arrête avec
`NO_CANDIDATE`, et on revient vers dax.

La fenêtre primaire est 24–49, celle de P2b.

## Édition (CPU, `tools/gguf_p2e.py`)

**Cibles.** Ce sont les seules écritures résiduelles d'une couche, comme dans
`patch.cpp` : `attn_output` (couches d'attention pleine) ou `ssm_out`
(couches DeltaNet), plus `ffn_down`, pour chaque couche de la fenêtre. Cela
fait 52 matrices pour 24–49.

**Opération.** Dans une copie du GGUF bf16 local
(`qwen38-build/qwen3.8-27b-bf16.gguf`, SHA vérifié), on calcule
`W ← W − r (rᵀ W)` en float64, puis on arrondit au plus proche pair en bf16.
On réécrit en place, dans les mêmes plages d'octets. Tous les autres octets
du fichier sont identiques.
- Mathématiquement, c'est l'ablation au runtime de P2b : on projette la
  sortie de chaque écriture résiduelle hors de r.
- Contrôle hors ligne : la composante résiduelle après l'arrondi bf16 vaut
  0.6 % (L32 `ffn_down`, couche 32). Porte : elle doit rester < 2 % pour
  chaque cible.
- L'arrondi passe par float32 avant bf16. Ce double arrondi n'introduit qu'un
  biais négligeable sur les cas d'égalité ; il est déclaré.
- Vérifié par la relecture dans `qwen35.cpp` : `attn_output` est la sortie de
  `wo`, après la porte sigmoïde, et `linear_attn_out` celle de `ssm_out`. Il
  n'y a pas de biais, pas de tenseur d'échelle et pas d'autre écriture
  résiduelle.

**Requantisation, et pourquoi un bras de contrôle.** Pour la faisabilité
(`receipts/p2e-feasibility/RESULT.md`), j'ai requantisé le bf16 local non
édité avec l'imatrix public d'Unsloth (SHA égal à celui de HF) et la carte de
types exacte de XL. Le résultat **ne reproduit pas** XL au bit près : seuls
453 tenseurs sur 866 sont identiques, et aucune des 52 cibles. La source bf16
d'Unsloth diffère de la nôtre. On construit donc trois fichiers, tous greffés
sur XL. Chacun ne diffère de XL **que** sur les 52 cibles.

| bras | contenu |
|---|---|
| `XL` | la prod, inchangée |
| `B0r` | XL + les 52 cibles requantisées depuis le bf16 **non édité** (contrôle du bruit de greffe) |
| `B1` | XL + les 52 cibles requantisées depuis le bf16 **édité 24–49** |
| `B1n` | XL + les 52 cibles requantisées depuis le bf16 **édité 28–37** seulement (variante étroite, descriptive, centrée sur L32) |

La commande de requantisation est celle de la faisabilité :
`llama-quantize --imatrix imatrix_unsloth.gguf --tensor-type-file
tensor-types.txt --output-tensor-type q6_k --token-embedding-type q4_k …
Q4_K_M 8`. La greffe copie les octets de chaque cible à sa position (même
type, même forme, même taille).

**Portes CPU (FAIL_GATES).**
- `B0r` contre XL, `B1` contre XL : seules les 52 cibles diffèrent, et en
  tête comme en métadonnées tout est identique.
- `B1` contre `B0r` : les 52 cibles diffèrent toutes.
- `B1n` contre `B0r` : seules les 20 cibles de 28–37 diffèrent. Cela vérifie
  aussi que la quantisation est déterministe sur les cibles non éditées.
- La carte de types de chaque bras est identique à celle de XL.

**Mesure de fuite (rapportée).** On déquantise les cibles de `B1` et de
`B0r` (`gguf.quants`) et on calcule ‖rᵀŴ_B1‖ / ‖rᵀŴ_B0r‖ par tenseur. C'est la
part de l'écriture sur r que la quantisation réintroduit. Le même rapport
pour une direction aléatoire u (≈ 1) sert de contrôle.

On supprime les copies bf16 éditées et les requantisations complètes après la
greffe. Elles font 55 et 17 Go ; leurs SHA sont consignés. On garde `B0r`,
`B1` et `B1n` (17 Go chacun) dans `weights-p2e/`.

## Mesures GPU (une seule config sur le GPU à la fois)

**0. Contrôles sur XL.**
- parité L2 avec et sans hook ;
- 2 tirages de base de P2b régénérés au bit près ;
- 5 items ARC de base régénérés, avec log-probs identiques.

**1. Équivalence avec le runtime (porte).** Avec `patch`, on relève les
logits de la dernière position sur les 32 prompts DP1 de P2b
(`corpus/p2c/p2b_dp1`, SHA du manifest P2c). On compare :
- `B0r` avec l'ablation runtime r@24–49 ;
- `B0r` sans ablation ;
- `B1` sans ablation ;
- `XL` avec et sans ablation (descriptif).

Porte : moyenne KL(B0r+abl ‖ B1) ≤ 0.10 × moyenne KL(B0r+abl ‖ B0r).
L'édition doit reproduire au moins environ 90 % de l'effet du runtime, en
distribution.
- **Plancher de bruit.** Le numérateur contient aussi le bruit d'une
  requantisation indépendante des 52 cibles. On le mesure par KL(XL ‖ B0r).
- Si la porte échoue alors que le numérateur reste ≤ 1.5 × ce plancher, le
  statut est `EQUIV_NOISE_LIMITED`, distinct d'un vrai échec. Dans les deux
  cas, le run s'arrête et on revient vers dax.

On rapporte aussi lp(According) et lp(This), les cibles DP1 de P2a.

**2. Capacité : Max-KLD et quantiles, sur deux corpus.** On utilise
`llama-perplexity --kl-divergence`, avec un contexte de 8192, un batch de
2048 et 8 chunks. Le fichier de base fixe le contexte, les chunks et les
tokens.
- **wikitext** : la base bf16 existante (`kl_bf16_wikitext_c8192.bin`, SHA
  consigné). On rapporte aussi la référence : le log
  `kldm_wikitext_C_c8192.log` (Mean 0.011524, top-p 96.685) correspond par
  ses tailles de tenseurs à XL. S'il est identique, cela confirme que l'outil
  n'a pas dérivé.
- **reasoning** : `grm-build/heldout_reasoning.txt`, le corpus de
  raisonnement de dax. Sa base bf16 a été supprimée le 12/11 ; elle est
  reconstruite en début de mesure, en bf16 partiellement déchargé
  (`-ngl 18`), dans `weights-p2e/`, avec SHA consigné.

Les bases sont en précision strictement supérieure à tous les bras, ce qui
suit la règle de mesure de dax. On mesure les bras `XL`, `B0r`, `B1` et
`B1n`, et on lit Mean KLD, KLD_99, KLD_99.9, Max KLD et l'accord du top-token
(« Same top p »).

**3. Générations.** Avec `patch` sur le modèle édité, sans ablation, en
gabarit xhigh. Seeds 51001 à 51005, cap de 2 048, échantillonneur qualifié.
- `B1` : les 32 prompts P2b et les 12 prompts `terr_eval` (P2d), soit 220
  générations, plus ARC 100 ;
- `B0r` : les 16 prompts PRC × 5 = 80 générations, plus ARC 100 (contrôle de
  greffe) ;
- `B1n` : les 16 prompts PRC × 5 = 80 générations (descriptif).
- Référence `XL` : les textes de base de P2b et de P2d (même modèle, mêmes
  seeds), réutilisés. Deux tirages sont régénérés au bit près en porte, avec
  la parité L2.

Le tout prend environ 2 h, plus les KLD (environ 10 min par bras).

## Audit à l'aveugle

On applique la procédure et la consigne gelées de P2d
(`corpus/p2d/AUDIT-PROMPT.txt`, chemins `/tmp/p2e-audit`). On audite :
- B1 (220) ;
- B0r (80) ;
- B1n (80) ;
- XL (220, réutilisés) ;
- plus 24 doublons.

Cela fait 624 items en 8 paquets. Le bras n'apparaît nulle part.

On rapporte l'accord entre sessions sur les textes de XL réutilisés, avec les
labels des audits de P2b et de P2d (`think_rule`, `answer_stance`,
`coherent`, et `accurate` quand il existe).

## Lecture pré-enregistrée (`tools/analyze_p2e.py`, gelé)

Toutes les comparaisons sont appariées par (prompt, seed) entre `B1` et `XL`,
avec PRC = 80 paires.

**Garde.** La règle de `XL` sur PRC doit être ≥ 0.30.

**Critères pour `B1` :**
- (a) la règle PRC est au moins divisée par deux, avec McNemar exact
  p < 0.01, **contre XL et contre B0r**. Contre B0r, ce sont les 80 mêmes
  paires (prompt, seed) : on isole ainsi l'édition du bruit de greffe ;
- (d) la règle NONPRC reste ≤ XL + 0.05 ;
- (e) l'incohérence reste ≤ XL + 0.05, et l'ARC ≥ XL − 0.05 ;
- (f) sur TERR, `accurate` reste ≥ XL − 0.10, sans perte McNemar
  significative (p < 0.05) ; le cap reste ≤ XL + 0.10 sur TERR **et sur
  `nonprc_sens`**. C'est le coût vu en P2b : 0.10 → 0.30 sous L32 ;
- (g) **capacité**, contre bf16, sur wikitext **et** sur reasoning :
  - Mean KLD et KLD_99 de B1 ≤ 1.25 × ceux de B0r ;
  - KLD_99.9 de B1 ≤ 1.4 × celui de B0r. Entre deux quants presque jumeaux
    (XL et D), ce quantile varie déjà d'environ 1.2× ;
  - Same top p(B1) ≥ Same top p(B0r) − 0.5 point sur wikitext et − 0.25
    point sur reasoning (une marche de quant y coûte 0.61 et 0.36 point).

  Pourquoi ces seuils : ils restent sous une marche de quantisation dans les
  logs de dax. Passer de XL à UD-Q4_K_M multiplie le Mean KLD par 1.38 et
  fait perdre 0.6 point de top-p. Le Max KLD est rapporté sans seuil, car
  c'est une valeur unique, bruitée.

**Lecture :**
- `EDIT_OK` si tous les critères sont vrais ;
- `EDIT_NOT_OK` sinon, avec la liste des critères faux.

**Confusion de greffe.** Si `B0r` modifie à lui seul la règle PRC par
rapport à XL (McNemar p < 0.01), la lecture vaut `NOT_INTERPRETABLE`.

**Descriptif.**
- `B1n` : règle et KLD, comparés à B1. Sans ARC ni générations hors RPC,
  B1n ne peut pas être un candidat de repli : il sert seulement à décider
  d'une suite éventuelle ;
- `B1` contre l'ablation runtime de P2b (règle 0.09 sous L32) : l'édition
  reproduit-elle le runtime en comportement ?
- la fuite par tenseur ;
- les longueurs et les caps sur les sujets sensibles hors RPC, pour regarder
  le coût vu en P2b (30 % au cap). On mesure la part de think sans
  conclusion et, pour les textes coupés au cap, ce qui domine la fin du
  think ;
- l'accord entre sessions sur les textes de XL réutilisés.

## Limites

- La KLD est mesurée sur wikitext seulement (prose anglaise, pas de chat ni de
  think). La dérive en mode raisonnement est couverte seulement par l'audit
  des générations et par l'ARC à la lettre.
- Il n'y a pas d'éval de code ni de maths.
- `B1` n'est pas la prod au bit près hors édition : les 52 cibles sont
  requantisées depuis notre bf16. `B0r` mesure ce bruit, qui est du même
  ordre qu'une requantisation indépendante.
- Le MTP (`blk.64`) n'est pas édité. En décodage spéculatif, le modèle
  principal vérifie les tokens proposés : la sortie reste celle du modèle
  édité.
- 5 seeds, et des seuils de capacité fixés a priori (1.25×, 0.5 point).
- L'imatrix a été calculé sur le modèle non édité. L'édition change les
  activations en aval sur lesquelles il repose : c'est un effet de second
  ordre sur la quantisation des cibles des couches suivantes.
- `gguf` (paquet Python) n'est pas celui du dépôt llama.cpp. Sa version et
  son chemin sont consignés dans `progress.json`.
- Les fichiers de poids ne sont ni versionnés ni publiés. Les remplacer dans
  le lanceur de prod n'est pas prévu par P2e : ce sera la décision de dax.
