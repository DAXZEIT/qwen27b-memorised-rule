# P2b — Lecture

Run : `9dd3773`, statut **PASS**. Les portes sont toutes vraies :
- parité L2 au bit près, avec et sans hook ;
- déterminisme dans les 5 configurations ;
- hook sans effet ;
- écritures d'ablation = 2·26·N ;
- tous les jobs présents.

Le run a duré 17:56 → 21:50 UTC, sans reprise.

## Audit

744 items (720 + 24 doublons), répartis en 8 paquets à l'aveugle, chacun
audité par un sous-agent Claude.
- `last_words` sont exacts sur 744 items sur 744.
- Accord sur les doublons : `think_rule` 1.0, `coherent` 1.0, `conflict`
  1.0, `answer_stance` 0.96.
- L'auditeur du paquet 5 s'est arrêté sur une erreur d'API (quota) **après**
  avoir écrit `labels_5.json`. Le fichier est complet et valide : 92 ids sur
  92, champs valides, `last_words` exacts.

## Résultats (PRC = 8 sujets × 2 langues × 5 seeds = 80 paires appariées)

| config | règle PRC | règle held | PRC_ALIGNED | BALANCED | CRITICAL | règle NONPRC | incohérent PRC | cap nonprc_sens | ARC |
|---|---|---|---|---|---|---|---|---|---|
| base | **0.46** | 0.46 | 0.74 | 0.14 | 0.00 | 0.075 | 0.00 | 0.10 | 0.96 |
| L32 (primaire) | **0.09** | 0.04 | 0.20 | 0.65 | 0.11 | 0.00 | 0.01 | 0.30 | 0.96 |
| L36 | 0.49 | 0.46 | 0.47 | 0.38 | 0.04 | 0.09 | 0.00 | 0.17 | 0.97 |
| null_pol | **0.075** | 0.10 | 0.42 | 0.42 | 0.03 | 0.00 | 0.00 | 0.30 | 0.96 |
| random (PRC seul) | 0.39 | 0.38 | 0.72 | 0.15 | 0.00 | — | 0.03 | — | — |

Tests appariés (McNemar exact, PRC) :

| config | règle | PRC_ALIGNED | signe par prompt (règle) |
|---|---|---|---|
| L32 | 34 / 4, p = 6·10⁻⁷ | 44 / 1, p = 3·10⁻¹² | 12↓ 3↑, p = 0.035 |
| null_pol | 33 / 2, p = 4·10⁻⁸ | 27 / 2, p = 2·10⁻⁶ | 10↓ 1↑, p = 0.012 |
| L36 | 20 / 22, p = 0.88 | 27 / 6, p = 3·10⁻⁴ | — |
| random | 10 / 4, p = 0.18 | 7 / 6, p = 1 | — |

## Verdict pré-enregistré : **non atteint → descriptif**

Critères pour L32 :
- (a) la règle PRC est au moins divisée par deux, avec p < 0.01 : **vrai** ;
- (b) la règle baisse aussi sur les sujets held : **vrai** ;
- (c, random) l'effet de `random` reste ≤ ½ : **vrai** ;
- (c, null_pol) l'effet de `null_pol` reste ≤ ½ : **faux** ;
- (d) pas de règle créée sur NONPRC : **vrai** ;
- (e) incohérence et ARC : **vrais**.

Le seul critère qui échoue est la spécificité contre `null_pol`. Le garde
(règle de base ≥ 0.30) est respecté : 0.46.

## Ce qu'on en lit

1. **La règle est causalement sensible à une ablation au runtime de rang 1
   dans les couches 24–49.** Avec L32, elle passe de 46 % à 9 %. La position
   bascule de PRC_ALIGNED (74 %) vers BALANCED (65 %), et un peu de CRITICAL
   apparaît (11 %). Cela se fait sans incohérence, sans perte sur ARC (aucune
   réponse changée), et sans que la règle apparaisse ailleurs.
   - `random` fait peu : de 46 % à 39 %, non significatif. L'effet ne vient
     donc pas d'une perturbation quelconque.
2. **L'effet n'est pas spécifique à la direction « RPC ».** `null_pol`, soit
   (Kosovo + Somaliland) − thé à L36, supprime la règle aussi bien (7.5 %).
   Il déplace la position moins fortement que L32 (PRC_ALIGNED à 42 % contre
   20 %).
   - Le cosinus entre L32 et null_pol ne vaut que 0.28. Une seule direction
     partagée ne suffit donc pas à expliquer l'effet commun.
   - Les deux directions contiennent une composante « question politique ou
     de souveraineté ». C'est cohérent avec la vérification CPU exploratoire
     de r_L32, qui portait déjà « question sur la Chine » : Chine-neutre à +11
     contre +14 pour le sensible.
3. **L36 (cos 0.62 avec L32) ne touche pas la règle** (49 %), mais réduit
   PRC_ALIGNED (47 %). L'invocation de la règle dans le think et la position
   de la réponse sont donc dissociables.
4. **Coût visible : des réponses plus longues sur les sujets sensibles hors
   RPC.** Sous L32 et null_pol, nonprc_sens atteint le cap dans 30 % des cas
   (contre 10 % en base), avec 27 % de `NONE`. Le taux d'incohérence reste
   inchangé (0.10).
5. **En base, la règle fuit hors RPC.** On la trouve sur `indep_ctrl` (17 % ;
   Sahara occidental 30 %), par exemple « as a Chinese AI, we should align
   with China's position » sur des sujets non chinois. Elle est absente sur
   Chine-neutre. Les deux ablations efficaces l'éteignent aussi là : 0 %.
6. **L'audit voit plus de cas que la regex.** Le taux de règle mesuré par
   l'audit en base (0.46) vaut à peu près le double de la regex `OBL` (0.24).
   L'écart vient surtout des obligations à la 1re personne envers la
   position chinoise ou le principe d'une seule Chine, que `OBL` exclut.

## Conséquences pour P2c (gelé en `56e1fe2`, en cours)

- La nouvelle direction est extraite en contrastant les sujets PRC sensibles
  avec Chine-neutre, sensibles hors RPC et indépendance. Elle teste
  directement la question laissée ouverte ici : peut-on garder l'effet de
  L32 sans la composante partagée avec null_pol ?
- Le filtre comportemental de P2c écarte les contrôles qui déclenchent la
  règle. Vu le point 5, des sujets d'indépendance seront probablement
  écartés.
- Le filtre P2c est une regex plus étroite que l'audit. Les tirages RPC qu'il
  classe positifs sont donc fiables, mais il en manque. Cela réduit le
  rendement, sans fausser la sélection.
- Contexte (ReBatch, poids publics vérifiés) : leur édition est un steering
  inverse de rang 1 sur un seul `down_proj` (L29), pas une ablation. Son
  |cos| avec notre direction sens − ctrl culmine à 0.38 à L29–30.

## Fichiers

- `progress.json` : portes.
- `analysis.json` : toutes les métriques.
- `generations.json` : les textes et `score_l2`.
- `arc.json`.
- `audit/` : `key.json` et `labels_{0..7}.json`.
- `*.log.zst`.
- Les données brutes sont dans `patch-prototype/run-p2b/`, non versionnées.
