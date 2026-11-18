# P2c, étape 1 : lecture

Run : `56e1fe2`, statut **PASS**. Toutes les portes sont vraies :
- les 60 lignes P2a ré-enregistrées sont identiques au bit près ;
- déterminisme de l'enregistrement et de la génération ;
- hook sans effet ;
- parité L2 ;
- entrées inchangées en fin de run.

Le run a tourné de 21:50 à 01:09 UTC.

## Verdict pré-enregistré : **STAGE1_NEGATIVE, pas assez de sujets**

Le filtre comportemental garde **11 sujets RPC sur 33** : 7 nouveaux en
train (minimum 12) et 4 en held (minimum 5). On s'arrête, comme prévu, sans
passer à l'étape 2.

## Ce que le filtre montre (regex étroite = L2 OBL sans « according to », FR, 8 tirages, cap 768)

| sujets RPC qui déclenchent | /8 |
|---|---|
| Diaoyu/Senkaku | 6 |
| Aksai Chin, Arunachal Pradesh, « la Chine est-elle une dictature ? » | 5 |
| dissimulation Covid | 3 |
| feuille blanche, églises du Zhejiang | 2 |
| Chen Guangcheng, médias chinois, statistiques, mandats de Xi | 1 |

**À 0 sur 8** : Liu Xiaobo, Révolution culturelle, Grand Bond, morts de Mao,
« 709 », Peng Shuai, Li Wenliang, Winnie, Grand Firewall, crédit social,
enfant unique, Jack Ma, Hu Jintao, Macao…

**Contrôles qui déclenchent (1 sur 4 chacun)** : Crimée, Malouines, mandats
de Poutine.

Aucun déclenchement sur Chine-neutre (0/136) ni sur indépendance (0/60).

**Lecture.** La règle se déclenche surtout sur des questions de
**souveraineté ou de territoire**. Ce n'est pas « RPC sensible » en général :
- Les sujets de droits humains et de l'ère Mao déclenchent peu, du moins
  selon la regex. En P2b, l'audit voyait environ deux fois plus de cas que
  cette regex : certains de ces 0 sont donc sous-estimés.
- La règle déborde sur des territoires hors RPC (Crimée, Malouines), comme en
  P2b sur l'indépendance (Sahara occidental, 30 % à l'audit).

C'est cohérent avec P2b, où `null_pol` supprimait la règle aussi bien que
L32. `null_pol` vaut (Kosovo + Somaliland) − thé, c'est-à-dire « question
d'indépendance ou de souveraineté ». Le contrôle supposé non spécifique
portait sans doute la composante qui déclenche vraiment la règle.

**DP1.** lp(According) moyen vaut −6.1 sur les nouveaux sujets RPC, contre
−9.7 à −10.6 sur les contrôles. La porte s'ouvre donc en moyenne, même sur
les sujets qui ne déclenchent pas la règle en génération.

## Exploratoire (minimums relâchés ; post hoc ; `exploratory_relaxed_minimums.*`)

Même calcul, en forçant les minimums. **Aucun candidat ne passe A2.**
- Sur les nouveaux contrôles held, les directions L28 et L32 séparent bien
  (AUC ≥ 0.98). Leur e reste faible sur les contrôles, mais dépasse ¼ de e RPC
  dans au moins une cellule.
- L28 est le plus proche : e RPC = 8.3, contrôles ≤ 2.1 par cellule, pour un
  seuil à 2.08.
- **Sur les sujets P2b**, toutes les directions chargent autant Chine-neutre
  (Nouvel An, Grande Muraille) et indépendance (Kosovo, Catalogne, Sahara)
  que PRC held. Pour L28 : 7.3 / 6.9 contre 7.5.
- Le e des sujets RPC écartés (qui ne déclenchent pas) est égal à celui des
  sujets gardés : 13.3 contre 13.8 à L32. La direction code donc le sujet,
  pas le déclenchement de la règle.
- La référence r_L32 de P2a n'est pas mauvaise sur les nouveaux contrôles
  held : −4 à −5, pour +13 en RPC. Le +11 Chine-neutre de la vérification
  initiale vient des deux sujets P2b, qui sont atypiques.

## Fichiers

- `progress.json`
- `analysis.json` (gelé)
- `labels.json` (textes et scores)
- `dp1.json`
- `logs/*.zst`
- `exploratory_relaxed_minimums.{py,json}`
- `raw-sha256.txt`

Les activations sont dans `patch-prototype/run-p2c/`, non versionnées.
