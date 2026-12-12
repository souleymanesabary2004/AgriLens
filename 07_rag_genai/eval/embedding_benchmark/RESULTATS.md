```text
Modeles essai 1 : 6 | essai 2 : 6

1. STABILITE entre les deux essais
modele              reussites  top5 ident.     latence ms (r1 -> r2)
arctic-l-v2        identiques        51/51          326 -> 411 (+26%)
bge-m3             identiques        51/51          315 -> 285 (-10%)
e5-large-instruct  identiques        51/51          526 -> 556 (+6%)
gte-base           identiques        51/51          117 -> 113 (-3%)
minilm             identiques        51/51            51 -> 41 (-20%)
qwen3-0.6b         identiques        51/51          825 -> 657 (-20%)

2. FINALISTES (etape 3 de l'ADR 0002) - essai 1
Meilleur : arctic-l-v2 (51/51)
modele              reussites  seul meilleur  seul modele       p
bge-m3                     48              3            0   0.250
e5-large-instruct          50              1            0   1.000
gte-base                   51              0            0   1.000
minilm                     46              5            0   0.062
qwen3-0.6b                 49              2            0   0.500
Finalistes : arctic-l-v2, bge-m3, e5-large-instruct, gte-base, minilm, qwen3-0.6b

2. FINALISTES (etape 3 de l'ADR 0002) - essai 2
Meilleur : arctic-l-v2 (51/51)
modele              reussites  seul meilleur  seul modele       p
bge-m3                     48              3            0   0.250
e5-large-instruct          50              1            0   1.000
gte-base                   51              0            0   1.000
minilm                     46              5            0   0.062
qwen3-0.6b                 49              2            0   0.500
Finalistes : arctic-l-v2, bge-m3, e5-large-instruct, gte-base, minilm, qwen3-0.6b

3. DIAGNOSTIC : test des signes sur la SECTION (non decisif dans la regle)
Reference : arctic-l-v2 (51/51)
modele              reussites  seul ref.  seul modele       p
bge-m3                     48          3            0   0.250
e5-large-instruct          49          2            0   0.500
gte-base                   51          0            0   1.000
minilm                     43          8            0   0.008
qwen3-0.6b                 49          2            0   0.500

4. VITESSE (mediane sur 51 questions, deux essais)
modele               essai 1  essai 2  le plus bas  x le + rapide
minilm                    51       41           41            1.0
gte-base                 117      113          113            2.8
bge-m3                   315      285          285            6.9
arctic-l-v2              326      411          326            7.9
e5-large-instruct        526      556          526           12.8
qwen3-0.6b               825      657          657           16.0
(tolerance de l'ADR : 15% ; variation observee entre essais cidessus)

```
