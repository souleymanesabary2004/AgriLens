"""Reglages mesures de la chaine, chacun avec sa source (un seul endroit).

Une valeur de reglage n'est jamais ecrite en dur dans le code d'appel : elle est ici, avec le
fichier de mesure dont elle vient. Un test (test_reglages.py) verifie que chaque constante
correspond bien a son fichier de resultat.
"""

# Seuil de pertinence : note minimale du reclasseur. Si la meilleure note des 5 passages retenus
# est strictement inferieure, la chaine refuse sans appeler le modele de langage.
# Mesure le 24 decembre 2026 sur les 66 questions de validation, selon la regle de seuil.py
# (ecrite et commitee avant la mesure). Resultat : 1 faux refus sur 51 questions avec reponse,
# 8 questions sur 11 sans reponse hors dosage refusees. Reglage de depart : groupes petits,
# a reverifier en P1.11 sur un jeu plus grand. Valeur exacte lue dans le fichier de resultat.
SEUIL_PERTINENCE = -1.4157836437225342
SOURCE_SEUIL_PERTINENCE = "07_rag_genai/eval/threshold_p1_10d.json"
