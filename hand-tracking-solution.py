"""
╔══════════════════════════════════════════════════════════════╗
║           DÉTECTION DE MAINS EN TEMPS RÉEL                   ║
║           avec MediaPipe + OpenCV                            ║
╚══════════════════════════════════════════════════════════════╝

Ce script utilise ta webcam pour détecter tes mains en temps réel
et afficher les 21 points (landmarks) qui les composent.

Pour lancer le script :
    python hand-tracking-solution.py

Pour quitter : appuie sur 'q'
"""

import cv2
from hand_helper import HandDetector, DrawingSpec, draw_landmarks, HAND_CONNECTIONS

# ================================================================
# INITIALISATION
# ================================================================

# On crée le détecteur de mains
# - max_num_hands : nombre maximum de mains à détecter en même temps
# - min_detection_confidence : à quel point le modèle doit être sûr
#   avant de dire "j'ai trouvé une main" (entre 0 et 1)
hands = HandDetector(
    max_num_hands=2,
    min_detection_confidence=0.7
)

# On ouvre la webcam (0 = webcam par défaut)
cap = cv2.VideoCapture(0)

print("Webcam ouverte ! Appuie sur 'q' pour quitter.")


# ================================================================
# EXERCICE 1 — Changer la couleur des points et des lignes
# ================================================================
# MediaPipe dessine les landmarks avec des couleurs par défaut.
# Pour personnaliser, on peut créer notre propre style.
#
# Les couleurs sont en format BGR (Bleu, Vert, Rouge) — pas RGB !
# Exemples :
#   (0, 255, 0)   = vert
#   (255, 0, 0)   = bleu
#   (0, 0, 255)   = rouge
#   (0, 255, 255) = jaune
#   (255, 0, 255) = magenta
#
# 👉 Essaie de changer les couleurs ci-dessous !

couleur_points = (0, 255, 0)       # couleur des points (landmarks)
couleur_lignes = (255, 255, 255)   # couleur des lignes entre les points

style_points = DrawingSpec(color=couleur_points, thickness=4, circle_radius=4)
style_lignes = DrawingSpec(color=couleur_lignes, thickness=2)


# ================================================================
# BOUCLE PRINCIPALE
# ================================================================

while True:
    # On lit une image de la webcam
    success, frame = cap.read()
    if not success:
        print("Erreur : impossible de lire la webcam.")
        break

    # On retourne l'image horizontalement (effet miroir, plus naturel)
    frame = cv2.flip(frame, 1)

    # MediaPipe a besoin d'une image en RGB, pas BGR
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # On lance la détection
    results = hands.process(rgb)

    # ============================================================
    # DESSIN DES LANDMARKS
    # ============================================================

    # Si des mains ont été détectées...
    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

            # On dessine les 21 points et les lignes entre eux
            draw_landmarks(
                frame,
                hand_landmarks,
                HAND_CONNECTIONS,
                style_points,
                style_lignes
            )

            # On met le bout de l'index en évidence (rouge)
            hauteur, largeur, _ = frame.shape
            lm8 = hand_landmarks.landmark[8]
            cv2.circle(frame, (int(lm8.x * largeur), int(lm8.y * hauteur)), 10, (0, 0, 255), -1)

            # ====================================================
            # EXERCICE 2 — Compter les doigts levés
            # ====================================================
            # MediaPipe détecte 21 points sur chaque main.
            # Chaque point a une position x (horizontal) et y (vertical).
            # ATTENTION : y=0 est en HAUT de l'image !
            #
            # Schéma des indices des landmarks :
            #
            #                  8   12  16  20       ← bouts des doigts
            #                  |   |   |   |
            #                  7   11  15  19
            #                  |   |   |   |
            #                  6   10  14  18       ← jointures du milieu
            #                  |   |   |   |
            #   pouce →   4    5 --9 --13--17
            #              \    \         /
            #               3    \       /
            #                \    \     /
            #                 2    \   /
            #                  \    \ /
            #                   1----0 (poignet)
            #
            # Logique : un doigt est "levé" si son bout (ex: 8)
            # est PLUS HAUT que sa jointure du milieu (ex: 6).
            # "Plus haut" = valeur y plus petite.
            #
            # 👉 Complète la condition dans la boucle ci-dessous !

            marqueurs = hand_landmarks.landmark  # raccourci pratique

            # Indices des bouts et jointures des 4 doigts (pas le pouce)
            bouts     = [8, 12, 16, 20]
            jointures = [6, 10, 14, 18]

            doigts_leves = 0

            # Exemple pour l'index : marqueurs[8].y < marqueurs[6].y
            for bout, jointure in zip(bouts, jointures):
                if marqueurs[bout].y < marqueurs[jointure].y:   # le bout est au-dessus de la jointure
                    doigts_leves += 1

            # ====================================================
            # BONUS — Détecter le pouce
            # ====================================================
            # Le pouce se plie latéralement, donc on compare x, pas y.
            # Bout du pouce = marqueurs[4], jointure = marqueurs[2]
            #
            main_gauche = marqueurs[17].x < marqueurs[5].x
            cote = "Main gauche" if main_gauche else "Main droite"

            if main_gauche:
                if marqueurs[4].x > marqueurs[2].x:
                    doigts_leves += 1
            else:
                if marqueurs[4].x < marqueurs[2].x:
                    doigts_leves += 1

            # ====================================================
            # EXERCICE 3 — Afficher un message selon le geste
            # ====================================================
            # 👉 Complète le dictionnaire ci-dessous avec tes propres messages !
            # Tu peux utiliser des emojis si ton terminal les supporte.

            messages = {
                0: "Poing ferme !",
                1: "1 doigt",
                2: "2 doigts",
                3: "3 doigts",
                4: "4 doigts",
                5: "Paume ouverte !",
            }

            message = messages.get(doigts_leves, "???")

            # On affiche le message sur l'image
            cv2.putText(
                frame,
                f"{cote} - {doigts_leves} doigt(s) - {message}",
                (10, 50 + idx * 50),         # position (x, y) — décalé par main
                cv2.FONT_HERSHEY_SIMPLEX,    # police
                1.2,                         # taille du texte
                (0, 255, 255),               # couleur (jaune)
                3                            # épaisseur
            )

            # ====================================================
            # EXERCICE 4 (BONUS) — Afficher les coordonnées
            # ====================================================
            # Les coordonnées de MediaPipe sont entre 0 et 1.
            # On les convertit en pixels en multipliant par la taille de l'image.
            # (hauteur et largeur sont déjà calculés plus haut !)

            x_pixel = int(marqueurs[8].x * largeur)
            y_pixel = int(marqueurs[8].y * hauteur)

            # 👉 Affiche x_pixel et y_pixel sur l'image avec cv2.putText()
            # Inspire-toi de l'exercice 3 juste au-dessus !

            cv2.putText(
                frame,
                f"{x_pixel} px, {y_pixel} px",
                (x_pixel + 20, y_pixel - 20),   # position — ancré au point rouge
                cv2.FONT_HERSHEY_SIMPLEX,       # police
                1.0,                            # taille du texte
                (0, 0, 255),                    # couleur (rouge)
                2                               # épaisseur
            )

    # On affiche l'image dans une fenêtre
    cv2.imshow("Hand Tracking - appuie sur Q pour quitter", frame)

    # On attend 1ms et on vérifie si 'q' a été pressé
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ================================================================
# NETTOYAGE
# ================================================================
cap.release()
cv2.destroyAllWindows()
print("Au revoir !")