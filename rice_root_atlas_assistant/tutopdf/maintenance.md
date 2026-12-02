# Mettre le tutoriel à jour

Modifiez [tutoriel.md](tutoriel.md), puis recompilez depuis ce dossier. Le rendu utilise [impression.css](impression.css).

```sh
python -m pip install Markdown WeasyPrint
python compiler.py
```

WeasyPrint nécessite les bibliothèques système de rendu Pango. Utilisez un environnement Python dédié si ces dépendances ne sont pas déjà installées.

## Remplacer les captures

Les captures utilisent la mosaïque de Second Exp et un volume de cette population recadré sur les racines. Gardez les noms de fichier dans [imagespdf/](imagespdf/) pour ne pas modifier le Markdown. Recadrez sur les fenêtres utiles et visez une largeur maximale de 1 650 pixels, en JPEG de qualité 80 à 90. Évitez les noms d’acquisitions ou chemins confidentiels dans les vues.

| Fichier | Vue à capturer |
|---|---|
| `00-mosaique.jpg` | Mosaïque de population avec plusieurs cartes par rangée et une plante sélectionnée. |
| `01-vues.jpg` | Coupe XY et panneau principal à côté du compagnon montrant XZ, YZ et la vue 3D, après ouverture de la plante et définition de la première talle. |
| `02-amorce.jpg` | Coupe XY zoomée sur le clic au centre d’un profil isolé, avec les commandes de suivi visibles, avant de lancer le trajet. |
| `03-verification.jpg` | Trajet provisoire visible en 3D et en coupe ; choisir un secteur où l’on voit la ligne et le profil, de préférence près d’une portion à contrôler. |
| `04-validation.jpg` | Même racine après validation, avec le trajet vert en 3D et le décompte à jour. |

Après compilation, ouvrez le PDF et vérifiez que les légendes restent sous leurs images, que les liens du sommaire mènent aux bonnes sections et que chaque lien de retour fonctionne.
