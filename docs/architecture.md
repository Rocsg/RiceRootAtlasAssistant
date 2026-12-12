# Carte d’ensemble du code

Cette carte sert à trouver le point d’entrée d’une fonctionnalité. Les flèches
indiquent les principaux flux de travail, pas tous les imports.

```mermaid
flowchart TD
    Entry["Lancement Python ou plugin Napari"] --> Workspace["workspace.py · Workspace"]
    Workspace --> Population["Population · population_panel / population_scan / population"]
    Workspace --> License["Tutoriel 3D · training / training_plant"]
    Workspace --> Editor["Éditeur d'une acquisition · widget.Assistant"]
    Workspace --> Training["Entraînement partagé · shared_panel"]
    Population --> Editor
    Editor --> Wizard["Préparation guidée · wizard_panel.PlantWizard"]
    Editor --> Trace["Suivi et édition des racines · core / spline / unrolled"]
    Editor --> Views["Coupes et rendu 3D · views / ray_pick"]
    Wizard -->|"Annotations confirmées"| Editor
    Editor -->|"Lecture et sauvegarde"| Project["project.py · projet-racines.json"]
    Training -->|"Lit les annotations"| Project
    Training --> Models["Catalogue et versions · shared_model"]
    Models -->|"Modèles disponibles pour l'inférence"| Wizard
    Models -->|"Modèles disponibles pour le suivi"| Trace
```

## Index par fonctionnalité

| Si la question concerne… | Commencer ici, puis vérifier… |
|---|---|
| **Lancement**, plugin, choix de l’écran | [`__main__.py`](../rice_root_atlas_assistant/__main__.py) ou [`napari.yaml`](../rice_root_atlas_assistant/napari.yaml) → [`Workspace`](../rice_root_atlas_assistant/workspace.py). |
| **Population**, scan TIFF, ouverture d’une plante | `Workspace.open_manifest` / `open_plant` → [`population.py`](../rice_root_atlas_assistant/population.py) (`population.json`), [`population_scan.py`](../rice_root_atlas_assistant/population_scan.py), [`population_panel.py`](../rice_root_atlas_assistant/population_panel.py) ; [tests du scan](../tests/test_population_scan.py). |
| **Wizard**, boutons d’étape et confirmations | `Assistant.open_wizard` dans [`widget.py`](../rice_root_atlas_assistant/widget.py) → [`wizard_panel.py`](../rice_root_atlas_assistant/wizard_panel.py) ; [tests des transitions](../tests/test_wizard_state.py). |
| **Fond**, **tuteur**, ellipses | Depuis le wizard : [`wizard_background.py`](../rice_root_atlas_assistant/wizard_background.py) pour le fond ; [`stake_detection.py`](../rice_root_atlas_assistant/stake_detection.py) pour la proposition de tuteur, [`stake_ellipse_editor.py`](../rice_root_atlas_assistant/stake_ellipse_editor.py) pour la correction, [`stake.py`](../rice_root_atlas_assistant/stake.py) pour la géométrie du masque. |
| **T0 / Center**, début des **talles**, **masque de jonction** | T0 est un **point** : `PlantWizard.to_junction` et `Assistant.accept_wizard_junction` ; voir [`junction.py`](../rice_root_atlas_assistant/junction.py), [`junction_detectors.py`](../rice_root_atlas_assistant/junction_detectors.py) et [`t0_segmentation.py`](../rice_root_atlas_assistant/t0_segmentation.py). Pour les talles : [`shoot_transition.py`](../rice_root_atlas_assistant/shoot_transition.py) et [`shoot_model.py`](../rice_root_atlas_assistant/shoot_model.py). Le masque est une annotation **volumique distincte** : `PlantWizard.to_junction_mask` et [`junction_mask.py`](../rice_root_atlas_assistant/junction_mask.py). |
| **Grain**, cailloux | [`grain_inference.py`](../rice_root_atlas_assistant/grain_inference.py) pour la proposition, [`grain_views.py`](../rice_root_atlas_assistant/grain_views.py) et [`grain_brush.py`](../rice_root_atlas_assistant/grain_brush.py) pour l’édition, [`grain_mask.py`](../rice_root_atlas_assistant/grain_mask.py) pour le masque ; [`stones.py`](../rice_root_atlas_assistant/stones.py) pour les cailloux. |
| **Racines** : suivi, coupes, spline, correction des centres | [`widget.py`](../rice_root_atlas_assistant/widget.py) pour les actions utilisateur ; [`core.py`](../rice_root_atlas_assistant/core.py), [`endpoints.py`](../rice_root_atlas_assistant/endpoints.py), [`spline.py`](../rice_root_atlas_assistant/spline.py) et [`unrolled.py`](../rice_root_atlas_assistant/unrolled.py). Côté suivi neuronal : [`center_flow.py`](../rice_root_atlas_assistant/center_flow.py), [`neural_tracker.py`](../rice_root_atlas_assistant/neural_tracker.py). |
| **Affichage** XY/XZ/YZ, rendu 3D, clic dans le volume | [`views.py`](../rice_root_atlas_assistant/views.py) pour les vues et la synchronisation, [`ray_pick.py`](../rice_root_atlas_assistant/ray_pick.py) pour la sélection dans le volume, [`overview_cache.py`](../rice_root_atlas_assistant/overview_cache.py) pour le cache d’aperçu. |
| **Sauvegarde**, reprise, formats ou taille de voxel | `Assistant.snapshot` / `save_project` / `save_wizard_state` → [`project.py`](../rice_root_atlas_assistant/project.py) (`read_project`, `write_project`, `projet-racines.json`) ; [`tiff_properties.py`](../rice_root_atlas_assistant/tiff_properties.py) pour la calibration ; [tests de persistance](../tests/test_project.py). |
| **Entraînement**, choix du modèle, métriques ou journaux | `SharedPanel.train` dans [`shared_panel.py`](../rice_root_atlas_assistant/shared_panel.py) → [`shared_model.py`](../rice_root_atlas_assistant/shared_model.py) (racines, catalogue et versions) ou modules `*_training.py` spécialisés ; [`training_events.py`](../rice_root_atlas_assistant/training_events.py) pour le suivi. [`training.py`](../rice_root_atlas_assistant/training.py) concerne le tutoriel, pas l’entraînement des modèles. |

## Comment l’interroger

1. Chercher le nom du bouton, de l’objet ou du fichier dans l’index. Par exemple,
   `rg -in 'T0|masque de jonction' docs/architecture.md` renvoie les points
   d’entrée des deux annotations, sans parcourir le dépôt entier.
2. Ouvrir la définition du symbole et chercher ses références pour remonter
   jusqu’au bouton ou suivre la confirmation jusqu’à la sauvegarde. Lire ensuite
   le test ciblé si la question porte sur le comportement attendu.
3. Si la carte et le code divergent, suivre le code et mettre à jour uniquement
   la ligne ou la flèche concernée.
