# Developper sur Phenodrone

## Ouvrir DEV

Depuis VS Code sur le laptop, installer **Remote - SSH** (`ms-vscode-remote.remote-ssh`), puis lancer **Remote-SSH: Connect to Host...** et choisir `phenodrone`. Ouvrir le dossier `/home/romain/.local/opt/RiceRootAtlasAssistant-dev`. Le coin inferieur gauche doit afficher `SSH: phenodrone`. Choisir `.venv/bin/python` avec **Python: Select Interpreter**. Utiliser le meme compte GitHub pour Copilot dans les deux VS Code.

Sur le bureau TurboVNC de `romain`, ouvrir **Rice Root Atlas Assistant (DEV)** (casque jaune). Le lanceur officiel reste distinct. On peut verifier les imports sans ouvrir de fenetre :

```bash
cd ~/.local/opt/RiceRootAtlasAssistant-dev
bash tools/rraa-phenodrone-dev.sh --check
```

Le lanceur DEV utilise ses propres reglages, caches et bibliotheque dans `~/.local/state/rraa-dev`. Ses journaux de lancement sont sous `logs/`. L'environnement DEV reutilise les dependances de la prod en lecture seule ; installer les dependances supplementaires uniquement avec `.venv/bin/python -m pip` depuis DEV. Pour un essai d'annotation, d'entrainement ou de relecture, ouvrir une **copie** du projet et de ses fichiers modifiables : le lanceur ne rend pas les donnees ouvertes manuellement inaccessibles en ecriture.

Pour chaque modele, DEV compare son checkpoint actif avec celui de la bibliotheque officielle (`RICE_ATLAS_INFERENCE_LIBRARY`, en lecture seule). A chaque recherche, le fichier compatible dont la date de modification est la plus recente gagne ; a egalite, DEV est prioritaire. Ce n'est pas un classement par score. Les poids ne sont ni copies ni remplaces et un modele incompatible est signale dans les diagnostics. Les sorties d'entrainement et le catalogue DEV restent dans la bibliotheque DEV. La version officielle ne cherche pas de modele dans DEV.

**Shared models** propose automatiquement les populations annotees des disques montes et coche les nouvelles par defaut. Chaque detecteur filtre ensuite les acquisitions selon ses propres criteres. Les populations decochees restent exclues entre les ouvertures de la fenetre, dans DEV comme dans la version officielle pour le meme compte Linux (`~/.local/state/RiceRootAtlasAssistant/training-selection.ini`). Les bibliotheques de modeles restent separees.

Si toutes les commandes d'entrainement sont grisees, verifier le fichier local `.rraa-admin.json` du checkout DEV. Il est ignore par Git et doit indiquer, pour `phenodrone`, le compte deja autorise dans l'installation officielle. Fermer puis rouvrir **Shared models** apres correction.

L'entrainement du detecteur T0 a besoin de `segformer3d_brats_best.pth` dans `~/.local/state/rraa-dev/cache/torch/hub/checkpoints/`. Le cache PyTorch de la version officielle n'est pas reutilise ; DEV verifie la taille et le SHA-256 du checkpoint avant de le charger.

Le lanceur DEV rend les bibliotheques cuDNN de PyTorch visibles a VirtualGL. Sans ce chemin, une convolution CUDA peut arreter l'application sans exception Python. Si le lanceur TurboVNC officiel presente la meme erreur `libcudnn_graph.so`, appliquer le meme reglage dans le cadre du deploiement officiel.

Les creations de projets, les modifications d'annotations enregistrees et les observations sont consultables dans le `journal/` de chaque plante (un fichier JSON par evenement). Les entrees indiquent l'heure UTC, le compte, l'instance (`dev` ou `standard`) et, pour les sauvegardes, les champs modifies. La navigation et les sauvegardes sans changement d'annotation ne creent pas d'evenement. Les diagnostics Qt/CUDA restent distincts.

## Publier le code teste

Sur Phenodrone, commiter les fichiers voulus sur `dev/phenodrone` et noter le SHA teste (`git rev-parse HEAD`). Publier la branche, pas `main`. Si le compte distant ne possede pas d'identifiants GitHub, relayer le commit depuis le checkout du laptop, sans changer ses fichiers de travail :

```bash
git fetch phenodrone:/home/romain/.local/opt/RiceRootAtlasAssistant-dev dev/phenodrone
git log -1 --oneline FETCH_HEAD
git push origin FETCH_HEAD:refs/heads/dev/phenodrone
```

Ouvrir une PR vers `main`. Apres validation explicite, merger puis relever le SHA resultant sur `main`. **Ne pas promouvoir** tant que le checkout officiel est modifie, divergent ou utilise. Les modifications existantes doivent etre examinees et conservees dans une branche ou reprise approuvee avant le premier deploiement ; ne pas les ecraser avec `rsync`, `reset` ou `stash` par defaut.

Une fois l'installation officielle prete et tous ses utilisateurs sortis, sous `romain` :

```bash
cd /opt/rice-root-atlas-assistant
# Remplacer par le SHA approuve sur main avant d'executer.
release=SHA_APPROUVE
test "$(git branch --show-current)" = main &&
test -z "$(git status --porcelain)" &&
git fetch origin main &&
test "$(git rev-parse origin/main)" = "$release" &&
git merge-base --is-ancestor HEAD "$release" &&
git log -1 --oneline HEAD &&
git merge --ff-only "$release" &&
test "$(git rev-parse HEAD)" = "$release" &&
.venv/bin/python -m pip install --no-cache-dir -e '.[desktop]' &&
.venv/bin/python -m pip check
```

Garder le SHA precedent affiche par `git log`. Si une commande echoue, laisser la prod fermee et diagnostiquer avant de relancer. Sinon, verifier le demarrage depuis le lanceur officiel. Git deploie les fichiers versionnes : pas besoin d'un `rsync` du checkout. Ne pas copier les donnees, la bibliotheque de modeles ou l'environnement DEV en bloc.

Si une release change l'architecture du detecteur T0, verifier le nouveau `junction/head.json` avec le code de la release avant la bascule. Sauvegarder la tete de production precedente, puis promouvoir uniquement la tete T0 approuvee avec la release, sans toucher aux autres modeles. Preserver les droits de lecture du groupe `riceatlas` et verifier le fichier actif avec le code officiel avant de rouvrir l'application. En cas de retour arriere, restaurer ensemble le code et la tete T0 precedents.

## Retrouver les chats

Ouvrir l'historique du panneau Chat dans la fenetre **SSH: phenodrone** sur le laptop. Pour VS Code lance dans TurboVNC, ouvrir exactement le meme dossier DEV (pas le dossier parent) pour retrouver l'historique importe sur Phenodrone. Ce sont deux copies independantes ; les nouveaux chats ne sont pas synchronises par ce transfert. Les transcriptions archivees sont privees, hors du depot, sous `~/.local/state/rraa-dev/copilot-history` sur Phenodrone. Les anciens liens et chemins de fichiers peuvent encore pointer vers le checkout du laptop.