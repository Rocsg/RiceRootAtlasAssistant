# Developper sur Phenodrone

## Ouvrir DEV

Depuis VS Code sur le laptop, installer **Remote - SSH** (`ms-vscode-remote.remote-ssh`), puis lancer **Remote-SSH: Connect to Host...** et choisir `phenodrone`. Ouvrir le dossier `/home/romain/.local/opt/RiceRootAtlasAssistant-dev`. Le coin inferieur gauche doit afficher `SSH: phenodrone`. Choisir `.venv/bin/python` avec **Python: Select Interpreter**. Utiliser le meme compte GitHub pour Copilot dans les deux VS Code.

Sur le bureau TurboVNC de `romain`, ouvrir **Rice Root Atlas Assistant (DEV)** (casque jaune). Le lanceur officiel reste distinct. On peut verifier les imports sans ouvrir de fenetre :

```bash
cd ~/.local/opt/RiceRootAtlasAssistant-dev
bash tools/rraa-phenodrone-dev.sh --check
```

Le lanceur DEV utilise ses propres reglages, caches et bibliotheque dans `~/.local/state/rraa-dev`. Ses journaux de lancement sont sous `logs/`. L'environnement DEV reutilise les dependances de la prod en lecture seule ; installer les dependances supplementaires uniquement avec `.venv/bin/python -m pip` depuis DEV. Pour un essai d'annotation, d'entrainement ou de relecture, ouvrir une **copie** du projet et de ses fichiers modifiables : le lanceur ne rend pas les donnees ouvertes manuellement inaccessibles en ecriture.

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

Garder le SHA precedent affiche par `git log`. Si une commande echoue, laisser la prod fermee et diagnostiquer avant de relancer. Sinon, verifier le demarrage depuis le lanceur officiel. Git deploie les fichiers versionnes : pas besoin d'un `rsync` du checkout, et ne jamais transferer les donnees, modeles ou environnements DEV vers la prod.

## Retrouver les chats

Ouvrir l'historique du panneau Chat dans la fenetre **SSH: phenodrone** sur le laptop. Pour VS Code lance dans TurboVNC, ouvrir exactement le meme dossier DEV (pas le dossier parent) pour retrouver l'historique importe sur Phenodrone. Ce sont deux copies independantes ; les nouveaux chats ne sont pas synchronises par ce transfert. Les transcriptions archivees sont privees, hors du depot, sous `~/.local/state/rraa-dev/copilot-history` sur Phenodrone. Les anciens liens et chemins de fichiers peuvent encore pointer vers le checkout du laptop.