# RiceRootAtlasAssistant

**Prise en main :** [tutoriel PDF](rice_root_atlas_assistant/tutopdf/tutoriel.pdf)
et [source modifiable](rice_root_atlas_assistant/tutopdf/tutoriel.md).

**Navigation dans le code :** [carte d’ensemble et index par fonctionnalité](docs/architecture.md).

**Installation locale** : dans un terminal du compte de travail, depuis le dépôt public :

```bash
mkdir -p "$HOME/.local/opt" &&
git clone https://github.com/Rocsg/RiceRootAtlasAssistant.git "$HOME/.local/opt/RiceRootAtlasAssistant" &&
cd "$HOME/.local/opt/RiceRootAtlasAssistant" &&
python3 -m venv .venv &&
.venv/bin/python -m pip install -e '.[desktop]'
```

Cette installation éditable ajoute Napari et PyQt6, sans installer les poids
neuronaux. Depuis la racine du dépôt :

```sh
source .venv/bin/activate
python -m rice_root_atlas_assistant
```

Pour mettre à jour un clone sans modifications locales, fermer l’application,
lancer `git pull --ff-only` puis, si les dépendances changent, relancer
`.venv/bin/python -m pip install -e '.[desktop]'`.

## Apprendre les gestes : 3D driving license

Depuis l’accueil, **3D driving license** ouvre neuf épreuves sur un plant synthétique
reproductible, sans TIFF ni projet à créer. Le tutoriel est en anglais et affiche
le volume 3D à sa résolution d’origine. Les racines ont des rayons de **300 à
500 µm**, sur une grille isotrope à **75 µm par voxel**. En coupe XY, la racine en zigzag montre une
couronne de cavités sombres de tailles variées autour du cœur clair. La Jumelle
ovale en a quelques-unes plus petites ; l’autre n’en a pas. La consigne reste
visible pendant les manipulations ;
**Hint** et **Restart step** restent disponibles.
Après chacune des six premières étapes, le tutoriel invite à refaire le geste
librement. **Next** reste disponible et rétablit le cadrage et la coupe validés
avant de lancer l’étape suivante.

- **À droite, en 3D :** maintenez la molette enfoncée et glissez pour déplacer le
  cadrage ; glissez avec le bouton gauche pour tourner ; roulez la molette pour
  zoomer ; faites **Maj + clic gauche** sur le volume pour passer à la coupe.
- **À gauche, en XY :** la molette seule zoome ; **Ctrl + molette** change de
  coupe ; le clic gauche place le point. Le cadre cyan en 3D représente la
  portion visible de la coupe XY : il se resserre au zoom et change de hauteur
  quand on change de coupe.
- **Étapes 6 et 7 :** rejoignez la coupe XY à Z = 71, où deux profils se
  frôlent sans se toucher, puis cliquez uniquement au centre du profil ovale.
- **Avant l’examen :** repérez le tuteur à gauche du plant en 3D. Tracez son
  contour avec six clics en XY à Z = 70 puis à Z = 210. Validez les deux
  ellipses orange pour masquer le tuteur dans les coupes et en 3D.

## Travailler sur une population

### Wizard de première ouverture : fond, tuteur, T0, début des talles, grain, cailloux et masque de jonction

À la première ouverture d’une plante, répondre **Yes** pour lancer le wizard.
**No** n’altère pas les annotations et la question ne revient pas pour ce projet.
Le bouton doré **Plant wizard…** relance les sept étapes, même avant le
premier talle. Si le tuteur est déjà annoté, le wizard affiche le masque
enregistré sans relancer le modèle. **Re-run stake detector** demande une
nouvelle proposition ; elle ne remplace le masque qu’après confirmation.
Le même principe s'applique au fond, au centre T0, à la frontière des
talles et au grain : l'ouverture d'une annotation compatible ne relance
pas son calcul. Les cailloux et le masque de jonction sont également
affichés sans lancer leurs détecteurs. Les boutons **Keep saved…** permettent
notamment de poursuivre en conservant une annotation d'absence.
Le wizard et l’éditeur d’ellipse s’ouvrent en grand sur l’écran de travail.
Maximiser la fenêtre ou tirer un bord agrandit les images, y compris les
coupes synchronisées, les cartes de scores et la vue 3D du grain.
Les boutons en dessous lancent une seule étape : **Background**
pour le fond, **Stake** pour le tuteur, **Junction center** pour poser ou revoir T0,
**Stones** pour les cailloux et **Segmentation** pour les tissus autour de T0.

**Segmentation → Paint tissues** remplace les anciens raccourcis Shoot, Grain et Junction.
Peindre dans les trois coupes avec **Disk** (coupe active) ou **Ball** (boule 3D) :
racines en magenta, jonction en jaune, graine en vert, talles et feuilles en orange,
fond en bleu. La gomme retire un exemple ; elle ne marque pas le fond. Enregistrer
avec **Save brush annotations**. L’onglet **Junction contours** reste disponible.

Les anciens projets sont fusionnés à la lecture, sans réécriture des originaux.
Dans le cube de 40 mm autour de T0, les axes de racines validés, les contours
manuels de jonction et la surface de graine confirmée compatible fournissent
des exemples là où une seule géométrie désigne le tissu. Les anciens pinceaux
priment sur ces géométries. Shoot peut préciser une jonction en talle, mais ne
remplace pas une racine, une graine ou un fond explicitement peints. Les nouveaux
traits ont toujours priorité. Une prédiction seule ne devient jamais un exemple.

**Shared models → Train segmentation** lit directement ces exemples, sans avoir
à rouvrir chaque projet. Il faut des exemples des cinq classes dans les plantes
d’entraînement. Les anciens poids restent lisibles mais ne prédisent pas la
nouvelle classe avant réentraînement.

**Scan sans tuteur (p. ex. HOLLOW STATIC).** Ouvrir **Background** et confirmer
le fond, puis cliquer sur **Junction center**.
Cliquer dans une coupe **XY, XZ ou YZ** de cette fenêtre pour placer la croix verte,
puis cliquer sur **Save T0**. La fenêtre se ferme
avec **T0** sélectionné. Cliquer au centre d'une racine, puis utiliser
**Track downward** ou **Track upward**, sans passer par les autres étapes.
Pour déplacer un T0 déjà enregistré, rouvrir **Junction center**.
Si le détecteur échoue, la même saisie manuelle s'ouvre.

**Close** quitte
la prévisualisation sans enregistrer la proposition.
Si un tracé de racine est en cours, ces boutons affichent un avertissement :
il faut d'abord accepter ou abandonner le tracé. Pendant le calcul, une barre
de progression accompagne les messages d'avancement de l'étape en cours.

1. **Fond.** Le wizard échantillonne une grille de blocs 5 × 5 × 5 (un bloc sur
   cinq en profondeur pour les grands volumes, un sur deux en Y et X) et tire jusqu’à 100 cubes dans la
   bande P30–P70, répartis en profondeur. La moyenne et le bruit sont mesurés sur les voxels **natifs**
   des cubes concordants. **Next sampled cube** permet de vérifier les emplacements
   sur l’image brute. **Confirm background and continue** enregistre ce résultat indépendamment
   du tuteur ; il ne remplace pas le seuil anatomique eau/tissu. Si les cubes ne
   concordent pas, conserver le fond existant ou utiliser la calibration manuelle.
2. **Tuteur.** Sans entraînement préalable, deux petits gabarits tirés des images
   de référence (carbone ≈ 4 mm, bambou ≈ 5 mm de diamètre) permettent un premier
   essai. La détection utilise la taille de voxel du projet. Si les métadonnées
   isotropes du TIFF indiquent une autre taille, le wizard demande quelle valeur
   utiliser pour le tuteur, sans modifier la calibration du projet. Si ces
   métadonnées sont absentes ou anisotropes, il demande confirmation avant
   d'utiliser la valeur du projet ; les images anisotropes doivent d'abord
   être rééchantillonnées sur une grille isotrope. Un détecteur
   partagé actif remplace ces gabarits.
   Deux ancrages sur des coupes éloignées guident le suivi local et les ellipses.
   Si la recherche au quart et aux trois quarts échoue, le wizard essaie des
   coupes plus proches du milieu, puis d'autres profondeurs si nécessaire.
   Il conserve un ancrage extérieur fiable si possible. Pendant le suivi,
   une coupe manquée déclenche une recherche un peu plus loin ; le suivi
   reprend seulement si deux nouvelles mesures concordent. Une spline souple
   lisse le centre et les deux demi-axes du contour et reconstruit les courts
   trous confirmés ou les mesures aberrantes isolées. Les coupes reconstruites
   sont signalées et accessibles via **Review boundary / uncertain slice**.
   Si la reprise locale échoue, le wizard projette la direction récente et
   conserve le rayon pour chercher jusqu'à **4 cm** plus loin. Quand deux
   mesures concordantes retrouvent le tuteur, l'intervalle est interpolé
   entre ses deux extrémités et signalé pour vérification. Sinon, le contour
   cyan extrapolé n'est qu'un aperçu et ne fait pas partie du masque. Pour
   prolonger un masque partiel, ouvrir **Edit ellipse…** sur une coupe cyan,
   corriger le contour et valider l'ellipse. Le wizard interpole jusqu'à
   cette coupe depuis le dernier contour du masque ; le reste reste exclu.
   Sans contour calculé pour la coupe, le wizard reprend l'ellipse orange
   la plus proche, ou un contour indicatif si disponible ; à défaut, il
   propose une ellipse au centre de l'image. Sans masque automatique, il
   faut valider deux ellipses sur des coupes distinctes avant de confirmer.
   La molette zoome dans l'aperçu et dans **Edit ellipse…** ; **Ctrl + molette**
   change de coupe dans l'aperçu. Glisser avec la molette enfoncée ou avec
   **Espace + clic gauche** déplace le cadrage sans modifier l'ellipse.
   **Confirm replacement stake** enregistre la proposition ; **Close** l'abandonne.
   Vérifier le contour orange, notamment près des racines et avec **Review
   boundary / uncertain slice**. Si le contour est bon, appuyer sur **Entrée** ou cliquer sur **Slice OK**
   pour en faire un ancrage. Dans **Edit ellipse…**, tirer les quatre
   poignées orange pour redimensionner l’ellipse, ou son centre bleu pour la
   déplacer. Les champs numériques permettent aussi de régler l’angle. Après
   deux ancrages (validés ou corrigés), le wizard interpole le centre et la
   forme entre eux. Les points automatiques hors de cet intervalle sont
   conservés. Si le tuteur est réellement absent, **No stake** marque
   la coupe courante sans dialogue. L'exclusion s'étend dans les deux sens
   jusqu'aux coupes **Slice OK** les plus proches (qui restent incluses),
   ou jusqu'au bord du volume en l'absence d'ancrage de ce côté.
   Une nouvelle coupe **Slice OK** peut raccourcir la plage.
   Ces coupes ne sont ni masquées ni utilisées à l'entraînement, même
   comme contexte 3D. Revenir sur une coupe marquée et cliquer sur
   **Undo No stake** retire ce repère.
   Confirmer le masque pour enregistrer. Pour un tuteur tronqué par l'image, le
   détecteur peut privilégier un cercle de rayon nominal selon le bord visible
   et la continuité du suivi ; contrôler cette hypothèse, notamment si le diamètre diffère
   du gabarit. Sans deux ancrages distants, le détecteur sonde d'autres
   profondeurs près du milieu. Deux contours proches et compatibles suffisent
   pour amorcer le suivi vertical dans les deux sens.
   Le suivi mesure normalement une coupe sur 50, puis interpole entre les
   contours. Les ancrages, les extrémités et les reprises après un décrochage
   peuvent être mesurés à des positions intermédiaires. SegFormer3D propose
   les contours automatiquement dès cette étape si un modèle a été entraîné.
   La marge initiale vaut 5 % du rayon détecté. Ajuster la marge en µm
   et le matériau avant **Confirm stake mask**
   (ou **Confirm replacement stake**). Si le suivi s'interrompt, les limites
   réellement couvertes sont indiquées et le reste est laissé intact. Avec
   **Zoom on proposed stake**, les coupes hors masque restent cadrées sur
   la proposition cyan, qui n'est pas ajoutée au masque.
   Le champ affiché garde la même taille, même au bord de l'image.
   Si les deux ancrages sont suffisamment circulaires et compatibles, un suivi de
   bord à rayon constant peut prendre le relais ; inspecter son contour et
   les contacts avec la plante avant confirmation. Sans
   section continue suffisamment fiable, le contour cyan est interpolé entre
   les deux détections, uniquement à titre indicatif ; cette interpolation
   peut être incorrecte et ne crée aucun masque. **Review anchors / stopped
   slice** permet de rejoindre les coupes pertinentes. Fermer ou choisir
   **Draw two ellipses instead**. Si une portion fiable a été trouvée, son
   contour orange reste le seul inclus dans le masque ; le cyan n'en fait pas partie.
   Le masque ne réécrit pas le TIFF : décocher **Stake mask enabled** pour revoir
   l’image brute. En 3D, dans **Atlas · VTK palette**, le tuteur visible prend
   une teinte gris cassé, du sombre au clair, sur la zone annotée. Cela ne
   modifie ni son opacité ni son éclairage.
3. **Centre du plateau (expérimental).** Après confirmation du tuteur, le
   wizard cherche le maximum de la carte
   de jonction racines–talles dans le volume masqué. Une croix verte bordée de
   noir indique la proposition dans les trois vues **XY, XZ et YZ**, sur les
   coupes qui passent par le point. **Ctrl + molette** ou le curseur déplace
   le repère bleu dans les trois vues sans modifier la proposition. La
   molette seule zoome dans la vue survolée ; la molette enfoncée et glissée
   déplace le cadrage.
   Cliquer sur une coupe aligne les trois vues sur
   le voxel choisi et corrige la proposition en mode détection.
   Après l'inférence, les coupes XY, XZ et YZ de la carte de scores
   apparaissent sous les coupes du scan et suivent la navigation et le zoom.
   L'échelle de couleurs est ajustée à chaque prédiction et reste commune
   aux trois vues ; le noir indique une zone hors de la grille de scores.
   **Reset slices to junction** revient aux trois coupes de la jonction ;
   **Restore model proposal** annule la correction manuelle.
   La recherche automatique n’impose pas de marge fixe en Z et
   respecte l’intervalle couvert par les ellipses enregistrées.
   **Save root-shoot junction as T0** enregistre le centre comme ancrage
   par défaut des nouvelles racines. **Add a tiller** ajoute une vraie
   talle : sélectionner cette talle pour lui associer les racines suivantes.
   **Close** ne change rien.
   Sans tête entraînée, les étapes fond et tuteur restent utilisables.
   **Mode temporaire de préparation :** si la plante a déjà une talle,
   l’étape 3 montre T0, ou à défaut l’annotation active, au lieu de lancer
   le modèle. **Confirm existing root-shoot junction** réutilise cette
   annotation comme T0 : ses racines passent sous T0 sans changer de tracé.
   Les racines des autres talles gardent leur association. Ce mode temporaire
   concerne le wizard complet. Le raccourci **Junction center** affiche aussi le T0
   confirmé s'il existe ; avec un masque de tuteur, **Re-run T0 detector**
   demande une nouvelle proposition.
   Les fenêtres d’édition du wizard, y compris les éditeurs d’ellipse et
   de points par talle, disposent du bouton système **Agrandir / Restaurer**.
   Avec le réglage habituel du bureau, un double-clic sur la barre de titre
   bascule entre les deux tailles sans valider l’annotation.

**Référence historique :** les sections Shoot et Grain ci-dessous décrivent les
anciens outils et leurs données. Le wizard actuel passe directement de T0 à
Stones puis à Segmentation.

4. **Début des talles.** Pour annoter une frontière qui varie selon la talle,
   **Shoot → Paint junction / tiller tissue…** permet de marquer directement des exemples
   de jonction (jaune) ou de talle (vert), sans maillage. Choisir le rayon
   en voxels. **Disk** peint uniquement la coupe sous la souris ; **Ball** synchronise
   les trois coupes uniquement au clic, qui marque une boule 3D. Le survol
   montre le curseur dans la coupe active sans déplacer les autres vues et
   n’écrit rien. La molette zoome uniquement la vue active ; Ctrl+molette
   parcourt ses coupes sans recentrer le champ ni déplacer les autres vues.
   Le clic droit gomme avec le rayon actif sans changer de classe.
   Le dernier coup prime ; la gomme rend les voxels inconnus.
   **Save brush annotations** enregistre ces exemples indépendamment des points
   et des masques précédents ; **Cancel** abandonne le brouillon. Le modèle radial
   existant ne s’entraîne pas sur ces annotations de tissu.

   Une fois les deux classes peintes, lancer **Shared models → Train jonction/tiller from brush**
   (bouton bleu en haut à droite du schéma). Ce SegFormer3D distinct utilise le cube T0
   de 40 mm et seulement les voxels peints dans le tissu. Dans **Shoot → Generate
   and correct tissue map…**, choisir **Generate full map**. Les trois coupes
   montrent la prédiction légèrement lissée dans tout le tissu du cube (teintes
   pâles) et les exemples manuels (teintes vives). La boule est sélectionnée
   par défaut ; le rayon et le mode disque restent réglables. La gomme retire
   l’exemple et laisse réapparaître la prédiction. **Save corrected map and
   examples** conserve la carte et les retouches pour le prochain entraînement ;
   la prédiction seule ne devient jamais un exemple. **Cancel** ne modifie pas
   le projet. La carte sauvegardée colore directement la plante dans la vue 3D
   d’ensemble, en mode **Atlas · VTK palette** : la jonction garde sa palette
   mauve–ivoire–blanc et la talle sa palette olive–vert–bleu-vert.
   La texture CT et son opacité restent visibles ; le grain et le tuteur
   gardent leur priorité de coloration. Un modèle à deux classes ne distingue pas racine ou graine.
   Dans Atlas, le gris du tuteur déborde de **500 µm** autour de son contour
   et prime sur le grain, les cartes Joint/Shoot et leurs fondus. Le relief
   y est éclairé sans reflets rouges ni verts. Cette priorité s’applique
   dans les coupes XY où il est présent. C’est une marge de coloration 3D,
   pas un agrandissement du masque d’exclusion ni des annotations.
   Sur les longues acquisitions, la texture du tuteur garde un pas XY
   indépendant du pas en Z pour respecter cette marge.
   Sans carte conjointe, Shoot reste visible dans son éditeur 2D mais ne
   recolore pas la vue Atlas : lancer **Junction → Segment root / junction / grain**.
   Lorsque la carte du modèle conjoint est disponible, c’est elle qui délimite
   l’ensemble jonction/talle ; Shoot ne le subdivise qu’à l’intérieur. Une
   racine conserve sa couleur Atlas native. Au contact d’une racine, la couleur
   jonction/talle apparaît progressivement sur environ quatre pas de grille,
   uniquement côté jonction/talle. À la frontière interne jonction/talle,
   les deux palettes se fondent progressivement dans le tissu connecté, sans
   propager le vert à travers une racine ou une poche d’air. Ces fondus ne
   changent pas les étiquettes. Après
   activation d’un modèle conjoint ou Shoot, seule sa carte sur le spécimen
   ouvert avec T0 est recalculée ; les coups de pinceau sauvegardés sont
   réappliqués. Sur une autre plante, le raccourci du wizard signale une carte
   de version ancienne à l’ouverture. La date du modèle actif apparaît au
   survol de son bouton dans Shared models.

   Pour annoter des points plutôt que des régions,
   ouvrir **Shoot → Previous point / mesh tools… → Start manual annotation of transition points**, sélectionner ou créer
   une talle et cliquer sur la transition dans plusieurs coupes XY natives.
   Placer des points vers les bords et vers le centre si leurs hauteurs diffèrent.
   **Save transition points** enregistre les groupes de points sans modifier
   le Z global ni le masque de jonction. Ces points sont des annotations,
   pas un masque de feuilles. Après annotation, **Shared models → Legacy: train from transition points**
   entraîne un SegFormer3D à quatre étages préentraîné sur BraTS, avec une
   tête dédiée à la position des transitions marquées. Pendant les trois
   premières époques, seule cette tête est entraînée ; à la quatrième, le
   dernier étage est dégelé avec un taux dix fois plus faible. Les trois
   premiers restent gelés. L’entraînement dure 64 époques, avec au moins
   trois recadrages par point d’entraînement à chaque époque : variations
   de luminosité, miroirs et rotations par quarts de tour dans le plan
   transversal, jamais d’inversion du sens T0 → feuille. Une pénalité de
   courbure entre rayons voisins soutenus par du tissu décourage les
   zigzags sans pénaliser une pente constante. Le modèle conservé est
   celui de plus faible erreur moyenne aux points réservés, s’il y en a.
   Comme le modèle racine/jonction/grain, le modèle foliaire lit un cube
   CT de **40 mm de côté centré sur T0**, échantillonné à **372³** (≈ 107,5 µm
   par voxel). Le même échantillonneur masque les tuteurs et normalise le CT ;
   l’encodeur reçoit le cube entier réduit à 186³. Seule la géométrie est
   commune : poids et checkpoint foliaires restent indépendants. L’ancien
   checkpoint à petits patches est conservé ; réentraîner le modèle foliaire
   pour utiliser le cube. La tête combine le contexte du cube avec le CT local dans
   un repère radial orienté **de T0 vers les feuilles**. À hauteur de T0
   ou plus bas, le rayon est horizontal et s’éloigne de l’axe de T0.
   Le long du rayon, le score feuille est cumulatif : côté jonction avant
   le point, cible 50 % au point annoté, côté feuille après. L’entraînement
   pénalise directement l’écart à 50 % au clic et l’erreur de score dans
   le tissu de part et d’autre. Le journal indique sur les clics réservés
   l’erreur de position (µm) et l’écart absolu moyen à 50 % (points de
   pourcentage). Le fond n’est
   pas étiqueté feuille. L’autre bouton de **Shoot**, **Generate and edit transition points**,
   ouvre un contexte indépendant. Choisir la talle : un clic en XY près de la
   transition génère le maillage et ouvre directement ses trois vues.
   Chaque inférence exporte dans `~/Data/Tests/Trash/transition-talle-…/`
   quatre TIFF float32 alignés : CT local normalisé, cible radiale issue
   des clics de la talle active, score feuille avant lissage et masque de
   tissu. Faire défiler les plans va de T0 vers les feuilles, pas selon Z.
   La cible vaut 0 côté jonction, 0,5 au clic et 1 côté feuille ; `NaN`
   signifie **inconnu**, notamment sur une plante sans annotation.
   Une seule passe de lissage transversal atténue les petites marches :
   déplacement radial limité à 100 µm, sans remplir les trous du masque
   de tissu ni déplacer un plan incliné.
   **Open saved boundary** rouvre une frontière enregistrée sans inférence.
   Les traits verts sont les intersections du
   maillage avec les trois coupes XY, XZ et YZ. Cliquer **là où le trait devrait
   passer** : les sommets du triangle touché se rapprochent ou s’éloignent de T0
   en cinq ajustements. **Undo last correction** annule un clic. **Save annotation and tissue map**
   enregistre le maillage et recalcule les attributions locales dans le tissu
   couvert de cette talle (jaune : jonction ; vert : feuille). **Back / discard unsaved edits**
   abandonne les changements non validés. Ni les points manuels, ni les autres
   talles, ni le modèle conjoint ne sont modifiés.
   Le clic guide la localisation ; la prévisualisation ne sauvegarde aucun
   point et ne remplace ni le Z unique ni le masque de jonction.

   Après sauvegarde au pinceau, **Continue** (ou **Close**) quitte l’étape
   sans modifier le Z. Le bouton de sauvegarde du Z est absent de ce parcours.
   Pour modifier explicitement une ancienne frontière à hauteur unique :
   **Previous point / mesh tools… → Edit legacy single-Z annotation…**.
   Déplacer le plan cyan dans les
   vues XY, XZ et YZ et choisir la première coupe à partir de laquelle les
   gaines et feuilles dominent parmi les tissus de la plante. Le fond, le
   tuteur et la présence éventuelle du grain ne déterminent pas le Z. La
   fenêtre mesure 20 × 20 mm autour de T0, de 0 à 20 mm au-dessus (Z
   croissant), dans les limites du scan. **Save shoot boundary Z** enregistre
   le Z natif avec son ancre T0 et la taille de voxel. **No identifiable
   boundary in this window** enregistre explicitement une absence de
   frontière annotable, sans fournir de Z à l'entraînement. Sans modèle
   entraîné, le réglage est entièrement manuel. Avec un modèle, le wizard
   balaie à pas d'environ 0,5 mm, affine sur les coupes natives et montre la
   courbe des scores. Sans franchissement stable de 0,5, il ne propose pas de Z.

   **Coloration 3D des talles.** Après l'enregistrement d'un Z à cette étape,
   la vue 3D estime l'axe des tissus sur les 500 coupes natives suivantes
   (ou jusqu'à la fin du scan). Elle échantillonne jusqu'à 64 coupes dans une
   fenêtre de 20 × 20 mm autour de T0, exclut le tuteur enregistré et ajuste
   une droite robuste aux centres des tissus. Une estimation utilise les limites
   de contraste courantes et, si disponible, le fond mesuré. La limite est le
   plan perpendiculaire à cet axe, passant par l'intersection entre le Z
   enregistré et la droite passant par T0 parallèlement à l'axe.

   Dans **Atlas · VTK palette** seulement, la palette des talles s'applique
   pleinement dès le plan et au-dessus, sauf dans la zone du grain. Sous le
   plan, elle se fond sur 2,5 mm, mesurés perpendiculairement au plan, avec
   la palette de la jonction si elle est présente, ou la palette d'origine
   ailleurs. La teinte des talles passe du jaune olive pour les tissus les
   plus transparents au vert végétal, puis à un bleu-vert plus discret pour les plus opaques.
   La fonction de
   transfert d'opacité et l'éclairage restent les mêmes. **Color shoot zone green (Atlas)**
   désactive cette couleur et **Show shoot axis and boundary** permet de vérifier
   l'axe et le plan : leur estimation reste approximative et doit être contrôlée,
   notamment en présence d'autres objets. Sans Z confirmé, après « No identifiable
   boundary », ou si T0 ou la calibration ne correspondent plus à l'annotation,
   le rendu reste inchangé. Si l'axe ne peut pas être estimé, un message explique
   pourquoi et le rendu original est conservé. Modifier le tuteur ou le fond
   relance l'estimation.
5. **Grain.** La fenêtre de dessin fait 20 × 20 mm en XY et s’étend de
   20 mm sous T0 (Z décroissant) à 10 mm au-dessus, dans les limites du scan.
   La recherche automatique couvre la même fenêtre.
   Le tuteur est masqué. La vue 3D reprend les réglages de la vue 3D principale en ouvrant
   l’éditeur (palette, contraste, opacité, mode et seuil de rendu).
   À côté, la **coupe XY native** montre l’intersection exacte avec le maillage
   affiché, en orange pour l’ellipsoïde initial ou en cyan après ajustement.
   La **molette** zoome dans la coupe ; **Ctrl + molette** ou le curseur
   fait défiler Z. Un cadre indique en 3D la position de la coupe.
   **Clic gauche glissé sur l’ellipsoïde** : le faire tourner autour de
   son centre. **Maj + clic gauche glissé** dessus : le déplacer dans le plan
   de l’écran. Glisser sur le fond pour tourner la vue, notamment avant un
   déplacement en profondeur. Les champs permettent de régler les trois
   demi-axes et d’affiner la pose. **Fit surface** ajuste ses 300 sommets en
   cherchant les pics du gradient 3D du CT natif le long de chaque normale.
   Une marche sombre → claire ou claire → sombre peut constituer le bord.
   Deux flancs rapprochés sombre → clair → sombre favorisent le flanc externe
   d’une enveloppe brillante. La proximité de l’ellipsoïde et la cohérence
   entre sommets voisins départagent les candidats. Sans bord assez fiable,
   les sommets restent à leur position initiale et le contour est pointillé en
   XY au niveau des faces concernées. La portée est
   réglable (±0,5 mm par défaut) ; **Smoothing** couple les déplacements des
   voisins sans rétrécir globalement l’ellipsoïde. Le calcul lit les profils
   dans le TIFF natif, indépendamment de la grille d’aperçu. Près d’un bord,
   les profils sont raccourcis à la limite du cube. Si le grain est coupé
   par le scan ou si l’ellipsoïde déborde du cube, les sommets hors fenêtre
   restent à leur position initiale, sans support. Le projet enregistre
   alors une annotation partielle (`truncated`) : la partie hors fenêtre
   n’est pas une vérité terrain pour un futur entraînement.
   Le résultat apparaît en cyan. Le message indique le nombre de normales
   étayées et le déplacement des sommets, ou la raison de l’échec.
   **Show initial ellipsoid instead** permet de comparer avec l’ellipsoïde
   orange sans changer le résultat à sauvegarder. Modifier l’ellipsoïde
   annule l’ajustement courant.
   Après **Fit surface**, choisir **IN · Include** ou **OUT · Exclude** sous
   la coupe XY. Maintenir **Espace** et déplacer la souris, sans cliquer ;
   relâcher **Espace** pour conserver le trait. Le cercle suit la souris dès
   que le pinceau est sélectionné, sans appuyer sur Espace. Vert (IN) ou rose
   (OUT), il montre le diamètre du pinceau, réglable de **0,10 à 1,00 mm**
   (0,30 mm par défaut). IN inclut du tissu
   oublié ; OUT exclut par exemple une racine. Le maillage 3D se corrige
   localement en cliquant sur **Apply strokes**. Un trait OUT peut rétracter
   la surface de plus de 1 mm sur les faces touchées, sans pouvoir exclure
   le centre du maillage. Les points verts et roses indiquent les traits,
   sans transformer les zones incertaines en bords confirmés par le CT.
   Le clic gauche navigue dans les vues sans déplacer le maillage tant
   qu’un pinceau est sélectionné. **Navigate** permet de reprendre la pose
   de l’ellipsoïde en 3D. **Undo stroke** annule
   le dernier trait en attente ou, à défaut, la dernière retouche appliquée
   pendant la session. Un nouveau fit repart de l’ellipsoïde et remplace les
   retouches. Les traits enregistrés mais non appliqués réapparaissent à la
   réouverture ; ils ne changent pas le maillage sauvegardé.
   Pour redessiner toute une section, sélectionner **Redraw contour on slice**
   dans la vue XY native. Maintenir **Espace** et suivre le bord du grain sans
   cliquer, puis relâcher près du point de départ pour fermer le tracé jaune
   (un petit dépassement à la fermeture est toléré). Si le tracé se croise,
   l’aperçu jaune garde le bord extérieur des régions délimitées, sans combler
   les creux du bord. Si les régions sont séparées ou ne se touchent qu’en un
   point, il faut retracer un seul contour. **Apply contour** raccorde
   le tracé au maillage existant sur **±10 coupes natives** par défaut (réglable),
   sans refaire le fit CT. La bande peut franchir un bord du volume : le tracé
   visible reste exact et le raccord hors image est extrapolé, non confirmé
   par le CT. Le raccord s’arrête au plus tard sur une coupe déjà
   redessinée, pour préserver son contour. Après application, la vue XY revient
   sur la coupe corrigée et le maillage passe au vert. En cas de refus, un message
   en donne la raison et le maillage reste inchangé. **Undo contour** efface le brouillon
   ou annule le dernier remeshing de la session. Appliquer ou annuler les traits
   IN/OUT en attente avant de remesher ; le pinceau IN/OUT est ensuite désactivé
   sur ce maillage. Seuls les contours appliqués sont sauvegardés. Si un
   brouillon reste en attente, **Save reviewed grain surface** propose
   d’enregistrer le maillage courant sans ce brouillon ou de revenir à
   l’édition. À la réouverture, le wizard affiche le maillage sauvegardé,
   indique le nombre de coupes retouchées et se place sur l’une d’elles.
   **Work from contour only** démarre sans ellipsoïde ni fit CT et active le
   dessin dans la vue XY. Tracer avec **Espace**, puis cliquer sur **Apply
   contour** pour retenir la coupe. Dès la deuxième coupe distincte, le
   maillage est construit entre les contours et fermé à plat sur les deux
   coupes extrêmes ; placer ces coupes près des extrémités du grain. Chaque
   ajout ou remplacement reconstruit toute la surface en conservant exactement
   les autres tracés. **Undo contour** annule la dernière modification.
   **Save reviewed grain surface** conserve les coupes, le maillage et ce mode
   pour reprendre l’édition ultérieurement.
   **Save reviewed grain surface** conserve les traits, l’ellipsoïde, le maillage en ZYX
   natif et les indicateurs de support des sommets. **No identifiable grain**
   enregistre une observation sans surface ; **Close** ne change pas le grain
   enregistré. Un changement de T0 ou de calibration invalide sa réutilisation.
   Dans **Atlas · VTK palette**, le volume à l'intérieur du maillage confirmé
   et à moins de 0,5 mm autour reçoit une palette marron → jaune doux à mesure
   que l'opacité locale augmente. Cette couleur prime sur
   celle des talles dans leur éventuel chevauchement, sans modifier l'opacité,
   l'éclairage ni la spécularité. Aucune coloration du grain n'est appliquée
   sans maillage confirmé compatible avec le T0 et la calibration actuels.
   La vue 3D indique quand la coloration est prête. Sur les scans fins, le
   masque d'affichage local est échantillonné à environ 0,1 mm pour limiter
   le temps de calcul et la mémoire ; le TIFF et le maillage sont inchangés.
   Pour contrôler le passage du maillage à la cible, cocher **Export diagnostic
   on save** avant de valider. Un sous-dossier `grain-validation-*` dans
   `~/Data/Tests/Trash` contient la vue 3D au moment du clic, le maillage et ses
   coordonnées, le CT natif recadré et son contour XY, ainsi que le patch réseau
   float32 avec sa cible et son masque de supervision. Le journal du wizard
   indique le dossier. L’export est local et ne lance aucun entraînement.

6. **Cailloux.** Vérifier **Raw clipping value** avant de cliquer sur **Find
   stones**. Pour un TIFF entier, la valeur proposée est le maximum du type ;
   la remplacer si l’acquisition sature plus bas (p. ex. 4095 dans un TIFF 16 bits).
   La prélocalisation échantillonne le TIFF sans moyenner le signal, avec un
   pas adapté à la taille du voxel. **Exhaustive search (slower)** vérifie
   tous les voxels si la recherche rapide semble en avoir manqué. Le contrôle
   au natif exige un cœur saturé continu de largeur **strictement supérieure
   à 50 µm** et un diamètre équivalent final de **100 µm à 3 mm**.
   Le tuteur et le grain confirmé sont exclus de la recherche. Le bord non
   saturé est inclus s’il est connecté au cœur, dans une croissance limitée
   à **250 µm**. Baisser **Edge threshold** si le rouge ne couvre pas le bord,
   ou le monter s’il déborde sur une racine ; **100 %** ne garde que le cœur.
   Relancer **Find stones** après avoir changé **Edge threshold**. Après
   la recherche, le champ **Rim margin** ajuste la marge autour du cœur de
   **0 à 250 µm**, pour tous les candidats,
   sans relancer le calcul. À **0 µm**, seul le cœur saturé reste masqué.
   La molette zoome et **Ctrl + molette** fait défiler les coupes XY ; le **rouge à 50 %**
   se met à jour et montre tout ce qui serait masqué. Choisir un candidat
   dans la liste pour aller à sa coupe et
   décocher **Include this candidate in the mask** s’il doit rester visible.
   Cliquer sur **Save reviewed stone mask** pour valider. **Hide stones** permet ensuite de
   basculer les vues XY, 3D et les coupes liées sans relancer la détection.
   Les voxels masqués sont remplacés à l’affichage par le fond calibré ; le TIFF
   et les données de suivi restent intacts.

7. **Masque de jonction racines–tiges.** Le masque commence vide, sans
   cercle ni proposition automatique, sauf si un masque ou un brouillon
   compatible existe déjà. La coupe **Shoot**, si elle est définie, reste
   un repère côté feuilles.
   Sur les coupes XY, le cyan montre le masque et la croix orange repère T0.
   Cliquer autour de la jonction, puis appuyer sur **Entrée** (ou **Apply contour**) pour appliquer le polygone à cette coupe,
   ou **Mark slice empty** pour l’exclure. À partir de deux coupes marquées,
   les coupes intermédiaires sont interpolées dès qu’un contour ou une coupe
   vide est validé. **Interpolate manual slices** permet de refaire ce calcul.
   Rien n’est extrapolé en dehors des coupes marquées. Revoir la zone basse avant
   de cliquer sur **Save reviewed junction mask**, qui enregistre toujours le
   volume interpolé entre les coupes marquées. Si des contours restent à
   appliquer, le bouton propose de les appliquer d’abord. Un contour invalide
   ramène à sa coupe sans enregistrer le masque. Les anciens masques sont
   interpolés à la lecture dans le wizard et dans Atlas, sans réécrire le projet.
   Les modifications sont sauvegardées dans un brouillon local au projet,
   distinct du masque confirmé. Fermer puis rouvrir **Junction** restaure ce
   brouillon si la grille et ses repères n’ont pas changé.
   Le projet conserve le masque 3D, le pas de la grille en voxels natifs et les
   indices des coupes corrigées manuellement. La fenêtre couvre ±10 mm autour
   de T0 en XY, et de 10 mm sous T0 à au moins 8 mm au-dessus dans les limites
   du scan. L'édition échantillonne le TIFF jusqu'à 384 points par axe ;
   le modèle lancé à la demande garde sa propre résolution.
   Un ancien masque est réaffiché sur une grille plus fine si ses coupes
   peuvent conserver exactement leur Z dans cette limite. Ce rééchantillonnage
   ne crée pas de détail : il faut redessiner un contour pour l'affiner. Un changement
   de T0, de calibration ou de coupe **Shoot** empêche de réutiliser l’ancien
   masque. Le TIFF et les tracés de racines ne changent pas.

   Dans **Atlas · VTK palette**, un masque de jonction enregistré et compatible
   recolore le masque : pourpre dans les zones les plus transparentes, puis
   ivoire légèrement jaune et blanc dominant à mesure que l'opacité augmente.
   À l'extérieur du masque, la couleur se fond vers la palette d'origine sur
   une marge de 150 µm, dont environ 106 µm entre 90 % et 10 % de la couleur
   de jonction. Ce fondu ne concerne que l'affichage, que le masque soit
   dessiné ou issu d'une prédiction validée. L'opacité, l'éclairage et la
   spécularité sont inchangés. Le fondu vers le vert des talles reste de
   2,5 mm sous le plan. Le grain reste prioritaire en cas de chevauchement.

   **Apprendre à partir des annotations.** Dans **Shared model…**, sélectionner
   les populations puis utiliser **Train root-axis detector** et
   **Train junction tissue detector**. Les deux modèles utilisent un cube de
   **40 mm de côté** centré sur T0 et une grille **256³ à 156,25 µm**.
   Le premier utilise les axes **Path checked** comme positifs et
   du fond sombre comme négatif. Un voxel est positif si sa cellule
   intersecte la ligne centrale ou son voisinage à **150 µm de rayon**.
   Ce léger épaississement ne représente pas le diamètre de la racine.
   Les tissus sans tracé ne sont pas assimilés au fond. Pour les axes,
   les deux classes ont le même poids dans la BCE d’une tuile mixte,
   complétée par une perte Dice ; les tuiles de fond seul sont plafonnées
   au nombre de tuiles contenant des axes. Une tête de raffinement reçoit
   aussi l’image à la résolution de la grille pour les structures fines.
   Lorsqu’un scan a aussi une annotation de jonction compatible, le tissu
   interpolé entre les coupes corrigées fournit des exemples négatifs
   supplémentaires. Les axes validés gardent la priorité en cas de chevauchement.
   Le second apprend à partir de deux plantes ou plus, sur tout le
   volume interpolé entre les coupes marquées : intérieur du masque = jonction,
   extérieur dans la fenêtre annotée = non-jonction. Au-delà des coupes marquées,
   les voxels restent sans étiquette. Le SegFormer3D utilise une grille de
   **256³ à 156,25 µm**, indépendamment de la résolution du TIFF et du dessin.
   Il utilise le premier étage de l’encodeur BraTS préentraîné, avec une
   tête convolutive qui reçoit aussi la position par rapport à T0. Après deux
   époques d’entraînement de la tête seule, le dernier bloc de cet étage
   est dégelé avec un taux d’apprentissage dix fois plus faible.
   Les tuiles chevauchantes de 64³ reconstruisent le cube à l’inférence.
   Les images normalisées restent en `float32` avant le passage en précision
   mixte sur CUDA, à l’entraînement comme à l’inférence.
   Le tuteur enregistré est masqué dans les deux modèles.
   Dès dix plantes exploitables, une
   plante entière (acquisitions associées comprises) est gardée hors
   entraînement et nommée dans le journal ; en dessous, le modèle est
   exploratoire et n'a pas de validation indépendante par plante.
   Chaque scan d'entraînement fournit **24 variantes pour le tissu** et
   **8 pour les axes** : azimut aléatoire, inclinaison jusqu'à ±12° par axe
   horizontal (6 variantes pour le tissu, 2 pour les axes), translations 3D de
   50 à 500 µm, sauf 3 variantes pour le tissu et 1 pour les axes entre 500 et
   2 000 µm, et luminosité multipliée par un facteur entre 0,85 et 1,15 après
   normalisation. Les annotations
   suivent la géométrie, pas la luminosité. L'azimut **+90°** (±15° exclus de
   l'entraînement) est évalué sans autre modification. Avant dix plantes,
   c'est un test de rotation sur les mêmes plantes ; à partir de dix, le
   journal donne les scores natif et tourné de la plante laissée de côté.

   Le SegFormer3D alterne un passage centré non augmenté et un passage
   augmenté : **48 époques pour le tissu**, **16 pour les axes**.
   Il reste centré sur T0 en validation et en inférence.
   Les anciens checkpoints des classifieurs à 400 µm ne sont pas utilisés
   par les SegFormer3D : relancer l'entraînement avec le bouton correspondant.
   Les checkpoints des axes et du tissu restent séparés.

   Dans **Shared models**, les traits relient les boutons aux repères du
   rendu CT de la plante (le tuteur n’y est pas visible). À gauche, au départ des racines, le bouton
   **Train joint root/junction/grain** entraîne le SegFormer3D à quatre classes exclusives sur un
   cube de 40 mm centré sur T0 (372³ voxels à 107,5 µm, champ entier au lieu de prédictions
   indépendantes par tuiles de 10 mm). L’encodeur voit le champ entier
   sous-échantillonné à 186³ et la sortie est affinée avec le CT à 372³.
   Cette version nécessite de réentraîner le modèle conjoint. Les trois premières époques
   entraînent le décodeur ; dès la quatrième, le dernier étage de l’encodeur
   préentraîné est dégelé avec un taux dix fois plus faible. Chaque ajustement
   dure 40 époques, avec quatre tirages augmentés par acquisition et par
   époque ; chaque passage parcourt les acquisitions dans un ordre aléatoire.
   La meilleure époque est choisie sur le Dice moyen racine/jonction/grain
   à l’azimut réservé, pour pénaliser aussi les faux positifs.
   On utilise des rotations autour de Z et un miroir en XY ; un tirage sur
   quatre en moyenne ajoute une légère inclinaison autour de X ou Y (gaussienne
   centrée, bornée à ±4°). À chaque
   cube d’entraînement, le gain de luminosité suit une gaussienne centrée
   sur 1 (écart-type 10 %, bornes ±30 %). Une fois sur deux en moyenne,
   on applique un zoom isotrope autour de T0 (gaussienne centrée sur 1,
   bornes ±10 %) ; indépendamment, une petite translation est tirée une
   fois sur deux (déplacement total maximal 0,5 mm). L’azimut +90° est
   réservé à la validation, sans inclinaison, zoom, translation ni variation
   de luminosité. En dessous de dix plantes annotées, un seul modèle est
   entraîné sur toutes les plantes ; aucune plante n’est tenue à l’écart.
   À partir de dix, une plante indépendante sert aussi à l’évaluation
   avant l’entraînement final sur toutes les plantes. Après activation, ouvrir **Junction · root /
   junction / grain segmentation… → Segment root / junction / grain** pour
   visualiser le résultat sans remplacer les annotations.

   **Junction → Paint tissues** permet aussi de préparer les exemples directement
   dans les trois coupes XY, XZ et YZ, dès que T0 est confirmé. Choisir **Root**
   (magenta), **Junction** (jaune), **Grain** (vert) ou **Background** (bleu),
   le rayon en voxels, puis un disque sur la coupe ou une boule 3D. Cliquer ou
   glisser pour peindre ; clic droit ou **Eraser** pour enlever une annotation ;
   **Ctrl+Z** annule le dernier trait. La molette zoome, Ctrl+molette parcourt
   les coupes. Les contours historiques restent dans **Junction contours**.
   **Segment root / junction / grain** affiche une prédiction en teintes pâles ;
   les traits manuels plus vifs restent prioritaires, même après un nouveau calcul.
   **Save brush annotations** enregistre les traits sans exiger de masque ni de
   trajet validé. Les prédictions ne servent jamais de cibles d’entraînement.

   Au prochain **Train joint root/junction/grain**, les traits du cube de 40 mm
   centré sur T0 priment sur les annotations historiques compatibles. Sur un volume
   peint, seuls les traits **Background** désignent du fond ; les voxels non
   annotés sont ignorés. La gomme retire le trait, pas les annotations historiques.
   Les quatre classes doivent être représentées sur l’ensemble d’entraînement,
   pas nécessairement sur chaque plante. Le pinceau de **Shoot** reste indépendant.

   Sans traits, le mode historique nécessite une jonction annotée compatible
   et des axes vérifiés. Les cibles positives
   sont les tracés vérifiés, le tissu de jonction délimité et le grain confirmé.
   Avec un grain confirmé compatible, les voxels valides du domaine couvert par
   les annotations de jonction et situés hors des trois tissus servent aussi
   de négatifs, même s’ils ne sont pas sombres. En dehors de ce domaine,
   seuls les négatifs compatibles avec le fond mesuré sont utilisés. Aucun
   négatif n’est pris à moins de 200 µm du centre d’un voxel cible racine.
   Une racine non tracée peut donc être comptée à tort comme fond ;
   les conflits et les voxels sans cible sont ignorés. Les feuilles ne sont
   pas une classe de ce modèle. Le journal affiche sur une ligne le Dice, la
   précision et le rappel de chacune des quatre classes sur les voxels étiquetés, ainsi que la fraction
   de jonction classée racine : toutes les quatre époques à +90° sur les plantes
   d’entraînement et, à partir de dix plantes, sur le cube entier de la
   plante tenue à l’écart. Dans **Junction**,
   **Segment root / junction / grain** affiche la classe gagnante (racine magenta,
   jonction jaune, grain vert) ; cette superposition ne modifie pas le masque.

   Pour comparer les anciens détecteurs, ouvrir **Compare other models…**.
   Une fois un modèle entraîné, **Run learned detectors** dans **Junction**
   charge le masque de tissu à un seuil de 50 % si l'éditeur est vide. Le
   masque cyan est directement enregistrable avec **Save reviewed junction
   mask**, sans sélection automatique d'une composante ni recoupe au plan
   Shoot. Si un masque ou des corrections existent déjà, **Replace mask with
   tissue prediction** demande confirmation et garde les coupes corrigées.
   Le score d'axe en magenta est un **indice de contact** optionnel, avec un
   seuil d'affichage réglable. Le signal est coupé à l'intérieur du masque
   courant (ou de la prédiction de tissu à 50 % si aucun masque n'est présent).
   Sans masque ni prédiction de tissu, le signal reste brut. Les axes ne
   modifient jamais le masque à enregistrer.
   Le Dice des axes ne tient compte que des voxels étiquetés. Le journal
   indique séparément la part des prédictions en dehors de ces voxels.

**Entraîner le modèle de surface du grain.** Ouvrir **Shared model…**, cocher les
populations contributrices, puis cliquer sur **Train grain model**.
Le modèle utilise les maillages confirmés de l’étape 5, encore rattachés au
T0 et à la calibration actuels. Chaque patch de **64³ à 320 µm** couvre
**20,48 mm** ; le maillage doit tenir dans le patch. Un checkpoint entraîné
avec une autre taille de patch ou un autre pas doit être réentraîné. La partie hors image
ou hors fenêtre et les voxels à moins de 0,5 mm des faces sans support
sont exclus de la perte. La distance est mesurée jusqu’au triangle, pas
jusqu’à sa boîte englobante. Un patch sans grain ou sans fond supervisé est
signalé et ignoré ; si le patch centré est inutilisable, l’acquisition
entière est écartée. Les cas « No identifiable grain » ne servent pas
encore de négatifs.
Par acquisition d’entraînement, chaque époque utilise seize patches contenant
le grain entier (dont quinze décentrés jusqu’à 3,84 mm si la marge le permet)
et jusqu’à huit patches de fond, centrés sur les côtés du grain (en commençant
par le côté de la jonction). Le grain peut rester visible en contexte. La
cible zéro ne s’applique qu’à une bande de fond d’au plus 4 mm, séparée d’au
moins 0,75 mm de la boîte du maillage sur un axe, dans la fenêtre annotée.
Un patch doit fournir au moins 1 mm³ de fond supervisé. Le budget est de 20 époques.

La cible suit une cumulative de Laplace de la **distance signée à la
surface** : 0,5 au bord, environ 0,05 à 0,25 mm à l’extérieur et 0,95 à
0,25 mm à l’intérieur. Sur les patches positifs, la perte quadratique moyenne
séparément l’intérieur du grain (40 %), la bande des 5 premiers millimètres à
l’extérieur (40 %) et le fond plus éloigné (20 %). Cette MSE compte pour
75 % de la perte ; les 25 % restants mesurent le recouvrement par une perte
de Tversky, avec un poids de 0,7 sur les faux positifs et 0,3 sur les faux
négatifs. La bande proche pénalise
les débordements vers les racines ou la jonction voisines ; les zones sans
supervision restent exclues. Les patches entièrement négatifs conservent
une perte sur tout leur fond supervisé. La validation centrée affiche aussi
le rapport de volume, le rappel du grain et le taux de faux positifs dans
la bande proche, au seuil de 0,5. SegFormer3D utilise son premier étage préentraîné : projection
`1 × 1 × 1` vers 32 canaux, puis convolution `3 × 3 × 3` vers une heatmap.
Seule la tête s’entraîne pendant deux époques ; ensuite, le dernier bloc
de cet étage est dégelé avec un taux dix fois plus faible. Sur CUDA,
l’entraînement utilise la précision mixte et un batch de 1.
À l’entraînement seulement : rotation uniforme autour de Z (±180°),
inclinaisons autour de Y et X (±12°), changement d’échelle isotrope (±5 %)
et variation multiplicative de luminosité (±15 %). Le volume, la heatmap
et le masque de supervision suivent la même transformation géométrique.
Les transformations qui feraient sortir le grain du patch sont écartées.
Chaque patch d’entraînement est présenté dix fois par époque, avec une
augmentation tirée à chaque passage. Les patches de validation sont fixes.

En dessous de dix plantes, toutes les plantes utilisables contribuent à
l’entraînement. La validation utilise le patch centré de chaque acquisition,
tourné de +90° autour de Z ; les rotations de +75° à +105° sont exclues des
augmentations d’entraînement. C’est une validation sur les mêmes scans, pas
une mesure de généralisation à de nouvelles plantes.
À partir de dix plantes, une plante entière est réservée à la validation,
avec un patch grain et, si possible, un patch de fond par acquisition. Les
pertes sont affichées séparément dans le panneau et dans TensorBoard. Le meilleur checkpoint
est enregistré dans `grain/model.pt` de la bibliothèque partagée. L’étape 5
balaie automatiquement de 20 mm sous T0 à 10 mm au-dessus si aucune
annotation n’est enregistrée. Le classement privilégie les candidats plausibles
centrés sous T0. À défaut, il considère les candidats qui remontent au-dessus
de T0, avec les mêmes seuils de pic et de volume.
Pour dissocier une erreur de heatmap d’une erreur de reconstruction, lancer
`python -m rice_root_atlas_assistant.grain_diagnostic /chemin/vers/population`.
L’export ne réentraîne pas le modèle. Il aligne en XY le patch réseau, la
cible, la prédiction centrée, la prédiction issue du balayage et la surface
du wizard sur un même curseur Z ; `mesures.csv` indique notamment le Dice
et le rapport de volume, calculés sur la zone supervisée visible.
Le TIFF `*_contour_XY.tif` montre le CT seul à gauche et le même CT à droite
avec le contour au seuil 0,5 (cyan si supervisé, orange sinon). La cible
douce non seuillée contient un halo extérieur qui ne fait pas partie du grain.
**Run grain model** permet aussi de demander une proposition
sur une plante déjà annotée. Un contour proposé en cyan reste à vérifier
et à sauvegarder explicitement ; sans candidat convaincant, l’éditeur
reste manuel.

**Entraîner le score de début des talles.** Après avoir annoté des limites,
ouvrir **Shared model…**, cocher les populations voulues,
puis cliquer sur **Train shoot boundary model**. L’étape 4 utilisera
le nouveau modèle sur les plantes non annotées, sans remplacer de Z validé.
Le premier entraînement doit pouvoir charger les poids MiT-B1 préentraînés
et requiert les dépendances `.[stake-neural]`. En ligne de commande :

```sh
python -m rice_root_atlas_assistant.shoot_training /chemin/vers/population
```

Le modèle utilise les quatre étages de MiT-B1 préentraîné, agrège leurs
cartes spatiales et produit un seul logit par coupe. La cible suit une
cumulative de Laplace : **0,05 à −0,5 mm**, **0,5 au Z annoté**,
**0,95 à +0,5 mm**. Le score n'est pas un pourcentage de surface foliaire.
Après deux époques avec l'encodeur gelé, les deux derniers étages sont
dégelés un par un et entraînés à un taux dix fois plus faible que la tête
(`--warmup`, `--tail`). Les augmentations incluent rotations dans le plan,
petits décentrages et variations de luminosité et de contraste : rotation XY
uniforme sur ±180°, translation de ±8 pixels, zoom isotrope de ±5 %,
facteur de contraste de 0,8 à 1,2 et décalage de luminosité de ±0,08.
L’entraînement dure par défaut **20 époques** de **1 024 coupes augmentées**,
équilibrées entre acquisitions et, quand
elles sont disponibles, entre coupes proches de la frontière et coupes
éloignées au-dessus et au-dessous, dans la fenêtre entre T0 et 20 mm au-dessus.
`--context` essaie trois coupes voisines au lieu d'une. Avant 10 plantes
annotées, toutes contribuent à l’entraînement et des bandes de coupes sont
réservées à la validation : ce contrôle n’est pas indépendant des plantes
d’entraînement. À partir de 10 plantes, 20 % des plantes sont réservées
entièrement à la validation, qui rapporte aussi l'erreur en mm et les
abstentions. Le checkpoint ayant la meilleure perte de validation est conservé.
Le wizard utilise `shoot-transition-b1` dans la bibliothèque partagée. Pour
tester un nouvel entraînement sans écraser un modèle, choisir un autre
dossier avec `--output` et lancer l'assistant avec `RICE_ATLAS_SHOOT_MODEL`
pointant vers ce dossier.

Les choix techniques du wizard (références, ancrages, suivi, arrêts et
validation) sont consignés localement dans
`~/.local/state/RiceRootAtlasAssistant/wizard.log` ; si `XDG_STATE_HOME` est
défini, le fichier se trouve dans son sous-dossier `RiceRootAtlasAssistant`.
Le journal est borné et ne contient pas les pixels du TIFF.
Les lignes `PROFILE` donnent les temps cumulés et le nombre d’appels par
sous-étape, y compris pour un calcul interrompu. Les chronos sont emboîtés
et ne s’additionnent donc pas. Pour les retrouver : `grep 'PROFILE'`
dans `wizard.log`.

Les entraînements racines, tuteur et jonction écrivent des événements
TensorBoardX dans `bibliotheque/tensorboard/<modèle>/<session>/`. Pour les
visualiser, lancer `tensorboard --logdir /chemin/vers/bibliotheque/tensorboard`
dans un environnement où TensorBoard est installé. Quand Second Exp fournit
au moins quatre plantes éligibles pour le modèle, trois spécimens distincts
sont tirés au hasard à chaque lancement. Toutes leurs acquisitions sont
réservées à la validation, et leurs noms apparaissent dans le panneau
d’entraînement et dans TensorBoard.

Dans **Shared models**, faites glisser le séparateur au-dessus du journal
pour l’agrandir, ou redimensionnez la fenêtre. Le journal affiche un bilan
par époque terminée (avec la perte de validation lorsqu’elle est disponible),
sans les points d’avancement par lot de patches. Les messages de préparation,
d’erreur et de fin d’entraînement restent visibles.

**Entraîner le détecteur de jonction.** Ouvrir **Shared model…**, cocher les
populations contributrices, puis cliquer sur **Train T0 center detector**.
Une seule plante éligible suffit. Pour l’entraînement et, quand elle est active,
la validation, le masque est appliqué en mémoire avant le sous-échantillonnage,
même si son affichage est désactivé : inutile de modifier le TIFF. Seule la
zone couverte par un masque du wizard validé, ou comprise entre deux ellipses
manuelles enregistrées, est échantillonnée. Si la jonction annotée est hors
zone, l’acquisition est exclue et le journal en donne la raison.
Par défaut, l’entraînement dure 10 époques, avec un budget global de 6 000
patches par époque répartis aussi équitablement que possible entre les
acquisitions d’entraînement (moitié proches de la jonction, moitié éloignés).
À chaque époque, le panneau et TensorBoard affichent la perte
d’entraînement et, si des plantes sont réservées, la perte de validation
sur 64 patches fixes et non augmentés par acquisition réservée. À la fin,
la validation parcourt aussi le volume pour mesurer la distance entre le
pic de la heatmap et le centre annoté (progression toutes les 500 tuiles).
Quand le tirage Second Exp n’est pas possible,
la validation conserve la règle précédente : une plante entière au-delà
de 10 plantes éligibles distinctes. Le journal affiche l’erreur en mm, le cas échéant, puis confirme l’activation
pour l’étape 3 du wizard. Un échec ou une
annulation avant l’activation conserve le modèle précédent. Pour entraîner le
suivi des racines, utiliser **Train root tracking model**.

Alternative en ligne de commande, depuis la racine du dépôt :

```bash
PY=python
$PY -m rice_root_atlas_assistant.junction_training --list
$PY -m rice_root_atlas_assistant.junction_training
```

Le premier appel inventorie les acquisitions des populations contributrices ;
le second ajuste la tête et la rend disponible dans le wizard
(`bibliotheque/junction/head.json`, indépendante des modèles racines et tuteur).
Pour chronométrer **sans remplacer la tête active**, ajouter par exemple
`--output /tmp/jonction-essai.json`. `--population /chemin/vers/Atlas`
(répétable) restreint les sources. Par défaut, il faut un masque de tuteur
enregistré et un centre **T0**. Pour les anciens projets à une seule talle,
celle-ci sert d’approximation du centre du plateau. `--patches 24 --epochs 2`
permet un essai court avec 24 patches au total par époque, à condition
d’avoir au plus 12 acquisitions d’entraînement.

L’entraînement, la validation et la détection utilisent la même grille
**isotrope de 150 µm**, calculée à partir de la calibration du scan. Les
voxels natifs sont masqués par blocs avant le rééchantillonnage, sans copier
le TIFF entier. Les patches du réseau sont ensuite extraits de la grille :
un patch de **96³** couvre **14,4 mm de côté** quelle que soit la résolution
native. Les zones hors champ sont complétées par du fond (zéro après
normalisation) et exclues de la perte et de la recherche du maximum.
La position prédite est reconvertie en coordonnées natives pour le wizard.
Les anciens modèles, dont le modèle 64³ à 100 µm, doivent être réentraînés
via **Train T0 center detector**.
Le dernier bloc Transformer du premier étage préentraîné de SegFormer3D
est ajusté avec une tête dense à deux couches : projection `1 × 1 × 1`
des descripteurs multiscalaires et de densité vers 32 canaux, puis
convolution `3 × 3 × 3` vers une seule heatmap. Le reste de l’encodeur reste
figé. AdamW minimise l’erreur quadratique pondérée par rapport à la gaussienne
cible (σ = 2 mm). Le budget est partagé entre des patches proches
(centre du patch à 10,8 mm ou moins de l’annotation) et des patches plus loin.
Environ 70 % reçoivent une rotation autour de Z, des inclinaisons jusqu’à
8°, un miroir X aléatoire, un zoom isotrope de 0,90 à 1,10 et une variation
d’intensité (gain de 0,70 à 1,40, décalage de ±0,12). Le zoom et la
rotation peuvent prélever du contexte autour du patch si le scan en contient.
À l’inférence, les patches se recouvrent de 50 % au pas nominal de 48 voxels
(7,2 mm). Leurs scores sont fusionnés sur une grille à 0,6 mm avant lissage
et recherche du maximum.
Quand elle est activée, la validation mesure l’erreur **en mm sur toute la
zone masquée autorisée** de la plante exclue (`--seed` contrôle le tirage).
Une seule plante de validation ne suffit pas à estimer la précision générale.

**Comparaison expérimentale SegFormer2D.** Le script
[benchmark_stake_segformer.py](tools/benchmark_stake_segformer.py) compare
une extrapolation droite à une correction locale confirmée sur deux coupes.
Depuis la racine du projet, dans un environnement avec PyTorch et
`transformers==4.51.3`, lancer
`python -m tools.benchmark_stake_segformer /chemin/vers/segformer-b0`.
Le dossier doit contenir le checkpoint
[SegFormer-B0 ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512)
(`config.json` et `model.safetensors`). Le script utilise les populations
enregistrées, réserve Specimen_02 et T377 entiers, et simule des reprises
de 2 à 40 mm depuis deux ellipses de référence. Le score compare aux
ellipses enregistrées dans la fenêtre XY de recherche ; ce n’est pas une
mesure directe des racines masquées. Aucun modèle ni projet n’est modifié.

**Entraîner le tuteur.** Dans **Modèle partagé…**, choisir **Train stake
SegFormer3D**. Le modèle apprend à segmenter la coupe centrale à partir d’un
bloc de **65 × 49 × 49** voxels rééchantillonné autour d’une ellipse. Il
utilise les quatre étages de l’encodeur BraTS local, une fusion 3D et un
raffinement XY. Les trois premières époques entraînent le décodeur seul ;
le quatrième étage de l’encodeur est ensuite dégelé avec un taux dix fois
plus faible. Le Dice de validation est mesuré sur des ellipses annotées de
plantes réservées, pas sur le volume entier. Par tuteur annoté, l'extraction
retient jusqu'à 64 coupes mesurées et 24 interpolées. L'entraînement dure
24 époques et tire avec remise de 32 à 512 patches par époque. Les
augmentations appliquent les mêmes rotations, miroirs, translations et
zooms XY au bloc et aux annotations. Le gamma, le contraste, la luminosité
et le bruit ne changent que l'image.

Dans le wizard **Stake**, SegFormer3D démarre automatiquement en l’absence
de masque enregistré, sinon seulement sur demande. Il raffine
les ancrages proposés par les gabarits et propose les contours sur la
trajectoire ; les contrôles et le suivi géométriques restent actifs. Dans
le wizard, le centre XY automatique est régularisé pour favoriser des
tronçons quasi rectilignes et limiter les variations de pente, à une
échelle de courbure de 150 mm. Cela ne change ni les rayons des ellipses,
ni les limites de la couverture, ni les ancrages posés avec **Slice OK**.
Le wizard indique combien de contours 3D ont été retenus. Si aucun modèle
3D n'a encore été entraîné, il indique que la proposition est géométrique.

Les exemples proviennent des TIFF bruts, pas des vues masquées. En cas
d'annulation ou d'erreur, le modèle actif reste inchangé.
Les TIFF ImageJ contigus sont lus en mémoire projetée, sans charger tout le
volume. Pour une coupe proche du bord, le contexte manquant est reflété pour
construire le gabarit ; seuls les pixels réellement observés servent de cibles
au classifieur et au calcul du Dice.
Le Dice annoncé mesure la segmentation sur des **patches centrés**, pas la
capacité à retrouver un tuteur dans un volume entier.

La localisation initiale utilise des gabarits 2D. Un diamètre seul ne suffit
pas à valider un matériau ; le type proposé reste modifiable, notamment pour
un diamètre ou un matériau absent des exemples.

**Premier entraînement partagé, depuis l’accueil :**

1. Ouvrir **Modèle partagé…**, puis **Ajouter ou relocaliser une population…**.
   Choisir le `population.json` de chaque population contributrice. Chaque population
   cochée doit contenir au moins un trajet validé et enregistré, assez long pour
   fournir des exemples. Tous les trajets verts sont candidats ; ni la case
   **Trajet vérifié** ni une revue anatomique ne sont requises. Le brouillon est exclu.
2. Cliquer sur **Train root tracking model**. La variante est définie
   dans le code, sans sélecteur dans cette fenêtre. L'entraînement actuel
   utilise des patches 64 × 64 et ajuste le second
   et dernier bloc Transformer de l’étage utilisé et une tête **67 → 64 → 16 → 1**
   (deux activations GELU). Le reste de l’encodeur reste gelé. Sur 100 époques,
   l’entraînement tire jusqu’à **512 stations par population et par époque**, sans
   remise, en priorité parmi les originales. Si elles sont moins de 512, les
   variantes en cache complètent le tirage dans la limite du disponible.
   À chaque passage, les patchs en cache et leurs cibles sont tournés ensemble
   de 0, 90, 180 ou 270° autour de la racine, avec un léger changement aléatoire
   de contraste et de luminosité. L’évaluation utilise les patchs originaux.
   Pour chaque station d’entraînement, il compare le centre annoté à quatre
   voisins tirés dans des directions aléatoires : un à 3, un à 4, un à 5 et
   un à 6, 8 ou 10 voxels modèle (17 µm chacun). Tous comptent autant.
   Une ancienne position explicitement corrigée, si elle est dans la grille
   de suivi, compte six fois plus qu’un voisin automatique. La validation garde
   les paires fixes, sans augmentation ni gradient. À chaque époque, le journal affiche
   la perte de validation et le pourcentage de comparaisons où le centre annoté
   bat un voisin, sur les mêmes stations (jusqu’à 64 par population). Environ 20 %
   des stations de chaque racine suffisamment longue sont réservées par tronçons
   contigus, répartis le long du trajet. Une station tampon de chaque côté et les
   variantes des tronçons réservés sont exclues de l’entraînement. Ce score ne mesure
   pas la généralisation à une nouvelle plante. Si les données sont insuffisantes,
   le journal le signale. Si le budget le permet, les 100 époques sont exécutées, puis le modèle sauvegardé
   est celui dont la perte de validation est la plus basse sur les stations
   suivies à chaque époque (la première en cas d’égalité). Sans validation,
   la dernière époque terminée est sauvegardée. L’époque retenue est indiquée dans le journal ;
   l’évaluation finale de ce modèle utilise toutes les stations réservées.
   Le premier passage de cette variante nécessite les TIFF : sa bibliothèque
   conserve trois patches **33 × 64 × 64** par station, en demi-précision et dans
   un cache distinct. Les anciens modèles restent utilisables. Le premier modèle
   64 × 64 n’a pas de score de référence calculé à partir de patches incompatibles.
   **Référence : encodeur gelé + tête linéaire** reste disponible (64 époques).
   Le journal horodaté affiche la population, la plante, l’extraction ou la
   réutilisation du cache, puis **Époque X / Y** et la perte ; le score sur les plantes réservées est calculé
   séparément à la fin. Le journal reste copiable après l’entraînement.
   Chaque lancement crée aussi un fichier léger `entrainements/<identifiant>.jsonl`
   dans la bibliothèque. Chaque ligne JSON horodatée décrit un événement : début
   (populations, architecture, budget et hyperparamètres), message, métriques par époque, sauvegarde
   ou fin (succès, budget, annulation ou erreur). Les métriques numériques non
   arrondies comprennent la perte d’entraînement, la perte et la fraction de
   comparaisons correctes en validation, ainsi que leur nombre ; une validation
   indisponible est représentée par `null`. Pour la variante linéaire, la perte
   est mesurée avant la mise à jour des poids ; pour la variante dégelée, la perte
   d’entraînement est accumulée avant la mise à jour et la validation après.
   Le champ `training_run` de la version enregistrée permet de retrouver son fichier ;
   celui-ci référence aussi la version ou le checkpoint de récupération et ses scores
   finaux. Les journaux sont conservés sans suppression automatique et ne contiennent
   ni patches ni poids. Ils sont lisibles pour une conversion future vers TensorBoard,
   mais ne sont pas eux-mêmes des fichiers d’événements TensorBoard.
   Les exemples sont tirés des acquisitions de la
   sélection, à poids total égal par population, sans plafond de racines par acquisition.
   Pour le bloc dégelé, les stations sont réparties sur
   toute la longueur 3D : environ une tous les 40 voxels (cible de 4 à 128,
   selon la longueur disponible), soit 125 positions proposées sur 5 000 voxels,
   avant filtrage et augmentations. Le cache dense est construit une fois depuis
   les TIFF par racine. Les populations hors ligne sont exclues du nouvel entraînement.
   La variante linéaire conserve ses 4 stations ordinaires par racine.
   Dans les deux cas, les corrections sont traitées en plus.
   Certaines stations sont aussi présentées sous une rotation autour de la tangente,
   avec un contraste de 90–110 % et un petit décalage d’intensité après normalisation.
   Le budget (30 minutes pour les patches 64 × 64, 10 pour la variante linéaire)
   est vérifié entre les opérations : un décodage TIFF ou
   un calcul déjà engagé peut déborder. Si le budget est atteint après au moins une
   époque terminée, le meilleur checkpoint suivi en validation est sauvegardé et
   devient actif ; sans validation, c’est celui de la dernière époque terminée.
   Pour la variante linéaire, c’est toujours la dernière époque terminée. L’évaluation
   finale n’est pas calculée en cas de dépassement. En cas d’annulation ou d’erreur,
   le checkpoint disponible est sauvegardé sans activation dans `recuperation/` de
   la bibliothèque ; l’erreur reste signalée. Avant la première époque terminée,
   aucun checkpoint n’est disponible. Les checkpoints restent en mémoire jusqu’à
   l’arrêt : une coupure brutale peut donc les perdre. Les acquisitions déjà mises en
   cache sont réutilisées lors d’une relance ; les époques ne reprennent pas.
3. Examiner le **classement correct** : sur une plante réservée si possible,
   c’est la fraction de comparaisons où le centre annoté bat un voisin, sans
   augmentation. Ce n’est pas une mesure de longueur suivie sans correction.
   Le dernier modèle terminé ou sauvegardé à la limite du budget devient automatiquement le modèle utilisé.
   Depuis la mosaïque, **Contribuer au modèle partagé…** rouvre le même gestionnaire.

Toute plante, ouverte seule ou depuis une population, utilise automatiquement le
dernier modèle partagé actif. Un suivi en cours garde sa version jusqu’à sa
prochaine relance. Sans modèle partagé, le suivi demande d’en entraîner un depuis
l’accueil. Les validations de trajets ne réentraînent pas les poids.
La bibliothèque est indépendante des populations :
`${XDG_DATA_HOME:-~/.local/share}/RiceRootAtlasAssistant/bibliotheque/` sous Linux
(surcharge : `RICE_ATLAS_LIBRARY`). Dans un clone partagé, un dossier `.rraa-library`
existant à la racine du dépôt remplace la bibliothèque personnelle, sauf si la
variable est définie. Ce dossier non versionné peut être un lien vers un NVMe
partagé. Un lien indisponible ne doit pas rediriger vers une bibliothèque personnelle.
Le panneau **Train shared models…** distingue la bibliothèque centrale, les éventuels
anciens exemples et le cache de chaque population inscrite (taille, disque, espace libre).
La mesure est actualisée
toutes les 15 secondes, sans lire les données des fichiers ; un avertissement
apparaît sous 10 % d’espace disponible. **Ouvrir le dossier de la bibliothèque** permet
de la sauvegarder entière : catalogue, exemples encodés, versions `.pt` et sélection
des contributions de chaque version. Pas de copie des TIFF.
Une population inscrite garde son identifiant dans `population.json` : la rouvrir
actualise son emplacement. Les exemples de suivi racinaire sont stockés sous
`training-cache/<plante>/<acquisition>/root-tracking/<racine>/` dans cette population.
Les noms incluent des empreintes, sans chemin absolu. Seules les racines enregistrées
au lancement et leurs empreintes courantes participent à l’extraction. Les anciennes
archives ne sont ni relues hors ligne ni supprimées automatiquement. Les TIFF compressés
utilisent un fichier temporaire sur ce même disque. L’affinage garde jusqu’à 1 024
patchs en RAM pendant la session. En installation collective Linux, le cache ne peut
pas être créé sur le système de fichiers de `/`. Un disque absent n’empêche pas
l’inférence avec les poids centraux. Les versions antérieures sont conservées dans la bibliothèque,
mais le suivi utilise toujours la dernière version terminée.

Dans **Train shared models…**, le bouton administrateur **Back up active models to SUNRICE_00**
enregistre les modèles actifs et leurs fichiers de configuration dans
`ProjDirAtlasAssistant/.model-snapshots/latest.zip` sur le disque SUNRICE_00 monté.
La sélection de populations est sans effet. L’archive contient un manifeste daté avec
les empreintes SHA-256 ; elle remplace la précédente après vérification. Les exemples,
les versions inactives et les journaux d’entraînement sont exclus. Cette action manuelle
ne modifie pas la sauvegarde complète `.model-backup/` et ne synchronise pas Muse.

À l’accueil, **Browse shared data…** inventorie en lecture seule les disques SUNRICE
déjà montés par le système sous `/srv/rice-atlas` (noms acceptés :
`SUNRICE_XX_2TB`, `SUNRICE_XX_4TB`, `SUNRICE_XX_20TB`, avec exactement deux
chiffres pour `XX` ; surcharge :
`RICE_ATLAS_DISK_ROOT`, dossier **parent** des points de montage).
**Refresh SUNRICE inventory** refait cette comparaison sans parcourir les images.
Un dossier brut à la racine n’est une campagne connue que si un dossier de même
nom existe dans `ProjDirAtlasAssistant`. Sans correspondance il est affiché comme
candidat, sans création automatique ; dans le sens inverse, le brut est indiqué
indisponible. Les populations sont listées d’après
`ProjDirAtlasAssistant/<campagne>/populations/<id>/population.json`.
La consultation ne monte pas de disque et ne modifie aucun manifeste. Si
`/srv/rice-atlas` est absent, RRAA regarde sous `/srv/rice-data`.
Pour inventorier un disque, sélectionner sa ligne puis **Add / update selected
disk…** (administrateur). Les campagnes apparaissent immédiatement ; le scan
lit les en-têtes en arrière-plan et publie l’index relatif de chaque campagne
sous `ProjDirAtlasAssistant`. Seul le disque courant est déplié au départ.
Cliquer sur une campagne ou un dossier affiche la mosaïque de tous les volumes
de cette branche, sous-dossiers inclus. Les flèches déplient l’arbre indépendamment
de la sélection. Double-cliquer sur une carte pour ouvrir le volume ; sa vignette
est calculée à la première ouverture et réutilisée ensuite sans relire le TIFF.
Le premier accès à un volume neuf crée son projet sous
la campagne, jamais à côté du TIFF.

Une population v2 copiée directement sous `ProjDirAtlasAssistant/<ancien nom>`
est comparée aux campagnes par chemins relatifs **et** dimensions des piles.
Une seule campagne doit correspondre à toute la population. Les sauvegardes
cachées ne sont pas candidates. **Attach existing population…** affiche les
correspondances avant validation ; fermer d’abord la population dans les autres
sessions. Les manifestes originaux sont sauvegardés dans `.before-disk-attachment-*`,
puis les chemins sont corrigés **sur place**, sans dupliquer les images ni les
annotations. Un disque disparu reste indiqué hors ligne pendant la session.

**Administrator actions…** à l’accueil donne accès à **Train shared models…**
et **Edit vocabulary…**. Le rôle dans l’application dépend du compte UNIX
effectif et du nom court de la machine. Dans une installation éditable, le
mainteneur peut créer `.rraa-admin.json` à la racine du clone, avec par exemple
`{"lab-pc": "alice"}` (nom court en minuscules). Ce fichier local est ignoré
par Git ; réserver son écriture et celle du clone au mainteneur. Sans fichier
valide, aucun rôle administrateur n’est accordé.
Les autres utilisateurs peuvent annoter et utiliser les
modèles existants ; les raccourcis d’entraînement de l’interface sont réservés
à l’administrateur. Ces contrôles ne remplacent pas les permissions UNIX.

Dans l’éditeur, **Review suggested terms…** lit à la demande les journaux
du projet ou de la campagne sélectionnée sous `ProjDirAtlasAssistant`. Les
propositions sont classées par nombre d’observations distinctes, avec un
exemple de contexte. Choisir un terme pour préparer une entrée ou un alias ;
seul **Save vocabulary** publie les modifications, sans modifier les notes.

**Alimenter le vocabulaire.** Depuis la racine du dépôt avec l’environnement
Python du projet, lancer `python -m rice_root_atlas_assistant.vocabulary_editor`.
Cet outil de maintenance n’ouvre ni image ni catalogue. **Add entry** ajoute
une ligne : terme anglais de référence (ou terme original si inconnu), type,
valeur `None` ou `Integer`, alias séparés par des points-virgules. Exemple :
`{n} leaves` / `Stage` / `Integer` / `{n} feuilles`. **Preview match** permet
de tester `5 FEUILLES` avant **Save vocabulary**. Seul le fichier source
[vocabulary.json](rice_root_atlas_assistant/vocabulary.json) est mis à jour ;
le relire dans Git, le committer puis le distribuer avec l’application.
Réserver l’écriture du dépôt de référence au mainteneur ; les utilisateurs
n’ont besoin que de la lecture du vocabulaire installé.

Dans une plante ouverte, **Log → Add observation…** enregistre le texte original,
la clé canonique si reconnue, le voxel XYZ (indices à partir de zéro) et la
caméra 3D (angles napari, centre et zoom ; `null` si aucune caméra 3D).
Une phrase non reconnue reste entière, sans traduction mot à mot. Chaque
validation produit un événement horodaté distinct sous `journal/` dans le
dossier du projet, pas à côté du TIFF ni dans le vocabulaire de référence.

La même page conserve la liste des populations inscrites dans le
catalogue d’entraînement partagé. Cliquer sur l’une de ces populations ouvre sa mosaïque ;
les populations hors ligne restent indiquées mais ne sont pas ouvrables.
**Open another project…** permet aussi de choisir un projet ailleurs : un fichier
de plante (`projet-racines.json`) ou de population (`population.json`).
Pour commencer une expérience, choisir **Créer une population…**, puis ajouter des TIFF
ou des projets plantes existants depuis la mosaïque. Un projet existant garde ses racines,
ses mesures et son brouillon : on ne réimporte pas le TIFF comme une plante vierge.
Les descripteurs (génotype, environnement, répétition, stade, protocole, champs libres)
appartiennent à la fiche de la plante dans cette expérience.

**Protocoles d’acquisition.** À la création depuis un dossier (y compris un
atlas Archi/HR), **Folder protocol** propose un protocole pour toutes les
plantes importées. Garder **Not specified (set later)** pour ne rien attribuer :
la fiche reste modifiable depuis **Descriptors…** dans la mosaïque.
Dans la colonne **Protocol**, double-cliquer pour
choisir un nom. Pour une plante étudiée avec les deux protocoles, choisir `TILLER-MAZE`.
Survoler la cellule pour lire la ou les fiches en anglais. À l’import d’un lot
homogène, **Apply value to entire column** évite de répéter la saisie.
Les libellés libres existants restent valides.

Le [catalogue des protocoles](rice_root_atlas_assistant/protocols.json) est la
source commune des fiches et du réglage initial des aperçus du xylème. Pour
ajouter un protocole, copier une entrée, lui donner un nom en majuscules,
rédiger `description` en anglais et renseigner `iodine` : `true` si de l’iode
est utilisé, `false` sinon, `null` si l’information manque. Au prochain
lancement, le nom sera proposé sans autre modification. Choisir `TILLER V2`
uniquement pour la variante dynamique en développement et préciser
`HOLLOW STATIC` ou `HOLLOW DYNAMIC` lorsque la variante est connue.

Les deux imports récursifs comptent les volumes TIFF importables d’après leurs en-têtes, sans lire
les pixels. **Review large import** apparaît dès qu’un dossier contient directement
au moins 100 volumes ou 100 sous-dossiers, ou si le total dépasse 1 000 volumes. Les
dossiers atteignant un seuil local sont précochés pour exclusion ; décocher pour
les conserver, ou cocher d’autres branches. Le tableau distingue les TIFF directs
du total de chaque branche. La sélection validée est inscrite dans le manifeste
de la nouvelle population (`import_excluded_folders`, chemins relatifs à la
racine des images). Les TIFF mono-coupe sont ignorés après lecture de l’en-tête ;
ils ne comptent pour aucun seuil de volumes et ne laissent aucune entrée dans le projet, même comme ignorés. Rien n’est
supprimé ni écrit dans les dossiers bruts.

Si les acquisitions sont déjà rangées dans des sous-dossiers, choisir **Créer une
population depuis un dossier…** et sélectionner leur dossier commun. Le scan parcourt
l’arborescence sans charger les volumes ; chaque pile TIFF 3D correspond à une plante
(les séries de fichiers 2D ne sont pas assemblées). Avant toute écriture, décocher
les images non pertinentes et ajuster les identifiants/descripteurs. Un projet plante
existant prime sur son TIFF ; deux projets pointant sur le même TIFF sont présentés
décochés. L’application propose un **nouveau dossier frère `Atlas/`** (nom modifiable)
pour `population.json`, les projets et leurs caches. Les TIFF du dossier sélectionné
restent en place et ne sont pas dupliqués. Ouvrir ensuite `Atlas/population.json`.
Pour déplacer l’expérience complète, garder les deux dossiers côte à côte.

Pour ranger une population créée par une ancienne version directement dans `Images/`,
fermer l’application, puis lancer depuis le dossier du code (avec le même environnement
Python que l’application) :

```bash
python -m rice_root_atlas_assistant.population_migrate /chemin/Images /chemin/Atlas
```

Le dossier de destination ne doit pas déjà exister. La commande déplace les dossiers
de projet référencés qui se trouvent directement dans `Images/`, avec leurs annotations,
caches et modèles, et met à jour les liens TIFF. Les dossiers d’acquisition restent
en place ; les anciens manifestes sont conservés dans `Atlas/.avant-migration/`.

Les propriétés de chaque projet importé conservent les tailles physiques connues
(`voxel_size_um`, axes `x`, `y`, `z`). Elles proviennent des métadonnées OME-TIFF
ou, à défaut, des résolutions TIFF pour X et Y et de l’espacement ImageJ pour Z,
avec conversion des unités en micromètres.
Si des axes manquent, RRAA cherche le XML X-Act de la reconstruction :
`<nom-du-TIFF-sans-extension>_unireconstruction.xml` à côté de la pile, ou dans
`Z_Metadata` du dossier ou de son parent. `unireconstruction.xml` à côté de la
pile est aussi reconnu si elle est le seul TIFF du dossier. RRAA utilise
`conebeam/volume/voxelSize` (volume reconstruit, millimètres par défaut) ;
une contradiction avec les axes déjà calibrés, un XML ambigu ou des axes
anisotropes non identifiables laissent la calibration du TIFF inchangée.
L’import ne réécrit pas les bruts. Pour produire une **copie** lisible dans
Fiji/ImageJ avec ses pixels et sa calibration XYZ (sans recopier les autres
métadonnées propriétaires), lancer dans l’environnement de RRAA :

```bash
python -m rice_root_atlas_assistant.imagej_export source.tif copie-calibree.tif
```

Choisir un nouveau chemin, de préférence hors des données brutes, avec assez
d’espace pour la pile non compressée. Un fichier existant n’est jamais remplacé.
Chaque vignette de la mosaïque affiche la taille de voxel X × Y × Z en µm de
l’image principale. Le survol et la fiche de la plante précisent aussi les
résolutions des acquisitions HR associées. Le tableau de sélection et
l’export CSV exposent également la calibration de l’image principale.
Une dimension sans calibration physique connue reste inconnue : Z n’est pas déduit de X.
À l'ouverture du projet, une calibration complète et isotrope (écart relatif
maximal de 0,1 %) initialise une seule fois la taille de voxel utilisée par le
suivi et le lissage. Les corrections manuelles ultérieures sont conservées.
Si les trois dimensions ne sont pas connues ou sont anisotropes, le journal
demande de vérifier le réglage : le suivi reste conçu pour des voxels isotropes.
En cas d'anisotropie, il faut rééchantillonner le volume : changer le seul
réglage « voxel isotrope » ne corrige pas la géométrie.
La calibration ne modifie pas le seuil anatomique.

**Dossier Images distinct, plusieurs acquisitions par plante.** Depuis l’accueil, choisir
**Créer un Atlas multi-acquisition (Archi + HR)…** et sélectionner `Images/`.
Le profil reconnaît `Images/<plante>/Archi`, `Junction_HR` et `Lowarea_HR`.
Il propose le dossier frère `Atlas/` et présente le regroupement avant toute écriture.
Les TIFF et XML restent dans `Images/`. Chaque carte ouvre Archi ; **Ouvrir une
acquisition HR…** ouvre un projet d’annotation distinct. Les compteurs de la carte
portent sur Archi. Pour déplacer l’expérience complète, prendre **Images/ et Atlas/**
ensemble ; Atlas/ seul sauvegarde les annotations mais ne contient pas les volumes.

**Pour copier, sauvegarder ou déplacer une population autonome, prendre son dossier entier.**
Les projets et leurs TIFF sont référencés par des chemins relatifs. Un TIFF déjà dans
la population n’a pas à être dupliqué. Les sources externes sont copiées, pas déplacées ;
une sauvegarde externe n’est pas transformée en dossier de travail. Si un TIFF a été
renommé, on peut le désigner de nouveau ; s’il est retrouvé hors de la population, il
est copié dans celle-ci. Une ancienne plante est lisible ; lors de son intégration au
format portable, l’ancien manifeste est conservé. Un format plus récent non reconnu
est refusé.

La mosaïque peut être filtrée et triée ; la synthèse CSV contient une ligne par plante,
même si un filtre est actif. Après la première ouverture d’une plante, sa carte affiche
une projection XZ conservée en cache. Si la projection est au moins deux fois plus
haute que large (ou inversement), la vignette montre un carré centré sur T0 s’il
est confirmé, sinon sur le milieu du volume. Près d’un bord, le carré est décalé
pour rester dans l’image. Parcourir la mosaïque ne charge pas les TIFF.
Ouvrir une carte charge une seule plante. **Back to data** sauvegarde et
affiche la mosaïque sans fermer les fenêtres de la plante. Choisir une autre carte
remplace la plante dans les fenêtres principale et 3D ; le déroulé de l’ancienne
plante est fermé. **Back to plant** referme la mosaïque, tandis que **Close plant
and return to data** ferme la plante et revient au catalogue. Si aucune
plante n’est ouverte, **Back to data** ramène directement au catalogue.
À la première ouverture,
la fenêtre 3D s’ouvre à droite de napari avec la même taille que sa fenêtre principale.
Ensuite, les positions et tailles des deux fenêtres sont enregistrées par projet à
la fermeture ou au changement de plante, puis restaurées à la réouverture. Si un
écran n'est plus disponible, la fenêtre est ramenée sur un écran accessible.
Le brouillon reste un brouillon ; la coupe, le cadrage et le déroulé
ouvert sont repris à la prochaine visite. Les retouches anatomiques non enregistrées
ne sont pas validées par ce bouton et sont signalées avant un changement de plante.
Pour indiquer une revue terminée, faire un **clic droit sur la racine** dans la liste
et cocher séparément *Trajet vérifié*, *Stèle vérifiée*, *Contour extérieur vérifié*
ou *Aérenchyme vérifié*. Pour repasser un trajet vérifié en mode non vérifié,
utiliser la commande du clic droit : après confirmation, les mesures et contours
anatomiques de cette racine sont supprimés et ses vérifications anatomiques
réinitialisées ; le trajet lui-même reste enregistré. Les modèles déjà entraînés
ne sont pas modifiés : actualiser le modèle partagé pour exclure la contribution.
La liste affiche les colonnes compactes **T** (tracé enregistré), **V** (trajet
vérifié), **S** (stèle), **C** (contour extérieur), **A** (aérenchyme) et **DL**
(racine utilisée pour entraîner le modèle partagé actif). « ? » signifie que la
provenance exacte n’est pas disponible pour ce modèle ancien ; les nouveaux modèles
dégelés enregistrent les racines effectivement échantillonnées.
Le nom par défaut est `R` : les racines sont nommées `Ra`, `Rb`, … puis `Raa`
par talle. Saisir un autre type le conserve pour les racines suivantes.
**Vérifier le trajet en coupes…** ouvre le déroulé du trajet en cours, également
accessible par double-clic en 3D ; deux coupes longitudinales perpendiculaires
permettent de choisir la section. Le trajet rose en 3D garde une opacité de 90 %.
À son extrémité distale, un contour carré de **0,5 × 0,5 mm** (trait de 2 px,
petite boule au centre) dans le plan du bord du volume signale une coupe,
même si le suivi n'a pas explicitement signalé le bord : il suffit que le trajet
finisse à **moins de 500 µm** d'une face, quelle que soit sa direction. Un cône de **0,8 mm**
de haut et **0,65 mm** de diamètre signale une pointe probable. Le marqueur passe du rose au vert à la
validation. Une perte de signal à l'intérieur du volume peut indiquer une pointe,
sans la prouver ; les autres arrêts restent indéterminés et sans marqueur.
Le type d'extrémité et le motif d'arrêt sont conservés par racine dans le projet
et l'export, sans attribuer automatiquement un niveau de maturité.
La zone des spécimens demande 50 % de hauteur en plus et réserve au moins
une rangée de vignettes entières. Chaque vignette porte un mini-tableau de trois lignes :
catégorie, état, date de dernière modification (**JJMM**, par exemple `0312` pour le 3 décembre).
Les six colonnes sont **Tut.** (tuteur), **T0**, **T.St.** (TillerStart : points
de transition par talle), **Jon.** (masque de jonction), **Rac.** (nombre de
trajets racinaires validés) et **Anato**. Le survol donne les libellés complets.
**Anato** affiche **X** en l’absence de mesures et de vérifications anatomiques,
**Gen** si l’anatomie est disponible mais la revue incomplète, et **Ver** si
stèle, contour et aérenchyme sont cochés pour toutes les racines validées.
**Gen** = généré, **Cor** = corrigé, **Man** = manuel, **X** = absent.
**DD** sous TillerStart signale qu’il n’existe que l’ancienne annotation globale en Z.
**?** indique un historique inconnu ; aucune date n’est déduite de celle du fichier.
La date de **Rac.** change à l’ajout ou à la suppression d’un trajet validé,
pas à la modification de sa géométrie ni à la création d’un brouillon.

Les compteurs de la mosaïque portent sur les
**racines**, pas les coupes, et une racine reconstruite n’est pas automatiquement
vérifiée. **Seuil anatomique de référence…** propose une valeur commune dans les
anciens projets sans calibration et sans seuil figé. Le seuil figé reste propre à chaque
acquisition ; modifier la référence ne recalcule aucune mesure. Aucune correction
en fonction du volume du voxel n’est appliquée.

## Annoter une acquisition

**Diagnostic d’un gel ou d’une notification OpenGL.** Commencer par les dernières
lignes du journal, même si la fenêtre ne répond plus :

```sh
tail -n 80 "${XDG_STATE_HOME:-$HOME/.local/state}/RiceRootAtlasAssistant/diagnostic.log"
```

Pour une erreur `glTexSubImage2D`, le journal conserve la première trace et
regroupe ses répétitions pour ne pas effacer l’action précédente. Le visuel
au moment du transfert n’est pas nécessairement celui qui a créé la texture.

Après une validation, chercher `Validation GL` : le journal distingue le changement
de couche, la synchronisation 3D, la sauvegarde et les tâches de fond. L’adresse
hexadécimale `marqueur=` permet de rapprocher une couche du message VisPy
`<Markers at 0x…>` dans la même session. La première trace est conservée et les
répétitions identiques sont résumées aux puissances de deux.
**Abandonner le trajet** efface le brouillon du projet, mais masque les deux
couches provisoires pour les réutiliser au prochain suivi, sans détruire leurs
marqueurs OpenGL pendant le rafraîchissement.
Chaque abandon ou validation porte un identifiant `GL#`. À la première erreur
de dessin, le journal rappelle la dernière transition, le délai écoulé et, si
l’adresse du visuel était connue au début de la transition, la fenêtre et la
couche concernées. Cette chronologie n’attribue pas à elle seule la cause.

Ce fichier local (100 000 octets maximum) contient les actions, les messages Qt,
VisPy et les notifications Napari avec la trace Python lorsqu’elle est disponible.
Les lignes les plus récentes sont en bas. Repérer la dernière action avant l’erreur ;
si le pilote se bloque sans émettre de message, elle peut être le seul indice.

Le panneau regroupe les commandes liées sur deux colonnes. Sur un petit écran,
utiliser la barre de défilement verticale du panneau pour atteindre le journal.

1. Ouvrir une pile TIFF en niveaux de gris (Z, Y, X ; voxels supposés isotropes).
   Choisir ou créer ensuite **un dossier projet**. Le TIFF reste à son emplacement : seul son chemin est enregistré. Autre possibilité : **Projet de test** ouvre directement le projet existant `~/Data/Tests/Test/`, avec ses annotations et sa sauvegarde automatique habituelle.
   Une fenêtre complémentaire s’ouvre au chargement :
   - Les coupes **XZ** et **YZ** montrent le voisinage du dernier clic en résolution originale (jusqu’à 161 × 161 voxels). Elles suivent aussi le curseur Z de la vue XY. Cliquer dans une coupe orthogonale déplace la croix cyan dans les autres vues **sans ajouter de point d’annotation**.
   - La **vue 3D** s’ouvre en mode **Atlas · palette VTK** (violet, mauve, ocre jaune, gris chaud, puis blanc). Le fond reste transparent jusqu’à 30/255 ; le **niveau du blanc** vaut 140 par défaut. L’augmenter évite de blanchir les tissus denses ; le ramener à 80 rétablit la plage d’intensités VTK d’origine, sans changer les teintes. Pour les TIFF autres que 8 bits, les valeurs sont relatives aux limites de contraste. Le curseur d’opacité agit sur la plante sans atténuer les chemins. Le menu conserve **Volume · ambre et violet**, **Surface éclairée** et **Projection maximale**. Glisser pour tourner et utiliser la molette pour zoomer. L’aperçu est réduit par moyenne locale centrée de 3 × 3 × 3 voxels puis affiché avec interpolation trilinéaire. Seul l’aperçu est filtré ; le suivi et les exports utilisent les données originales.
   - **Chargement 3D** : à l’ouverture et après un changement de masque, l’aperçu rapide ×6 s’affiche en premier. La version lissée ×3 le remplace automatiquement dès qu’elle est prête, sans recadrer la caméra. Décocher **Affiner automatiquement en arrière-plan** pour rester en aperçu rapide. Un affinage périmé est interrompu au prochain bloc et son résultat n’est pas affiché.
     Le premier affinage enregistre le volume ×3 dans `cache/volume-3d-x3.npz` dans le dossier projet. À la reprise, il est relu en arrière-plan sans recalcul si le TIFF, les masques actifs, leur prolongement et la version de l’algorithme correspondent. Changer la palette ou annoter une racine n’invalide pas le cache. Ce fichier unique peut être supprimé sans toucher aux annotations ; s’il manque ou est illisible, l’application le reconstruit au prochain affinage.
   - Le volume, les surfaces, les trajets et les repères 3D partagent les mêmes lumières côté observateur : reflet blanc légèrement au-dessus, vert discret à droite et rouge à gauche. Les trajets restent en superposition : ils ne reçoivent pas d’ombre portée de la plante. La projection maximale du volume reste non éclairée pour comparer les intensités.
   - **Atlas · surface et reflets** applique la palette Atlas à une surface éclairée selon le gradient local. Le seuil détermine la surface visible ; l’opacité de la plante reste réglable. Changer de palette ne recalcule pas l’aperçu. À la reprise, les masques sauvegardés sont restaurés avant le calcul ; sa durée (hors affichage OpenGL) est inscrite dans le journal de diagnostic.
   - **Navigation 3D** : glisser avec le bouton gauche pour tourner, rouler la molette pour zoomer, **maintenir la molette enfoncée et glisser** pour déplacer librement le cadrage. **Recentrer sur la talle** ramène la vue sur le repère jaune. Le déplacement du cadrage ne modifie pas les annotations.
   - En 3D, les trajets restent superposés à la plante : **rose** pour la proposition, **orange** pour les portions à vérifier, **vert** après validation. À la profondeur de la talle active, l’opacité vaut **0,5** ; elle tend progressivement vers **0,9** côté observateur et **0,1** derrière, indépendamment des autres trajets. Le repère sphérique de la talle masque les portions qui passent derrière lui. Une rotation actualise l’effet sans recalculer le volume.
   - Seul le **Cadre XY · cyan** (champ visible de la fenêtre principale) apparaît par défaut. La case indépendante **Cadres XZ et YZ** ajoute les deux fenêtres locales en violet et jaune. Leurs viseurs suivent le point courant sans recalculer le volume.
   - Cliquer sur un trajet en 3D ou sur sa ligne dans **Racines validées** le surligne en blanc et affiche son nom et sa longueur en pixels du TIFF d’origine. Cliquer sur une autre racine déplace le surlignage ; cliquer dans le vide ou ailleurs restaure ses couleurs. La profondeur et la rotation restent actives.
   - Cocher **Afficher les noms des racines** pour voir une étiquette par racine validée. Son trait part de la base mesurée, reste à Z constant et s’éloigne de sa propre talle en XY. Décocher pour masquer traits et étiquettes, sans changer les annotations.
   - Cocher **Invisibiliser les connexions vers la talle** pour masquer uniquement les raccords turquoise en 3D. Décocher pour les réafficher ; les trajets et leurs étiquettes ne changent pas.
   - Pour renommer une racine, faire **clic droit sur son étiquette 3D** ou **double-clic gauche sur son nom dans la liste**. Taper pour remplacer le nom sélectionné (sans le préfixe automatique de talle). **Entrée** enregistre ; **Échap** ou un clic ailleurs annule.
   - **Maj + clic gauche** dans la vue 3D ajoute un point « Cliquer ici » au voxel le plus lumineux du TIFF original traversé par le rayon, hors des masques actifs (prolongement 3D compris). À intensité égale, le voxel le plus proche de l’observateur est retenu. Les superpositions et l’aperçu réduit ne participent pas au choix. Les coupes XY, XZ et YZ suivent ce point sans lancer de suivi ; un clic dans le fond ne change rien.
   - **Suivi direct en 3D** : une fois T0 enregistré, sélectionner la talle, puis cliquer brièvement sur une racine hors des trajets déjà affichés. Le glisser reste réservé à la caméra. Le viseur apparaît pendant 5 secondes. Cliquer dessus pour rechercher le centre à ±1 mm en X, Y et Z puis ajuster l’orientation issue de T0 à ±10° sur chacun des deux axes. Vérifier le cylindre translucide de 2 mm avant de choisir une flèche.
   - **Flèches et correction** : après le premier départ, les commandes restent à droite du centre de la vue. L’autre flèche part du centre initial. Pour corriger une divergence, cliquer sur la racine au nouvel endroit puis choisir de nouveau la flèche du côté à corriger. Le raccord revient de 1 mm le long de ce côté avant le point le plus proche, sans dépasser le centre initial. Après les deux directions, la coche verte valide le trajet comme **Accept path**. Survoler les boutons pour lire leur rôle.
   - La fenêtre des coupes et de la 3D s’ouvre automatiquement sur le même écran que le panneau d’annotation, avant la première talle. Si elle est masquée, réduite ou fermée, **Projet → Afficher les coupes et la vue 3D** la rappelle au premier plan. Un **Maj + clic** réussi centre les coupes et la vue 3D sur le voxel choisi, sans changer le zoom.
2. Cliquer au centre d’une talle puis **Add a tiller**. Pour la première talle, Napari demande ensuite
   **trois points distincts dans du tissu aqueux homogène** (hors xylème), puis **trois dans le fond**
   (hors tissu). Cliquer dans une coupe 2D Napari ou une coupe du compagnon, à au moins deux voxels du bord.
   Chaque clic prend la médiane des **125 voxels du cube 5 × 5 × 5** dans le TIFF original. La médiane
   des trois mesures donne la référence de chaque milieu. Les deux valeurs, le seuil à mi-chemin et la
   première talle ne sont enregistrés qu’après les six clics valides. Pour un nouveau projet,
   les commandes de suivi et de masque du tuteur restent grisées jusque-là. Les talles
   suivantes ne demandent pas de nouvelle calibration ; un projet existant avec une
   talle déjà enregistrée reste utilisable.
3. Sélectionner la talle, puis cliquer une fois au centre de la racine. **Suivre vers le haut** démarre en Z croissant ; **Suivre vers le bas** démarre en Z décroissant. À sa première utilisation, le bouton opposé repart du clic initial, sans effacer le côté déjà suivi. Un côté déjà amorcé reprend à son extrémité. À l’arrêt automatique, la vue XY montre le dernier centre dans un cercle rose : cliquer le vrai centre sur cette coupe pour remplacer le dernier point et relancer ce côté sans refaire Maj + clic.
   **Interrompre**, à côté des deux boutons, met le suivi en pause sans effacer le brouillon. Cliquer de nouveau sur le même sens pour repartir de son extrémité.
   Au premier départ dans l’autre sens, le suivi relit le côté déjà tracé de son extrémité jusqu’au clic initial. Sa tangente, le vote de direction et, si activé, le réseau disposent donc d’un historique dès le premier pas. La branche existante n’est ni recopiée en miroir ni recalculée.
   Seul le segment restant jusqu’à la talle est présenté comme raccord estimé :
   il ne compte ni dans la longueur ni dans l’entraînement de la ligne centrale.
4. Utiliser **Vérifier le trajet en coupes…**, inspecter l’aperçu en coupe ou en 3D,
   saisir le nom puis **Valider le trajet**. Le lissage est automatique ; si ses
   contraintes sont assouplies, le bouton de validation indique **à vérifier** et
   son infobulle précise l’avertissement. Inspecter la courbure et les écarts orange.
   Pour corriger le trajet, utiliser le calque « Cliquer ici » :
   - **Couper le trajet à un point…** : cliquer sur le trajet provisoire dans
     la coupe XY ou dans la vue 3D, sans Maj. Le point cliqué, l’amorce et
     l’autre branche sont conservés ; la suite de la branche cliquée est retirée,
     même si Z change de sens. **Annuler la modif.** restaure le brouillon précédent.
   - **Recentrer et repartir** : dès qu’un trajet provisoire rose est visible, faire
     **Maj + clic gauche sur lui en 3D** (à 7 pixels écran près). Le suivi se met
     en pause sans rien couper ; la coupe XY se centre sur le point et l’entoure
     de rose. Un indicateur dans la fenêtre 3D distingue **Calcul en cours** et
     **Suivi en pause**. En pause, on peut refaire Maj + clic sur la ligne rose,
     déplacer le champ XY ou parcourir Z sans modifier le trajet. Le cercle suit
     la branche sélectionnée et disparaît si elle ne traverse pas la coupe.
     Cliquer le **vrai centre dans la coupe XY affichée** pour raccorder
     progressivement les points précédents, remplacer le centre et recalculer la
     suite. Le côté à refaire va de l’amorce vers l’extrémité sélectionnée
     (talle ou pointe), même si Z change de sens. Les corrections situées sur la
     portion remplacée sont retirées. « Annuler la modif. » restaure le trajet
     précédent. Hors du trajet rose, Maj + clic conserve le choix du voxel lumineux.
     Pour dépasser un arrêt, naviguer en Z au-delà de l’extrémité de la branche
     sélectionnée et cliquer son centre en XY : le trajet existant est conservé,
     un raccord est ajouté jusqu’au clic et le suivi neuronal repart de là. Ce
     geste ne s’applique pas aux coupes situées de l’autre côté de la branche.
     Vérifier le raccord : les sections sans contour sûr sont interpolées.
   - Pour une **mauvaise branche**, sélectionner le dernier bon centre avec
     **Maj + clic** en 3D, puis cliquer son vrai centre en XY : le suivi recalcule
     la suite de ce côté. L’autre côté est conservé.
   - Le raccord est échantillonné entre les deux repères, recentré là où le contour le permet, puis le suivi reprend automatiquement. Garder les clics proches si la racine tourne ; un raccord interpolé n’est pas une preuve de continuité anatomique.
   - **Recentrer le trajet** affine les centres dans les coupes perpendiculaires, sans déplacer les extrémités. **Annuler la modif.** restaure l’état précédent.
   - Quand le trajet convient, saisir un nom (`R2`, `lat-A_02`, `primaire`…) et valider. Le champ garde les lettres de `a` à `z` et de `A` à `Z`, les chiffres, `-` et `_`. Les autres caractères sont ignorés à la frappe comme au collage. La casse est conservée ; le préfixe de talle reste automatique.
5. Le **Décompte** affiche le total validé ; le déplier pour voir le nombre par talle et par type. Le trajet cyan en cours n'est pas compté.
   La liste **Racines validées** défile sur environ cinq lignes. Clic droit sur une racine → **Supprimer** → confirmer : son annotation est retirée du projet et des vues, et le décompte est actualisé. Les TIFF déjà exportés restent intacts. Les talles ne sont pas supprimables ici ; pour le trajet cyan utiliser **Abandonner**.
6. **Projet → Exporter les racines validées…** crée un nouveau dossier, sans écraser un export précédent : un TIFF redressé par racine et un JSON avec centres, rattachements, types, clics et chemins en voxels ZYX. Les doublons sont suffixés dans l'ordre de validation, par talle et par type : `T1_R12a`, `T1_R12b`.

## Reprendre le travail

**Masquer le tuteur (facultatif).** Cliquer sur **Repréciser le tuteur**. Sur une
coupe XY où son bord est distinct, placer six points, dans n’importe quel ordre,
légèrement à l’extérieur du bord. Aller ensuite sur une coupe XY éloignée où le
tuteur est encore visible et placer six autres points autour de son bord.
Vérifier les deux contours orange sur leurs coupes, puis **Valider les deux ellipses**.
Le masque relie les deux centres en ligne droite et interpole la forme des ellipses :
il ne cherche pas automatiquement le bord entre les deux coupes. Choisir des coupes
éloignées pour mieux déterminer l'inclinaison, et vérifier le résultat.
Dans toutes les coupes, le masque est aussi prolongé jusqu'aux extrémités du volume
selon cette direction, avec la forme de l'ellipse la plus proche.
Décocher **Masque du tuteur actif** réaffiche l’original dans les coupes et en 3D.
**Repréciser le tuteur** remplace le dernier tracé seulement après validation des deux ellipses.
Annuler la saisie conserve le tracé précédent.
En coupe XY, XZ et YZ, le masque remplace les voxels du tuteur par un bruit
gaussien en utilisant la moyenne et l’écart-type des trois cubes de fond mesurés
lors de la calibration. Les projets sans mesure de bruit gardent le remplissage
à zéro. En 3D, les voxels masqués sont mis à zéro pour rester transparents ;
le TIFF source et les calculs de suivi ne sont pas modifiés. En 3D uniquement,
**Prolonger le masque selon sa pente** extrapole par défaut la direction mesurée
aux extrémités, en conservant la forme de l'ellipse la plus proche. Ce prolongement
est une estimation : si le tuteur dévie, il peut cacher une racine. Le décocher
pour limiter la vue 3D à la zone entre les deux coupes ; les coupes restent prolongées.
Pour désactiver aussi le masque dans les coupes, décocher **Masque du tuteur actif**.
Les anciens masques issus du suivi automatique restent utilisables sans changement
dans les coupes.
La géométrie et l’état du masque sont sauvegardés dans le projet. Ni le TIFF source,
ni le suivi racinaire, ni les intensités exportées ne sont modifiés.

Le fichier `projet-racines.json` est mis à jour à chaque ajout de talle, proposition,
correction ou validation. Il conserve les racines validées **et le trajet en cours**,
mais pas l'historique d'annulation. La disposition des fenêtres est sauvegardée
à la fermeture du projet ; le cadrage est aussi conservé lors de la navigation
entre plantes. Les clics en attente
(y compris avant une correction) et la talle active sont aussi enregistrés automatiquement. Il n'est pas nécessaire
d'exporter les TIFF pour sauvegarder les annotations.

Au prochain lancement, choisir **Reprendre un projet** et sélectionner le dossier
contenant ce fichier. L'assistant restaure l'image, les talles, les trajets et le décompte.
Si le TIFF a été déplacé,
indiquer sa nouvelle position. Éviter d'ouvrir le même projet dans deux sessions en écriture.

## Ce que fait le prototype

Le vecteur talle → clic donne le sens initial. Si le voisinage contient une structure
allongée compatible, son axe affine cette direction. Le suivi avance ensuite de coupe
en coupe, en prédisant le prochain centre à partir d’une tangente lissée. L’axe de
progression change si le virage se confirme, et le seuil de contraste évolue
progressivement. Le redressement reprend le principe de Thomas : empiler
des coupes perpendiculaires à la ligne centrale, directement dans l'image d'origine.
Le plugin n'importe pas l'ancien widget.

Pour limiter les dérives, le classement des centres candidats favorise aussi le
centre d'un faisceau prédit à partir des 10, 20, 50 et 100 derniers points
disponibles. Le bonus démarre après 10 pas et s'applique au suivi géométrique
comme au suivi combiné. Sa largeur tient compte de la taille de voxel et du rayon
minimal réglés dans les options de lissage ; les directions anciennes pèsent
moins lorsqu'une courbure importante est plausible. C'est un **bonus souple**,
pas une limite d'angle : il ne garantit ni le rayon minimal pendant le suivi,
ni l'absence de dérive. Les réglages sont pris au lancement ou à la reprise
du suivi ; vérifier et corriger le trajet reste nécessaire.

La comparaison expérimentale des sections vers la pointe est désactivée, même
si elle avait été activée dans un ancien projet.

Pour les nouveaux trajets, la ligne affichée en 2D/3D est une spline cubique
contrôlée en unités physiques. Par défaut pour un nouveau projet : **voxel isotrope de 13 µm** si la
calibration TIFF est indisponible (avertissement à l’ouverture), **rayon de courbure ≥ 1 000 µm**,
**écart cible au trajet de 35 µm** hors aberrations
isolées. Le journal indique les points écartés du lissage (ils restent dans le
trajet brut). Les ancrages de correction sont protégés. Pour comparer un autre
réglage avant validation, ouvrir **Options de lissage et de recentrage** et modifier
une valeur : l’aperçu se recalcule automatiquement.
Pendant la progression, les mesures de contour dans le TIFF déjà calculées sont
réutilisées. Seules les nouvelles coupes et les quelques coupes dont la tangente
change à l’ancienne extrémité sont relues, par fenêtres d’au plus 256 points.
Ce découpage ne crée pas de raccords dans la spline.

Le logiciel cherche une seule spline continue dans le plus petit palier admissible :
écart cible, puis paliers de 5 µm jusqu’à 80 µm (une cible manuelle supérieure est
respectée). Dans ce palier, il préfère la courbe la plus proche des centres mesurés
sur les coupes normales au trajet. Il cherche le contour autour du point dans une
fenêtre de 31, puis 49 ou 73 pixels de côté si nécessaire. Une mesure ne décale
le centre local que de 4 pixels au maximum ; là où le contour est ambigu, il utilise le suivi
brut. En **orange** sur les coupes et en 3D : points où la spline dépasse l’écart
cible par rapport au brut. Vérifier qu’ils restent dans la racine avant de valider.
À la première ouverture après cette mise à jour, les projets existants adoptent
eux aussi le rayon de 1 000 µm et, si elle est complète et isotrope, la
calibration du TIFF. Les réglages restent modifiables ensuite. Les racines déjà
validées ne sont pas recalculées automatiquement.
Si aucune spline ne respecte les seuils, l’assistant sous-échantillonne les points
de contrôle et conserve une spline cubique continue passant par les ancres. Le
statut signale le mode souple ; en orange, vérifier aussi les rayons inférieurs à
la consigne. Un trajet sans longueur ne peut pas être validé. La ligne automatique
est rééchantillonnée tous les **1 voxel de distance
curviligne**, avec insertion des ancrages manuels et du dernier point.
Les deux extrémités sont conservées. Pour chaque racine validée, le projet et le
JSON d’export contiennent `raw_path` (avant lissage) et `path` (ligne utilisée pour
le redressement), en coordonnées ZYX de l’acquisition originale. Les trajets validés
peuvent servir de cibles de ligne centrale, pas de masques de segmentation complets.

### Apprentissage de la ligne centrale (expérimental)

Dans la vue 3D, le **raccord estimé** entre le départ cliqué et sa talle est
turquoise et deux fois plus fin que la ligne validée. Il suit les centres clairs
en remontant, puis rejoint la talle en ligne droite dès que le centre se perd,
se dédouble ou cesse de s’en rapprocher. Le champ `tiller_guess` de chaque
racine conserve ce chemin en ZYX, l’indice du dernier point suivi (`last_tracked`)
et le motif de bascule. Les anciens projets le calculent à la reprise. Ce raccord
n’entre ni dans la longueur mesurée, ni dans le déroulé, ni dans l’apprentissage.

**Valider le trajet** sauvegarde l’annotation sans réentraîner le modèle partagé.
Le trajet vert devient candidat au prochain entraînement partagé, même si
**Trajet vérifié** n’est pas coché ; les corrections manuelles sont une supervision plus forte.

**Avant validation : corriger dans la racine déroulée.** Double-cliquer sur le
trajet proposé en 3D. Après validation, le même double-clic ouvre le déroulé sans permettre de modifier le trajet.
La fenêtre d’anatomie prend à sa création la taille de la fenêtre principale Napari et reste redimensionnable.
Sur un écran de hauteur disponible ≤ 900 pixels logiques, les deux bandes longitudinales
sont masquées à l’ouverture pour laisser la place aux coupes. **Longitudinal views** les
rétablit. **−** et **+** règlent le zoom sans molette ; **Fit** recadre les vues.
Cela ne change ni les pixels mesurés ni le champ du réseau de suivi.
Le volet **Anatomie** est alors affiché par défaut : à gauche la coupe brute, à droite la même coupe avec la
limite externe de la racine en vert, le bord interne de l’anneau de sclérenchyme en jaune,
le contour central (stèle, avec l’endoderme si les deux ne se distinguent pas) en magenta
et les pixels sombres du cortex en bleu. Le curseur, Ctrl + molette et la bande
longitudinale pilotent les deux images et le cadre blanc en 3D. Décocher **Anatomie** pour replier le volet ;
l’inspection du volume déroulé en 3D le masque temporairement.
Dans la vue anatomique et pendant la confirmation de trajet, la molette zoome
et **Ctrl + molette** change de coupe. Glisser avec la molette enfoncée ou avec
**Espace + clic gauche** déplace le cadrage sans poser de point ni peindre.
Les coupes latérales XZ/YZ suivent les mêmes gestes.
En mode Anatomie, le zoom se fait autour du pointeur. Les trois cercles gardent
un trait fin à l’écran : le milieu du trait
indique le rayon utilisé pour la mesure, sans marge ajoutée au contour externe.
En mode **Naviguer**, saisir l’une des deux poignées opposées du cercle vert (racine) ou rose (stèle)
et la glisser jusqu’au bord voulu. L’autre poignée reste fixe : le centre, le rayon et la mesure se
mettent à jour ensemble. Les poignées se masquent quand on choisit un pinceau.
Le cercle jaune partage le centre du vert. Si la transition du cortex sombre vers
l’anneau clair est visible sur suffisamment de rayons, son rayon est indiqué comme
**detected** ; sinon il est **estimated** à 87 % du rayon externe (donc du périmètre,
pas de la surface). C’est une valeur de départ à valider sur coupes annotées.
Le champ **Inner sclerenchyma edge** permet de corriger ce pourcentage pour la coupe ;
la sauvegarde conserve le pourcentage et son origine. Les anciennes mesures restent
inchangées tant que la coupe n’est pas réenregistrée.
Les références fond et eau enregistrées avec la première talle sont communes à toutes les racines du
spécimen. Leur moyenne fixe le **seuil sombre** et guide le contour externe : le logiciel
cherche le passage sous ce seuil le long des rayons et revient à la détection par gradients si le passage
n’est pas assez net. Les cercles peuvent toujours être ajustés à la main.
Dans la stèle, **Detect Iodinated xylems** (orange) et **Detect cavitated xylems** (cyan)
pilotent deux aperçus indépendants. À l’ouverture, ils sont cochés uniquement si le champ
**Protocol** contient un protocole avec iode selon le catalogue (sans distinction
de casse) : `TILLER-MAZE` les active, `MAZE` seul ne les active pas.
Les deux nécessitent les références fond et eau ; **Masquer la prédiction** masque aussi ces aperçus.
La détection des cavitations affiche en cyan les amas d’au moins trois pixels sous le seuil fond–eau (vides présumés).
Pour l’iode présumé (orange), un premier filtre cherche des amas au-dessus de l’eau avec un écart au moins
égal au demi-contraste fond–eau. Si un amas est présent, le seuil final est à mi-chemin entre l’eau et le
maximum de ces amas. Cet aperçu ne contribue ni au ratio d’aérenchyme ni aux mesures enregistrées.
Le contraste d’affichage n’intervient pas. Dans les anciens projets sans ces repères, la calibration
manuelle du seuil reste disponible s’il n’a pas déjà été figé. Les seuils déjà figés et les anciennes
mesures ne sont pas modifiés automatiquement.
Vérifier les centres et rayons (pixels). Sur la coupe de droite, choisir le pinceau **lacune**, **tissu** ou
**illisible** et peindre avec le bouton gauche ; **Gommer** revient à la prédiction du seuil. **Masquer la
prédiction** permet d’annoter sans voir le masque automatique. La prédiction brute et les annotations sont
conservées séparément : les pixels non peints ne sont pas des annotations humaines. Une zone marquée illisible
dans le cortex laisse le ratio vide ; **Enregistrer comme illisible** conserve les retouches sans créer d’ancre.
Sur une coupe lisible, **Ancrer les contours et enregistrer** conserve la mesure et fait de ses deux centres
et rayons une référence. À l’ouverture, le logiciel parcourt la racine entière. Pour chaque rayon (stèle et
racine), il lisse la médiane glissante sur 101 coupes, sans faire voter les détections manquantes, puis limite
la variation automatique à **1 pixel de rayon pour 100 coupes**. **Voir le plus grand écart de rayon non vérifié**
amène à la coupe mesurable non annotée où la détection brute s’écarte le plus du profil ajusté.
Après chaque ancre, les rayons sont réajustés de part et d’autre pour revenir à la tendance dès que la pente
le permet, sans déplacer les autres ancres. Deux ancres incompatibles sont respectées : le tronçon est
interpolé et signalé. La correction des **centres**, elle, reste locale (cinq coupes de chaque côté).
Ces propositions ne valident pas les coupes voisines. Le ratio est recalculé sur leur propre image :
ni le pourcentage ni les coups de pinceau ne sont propagés.
Le pourcentage utilise le cortex entier (disque externe moins stèle). Les propositions ne sont pas enregistrées :
seule la validation explicite sauvegarde la géométrie, le seuil et les deux surfaces dans le projet.

**Export pour Fiji.** Dans la vue principale de la plante, **Export verified paths to Fiji…**
exporte uniquement les trajets cochés **Path checked**, dans l’ordre de la liste.
Le sélecteur propose le dossier du projet ; choisir un autre emplacement est possible.
Chaque export crée un nouveau sous-dossier sans écraser les précédents. Il contient
deux piles TIFF ImageJ non compressées et superposables : `unrolled.tif` (intensités)
et `anatomy.tif` (classes). Chaque racine occupe une tuile de 72 × 72 pixels,
les tuiles se succèdent le long de X. **Image › Show Info** indique leur ordre.
Z suit le trajet à pas physique constant, avec la pointe du trajet en première coupe
pour **HOLLOW STATIC**, le côté talle sinon. Les racines plus courtes sont complétées
par des zéros. Les pas X, Y, Z sont ceux du TIFF source ; en l’absence de calibration,
les distances restent en pixels, sans inventer de taille physique.

La carte est calculée pour **chaque trajet vérifié**, même sans anatomie sauvegardée.
Elle reprend les contours, seuils et retouches enregistrés là où ils existent et
utilise les propositions automatiques ailleurs ; ce n’est donc pas une carte entièrement
validée à la main. Sans seuil verrouillé, le logiciel demande un seuil pour cet export uniquement.
Si aucun contour n’a pu être détecté ni ancré sur toute une racine, son déroulé brut
est conservé mais sa carte reste à zéro plutôt que d’inventer des tissus.
La LUT **Fire** est réglée sur **0–5** : **0** fond, remplissage ou pixel illisible ;
**1** aérenchyme ; **2** contour central (stèle avec endoderme si non séparables) ;
**3** endoderme seul (réservé, non attribué sans contour distinct) ; **4** tissu de
l’anneau périphérique ; **5** autres tissus corticaux, dont les ponts. Les aperçus du
xylème ne changent pas ces classes.

Une coupe tronquée n’est pas mesurable. Une modification du trajet par recalcul de spline invalide les anciennes
mesures de ce trajet ; elles restent dans la sauvegarde automatique précédant le recalcul.
Dans la vue 3D de la plante, un carré blanc de 2 pixels délimite la coupe transversale affichée.
En mode Anatomie, les trois cercles anatomiques apparaissent dans ce même
plan, avec leurs centres et rayons actuels ; déplacer une poignée actualise aussi le contour en 3D.
Le cadre reste visible si on replie Anatomie :
il suit la section et son orientation le long de la racine, puis disparaît à la fermeture du déroulé. Cliquer sur la vue
longitudinale pour choisir une section, puis parcourir les coupes transversales
à la molette. Cliquer le vrai centre ou choisir **Confirmer le centre affiché** :
le point est reporté dans le TIFF et la courbe est ajustée localement sans déplacer
les autres ancres. En 2D, les centres vérifiés sont marqués par des disques verts
de 4 voxels de diamètre. Les images du déroulé restent fixes pendant l’édition ;
Après avoir placé ou confirmé **au moins deux centres sur des sections distinctes**
du déroulé courant, cliquer sur **Calculer le raffinement du déroulé**.
Le logiciel répartit les déplacements le long de la courbe d’origine en respectant
les ancres intermédiaires. L’effet de chaque centre s’atténue progressivement :
à 100 voxels ou plus le long du trajet de tout centre corrigé dans ce cycle, le
trajet reste exactement inchangé, même après lissage. Les coupes sont ensuite
rééchantillonnées dans le TIFF. Le raffinement ne recherche pas de centre plus
lumineux. Un nouveau cycle commence après chaque calcul.
**Undo**, juste sous le bouton de raffinement, annule en bloc les centres
confirmés pendant le cycle en cours et restaure le trajet tel qu’il était au
début du cycle. Les centres des cycles précédents sont conservés.
Le mode 3D du déroulé sert à l’inspection, pas au pointage. Les corrections
sont sauvegardées dans le brouillon et utilisées comme exemples vérifiés
uniquement lorsque la racine est validée.

**Corriger en 3D :** maintenir **Alt** et glisser un point du trajet proposé.
Le suivi se met en pause. Le déplacement conserve la profondeur du point dans
la vue ; vérifier le centre dans les coupes, ou tourner puis corriger dans un
autre plan. Au relâchement le voisinage est relissé, le centre devient une
ancre ; **Annuler la modif.** retire aussi son exemple du brouillon.

**Modèle utilisé :** premier étage de l’encodeur préentraîné [SegFormer3D
BraTS2017](https://github.com/OSUPCVLab/SegFormer3D), figé (208 416 paramètres),
et tête de classement entraînable (99 paramètres pour le modèle multi-échelle). Il ne s’agit pas d’un
B2/B3 complet. Trois patches 3D orientés selon la tangente donnent le contexte
arrière, courant et avant ; la sortie propose un centre ou s’abstient. Pour un
nouveau poste, installer la dépendance PyTorch optionnelle et fournir les poids
BraTS2017 via `RICE_SEGFORMER3D_WEIGHTS` ou le cache indiqué par
`neural_tracker.source_path()`. Le code vérifie leur empreinte avant le premier
apprentissage. Un checkpoint exporté contient déjà les poids utiles ; vérifier
les conditions des poids d’origine avant redistribution.

Au démarrage, le journal indique **Calcul SegFormer3D : GPU CUDA** ou **CPU**.
Si PyTorch dispose de CUDA et que le pilote répond, l’encodeur traite les blocs
sur le GPU pour l’apprentissage comme pour le suivi. Seuls les petits blocs
et les poids de l’encodeur y sont transférés, pas le TIFF entier. La tête de
classement, l’interpolation de la carte et les checkpoints restent sur CPU. Un échec
CUDA est journalisé et le calcul reprend sur CPU. Pour rester sur batterie,
préfixer la commande de lancement par `RICE_ATLAS_DEVICE=cpu`. Ce réglage est
indépendant de la carte utilisée par Napari pour le rendu OpenGL.

Avec un modèle partagé prêt, **Suivre vers le haut** et **Suivre vers le bas** combinent les votes de la géométrie et
du réseau sur les mêmes centres candidats, sans moyenner des coordonnées. Le
poids du réseau est de 70 %. La tête du réseau combine
les caractéristiques de l'encodeur avec trois caractéristiques d'intensité :
ce vote n'est donc pas exclusivement neuronal. Les contraintes géométriques
et les conditions d'arrêt restent actives.
À chaque lot, le journal affiche les temps cumulés de calcul pour la géométrie
et le classement, le réseau (avec son nombre d'évaluations) et leur total.
Le temps réseau comprend la préparation des blocs et l'inférence, y compris
les évaluations supplémentaires près d'une racine déjà validée. La géométrie
inclut le vote et les garde-fous ; le chargement du modèle, l'affichage et la
sauvegarde sont exclus. Les temps sont mesurés en durée réelle, par lot.
Pendant le suivi combiné, les vues suivent périodiquement le point recherché :
la coupe XY et la vue 3D sont recentrées sans changer leur zoom, et un cercle
rose temporaire marque la position en XY. Il disparaît à la pause ou à la fin.
Un vote absent ou uniforme ne bloque pas le suivi.
Le réseau est interrogé environ tous les cinq voxels ; entre deux évaluations
on projette les candidats dans la dernière carte de scores. À l’entraînement
comme en suivi, la direction est estimée sur les **10 derniers voxels de longueur
de trajet** (ou la partie déjà parcourue si elle est plus courte). Les deux axes
de la coupe sont transportés depuis le départ, sans choisir de nouveau un « haut »
à chaque pas. Le modèle partagé 64 × 64 utilise trois patches orientés
**33 × 64 × 64**, à un pas physique de **17 µm** selon la calibration du projet,
centrés à −85, 0 et +85 µm le long de la tangente. Chaque patch couvre donc
environ **1,09 × 1,09 mm en coupe** et **0,56 mm le long du trajet**. Les trois
patches se recouvrent : ils étendent le champ longitudinal à **0,73 mm**,
sans élargir le champ transversal. L’extraction filtre le TIFF
avant sous-échantillonnage si nécessaire. Le réseau classe toujours les mêmes
13 × 13 positions candidates, espacées d’un voxel du TIFF. Les anciens checkpoints
conservent leur prétraitement, avec trois cubes 33³ au pas natif et, selon la
variante, un cube de contexte séparé. La spline est rafraîchie et le brouillon
sauvegardé à chaque lot accepté. **Interrompre** conserve la partie déjà proposée.

En suivi géométrique **et** combiné, un vote indépendant recherche les parois
de diamètres 200–800 µm dans une coupe normale au trajet, pour les deux sens
de contraste. Il peut proposer un centre sombre ou traverser une fenêtre locale
homogène ; il s’abstient si les parois opposées n’appuient pas une position
distincte et respecte un cœur clair compact déjà bien centré. Sans cœur ni contour
probant, à un bord ou en cas de retour sur le trajet, le suivi s’arrête ;
inspecter puis corriger ou reprendre avec **Suivre vers le haut** ou **Suivre vers le bas**.
Le suivi en cours garde la même
version du modèle jusqu’à sa prochaine relance. Les anciens checkpoints locaux
ne sont ni modifiés ni réentraînés à l’ouverture.

**À la pointe**, le suivi automatique (géométrique ou combiné) s’arrête aussi si,
sur deux intervalles consécutifs de 4 voxels en 3D, il se dirige à moins de 45°
vers la talle, ou s’il longe à moins de 3 voxels la même ligne validée en avançant
le long de celle-ci dans un sens ou dans l’autre. Un croisement bref ne suffit
pas. Le journal précise le motif. Un vrai recourbement peut être franchi
avec un raccord manuel ; le prolongement automatique est ensuite protégé à nouveau.

Avant de choisir le prochain centre, le suivi écarte aussi un candidat qui
rejoint une ligne validée de direction voisine (à 3 voxels, ou en s’en rapprochant
à moins de 6). Il préfère alors le meilleur autre cœur visible de la coupe,
pas un point sur le flanc du même tube. Sans alternative, il s’arrête ; un
croisement transversal n’est pas exclu par la seule proximité.
En suivi combiné, deux racines accolées peuvent partager le même contour :
un pic de la carte neuronale peut alors proposer un centre sans maximum
géométrique, s’il se retrouve trois voxels plus loin dans la direction du
trajet (décalage transversal maximal de deux voxels) et hors de la zone exclue.

Un échec ou une annulation d’apprentissage ne modifie pas le dernier modèle
terminé ni les annotations. Relancer depuis **Modèle partagé…**.

**Limites :** racine claire sur fond plus sombre ; le suivi peut confondre deux racines
au contact, s'arrêter tôt ou manquer un virage serré. La largeur
exportée est fixe (32 × 32 voxels). Le volume est ouvert par projection mémoire
en lecture seule si le format TIFF le permet, sinon chargé en RAM ; aucune
validation multi-talles ni mesure de performance sur de gros scans.

**Test reproductible :** depuis ce dossier, utiliser le même Python avec
`-m unittest discover -s tests`. Le test sur image utilise le TIFF et les points
du dépôt voisin `napari-curviewer` si présents. Le premier repère simule une
talle pour donner le sens, le deuxième sert de clic ; les suivants servent
uniquement à mesurer l'écart. Ce volume ne contient pas de talle annotée.
