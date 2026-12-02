#!/usr/bin/env bash
set -euo pipefail

if [[ $(id -un) != xrice ]]; then
    echo "Installation réservée au profil xrice. Ouvrir un terminal sous xrice." >&2
    exit 1
fi

root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
if [[ "$root" != "$HOME/.local/opt/RiceRootAtlasAssistant" ]]; then
    echo "Cloner le projet dans $HOME/.local/opt/RiceRootAtlasAssistant avant de continuer." >&2
    exit 1
fi
cd "$root"
python="$root/.venv/bin/python"
case "${1:-}" in
    --dock)
        if [[ ! -x "$python" || -z ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]]; then
            echo "Installer d’abord l’application et lancer --dock depuis un terminal du bureau xrice." >&2
            exit 1
        fi
        ;;
    '')
        if [[ ! -x "$python" ]]; then
            python3 -m venv .venv
        fi
        "$python" -m pip install --no-cache-dir -e '.[desktop]'
        "$python" -m pip check
        (cd / && "$python" -c 'from rice_root_atlas_assistant.__main__ import main')
        ;;
    *) echo "Usage : bash $0 [--dock]" >&2; exit 2 ;;
esac

apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$apps"
tmp=$(mktemp "$apps/.rice-root-atlas-assistant.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat > "$tmp" <<EOF
[Desktop Entry]
Type=Application
Name=Rice Root Atlas Assistant
Exec="$python" -m rice_root_atlas_assistant
Icon=$root/assets/rice-root-atlas.png
Terminal=false
Categories=Science;Biology;
EOF
chmod 644 "$tmp"
mv -fT "$tmp" "$apps/rice-root-atlas-assistant.desktop"
if [[ ${1:-} == --dock ]]; then
    /usr/bin/python3 - <<'PY'
from gi.repository import Gio
settings = Gio.Settings.new("org.gnome.shell")
key = "favorite-apps"
apps = settings.get_strv(key)
launcher = "rice-root-atlas-assistant.desktop"
if launcher not in apps:
    if not settings.set_strv(key, [*apps, launcher]):
        raise SystemExit("Impossible d’enregistrer le favori GNOME.")
    Gio.Settings.sync()
PY
    gnome-extensions enable ubuntu-dock@ubuntu.com
    gsettings set org.gnome.shell.extensions.dash-to-dock dock-fixed true
    echo "Lanceur épinglé ; affichage permanent du dock demandé pour xrice."
    exit 0
fi
git config --local alias.maj '!git pull --ff-only && bash tools/install-phenodrone.sh'
echo "Prêt. Depuis le bureau xrice : Super → Rice Root Atlas Assistant → Ajouter aux favoris."
