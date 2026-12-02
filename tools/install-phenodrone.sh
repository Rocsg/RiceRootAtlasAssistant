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
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
python="$root/.venv/bin/python"
"$python" -m pip install --no-cache-dir -e '.[desktop]'
"$python" -m pip check
(cd / && "$python" -c 'from rice_root_atlas_assistant.__main__ import main')

apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$apps"
tmp=$(mktemp "$apps/.rice-root-atlas-assistant.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat > "$tmp" <<EOF
[Desktop Entry]
Type=Application
Name=Rice Root Atlas Assistant
Exec="$python" -m rice_root_atlas_assistant
Icon=applications-science
Terminal=false
Categories=Science;Biology;
EOF
chmod 644 "$tmp"
mv -fT "$tmp" "$apps/rice-root-atlas-assistant.desktop"
git config --local alias.maj '!git pull --ff-only && bash tools/install-phenodrone.sh'
echo "Prêt. Depuis le bureau xrice : Super → Rice Root Atlas Assistant → Ajouter aux favoris."
