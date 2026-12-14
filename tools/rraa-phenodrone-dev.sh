#!/usr/bin/env bash
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
dev_root="$HOME/.local/opt/RiceRootAtlasAssistant-dev"
if [[ "$checkout" != "$dev_root" ]]; then
    printf 'DEV: checkout attendu dans %s\n' "$dev_root" >&2
    exit 1
fi

umask 077
runtime="$HOME/.local/state/rraa-dev"
export XDG_CONFIG_HOME="$runtime/config"
export XDG_DATA_HOME="$runtime/data"
export XDG_CACHE_HOME="$runtime/cache"
export XDG_STATE_HOME="$runtime/state"
export RICE_ATLAS_LIBRARY="$runtime/data/RiceRootAtlasAssistant/bibliotheque"
export RICE_ATLAS_INFERENCE_LIBRARY=/opt/rice-root-atlas-assistant/.rraa-library
export RICE_ATLAS_INSTANCE=dev
export PYTHONFAULTHANDLER=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
mkdir -p -- "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME" "$XDG_STATE_HOME" "$runtime/logs"
cd -- "$checkout"
python="$checkout/.venv/bin/python"

if [[ "${1:-}" == --check ]]; then
    exec "$python" -c 'from pathlib import Path; import napari, torch, rice_root_atlas_assistant as app; origin = Path(app.__file__).resolve(); assert origin.is_relative_to(Path.cwd()), origin; print(f"DEV: {origin} | napari {napari.__version__} | torch {torch.__version__}")'
fi

log=$(mktemp "$runtime/logs/launch-$(date +%Y%m%d-%H%M%S)-XXXXXX")
exec >>"$log" 2>&1
printf '%s DEV %s\n' "$(date -Is)" "$(git rev-parse --short HEAD)"
# VirtualGL's dlopen interposer needs an explicit path for cuDNN's sibling libraries.
cudnn_dir=$("$python" -c 'from importlib.metadata import distribution; print(distribution("nvidia-cudnn-cu12").locate_file("nvidia/cudnn/lib"))')
if [[ ! -r "$cudnn_dir/libcudnn_graph.so.9" ]]; then
    printf 'DEV: cuDNN graph library missing in %s\n' "$cudnn_dir" >&2
    exit 1
fi
export LD_LIBRARY_PATH="$cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec /opt/VirtualGL/bin/vglrun -d egl0 "$python" -m rice_root_atlas_assistant