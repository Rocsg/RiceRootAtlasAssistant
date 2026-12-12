"""Read-only inventory of OS-mounted SUNRICE disks. Never enumerate raw acquisitions."""
from dataclasses import dataclass
import os
from pathlib import Path, PureWindowsPath
import re
import stat


PROJECTS = "ProjDirAtlasAssistant"
DISK_NAME = re.compile(r"SUNRICE_[0-9]{2}_(?:2|4|20)TB")
SYSTEM_DIRS = {"lost+found", "$recycle.bin", "system volume information"}


def inventory_root():
    override = os.environ.get("RICE_ATLAS_DISK_ROOT")
    if override:
        return Path(override).expanduser()
    default = Path("/srv/rice-atlas")
    return default if default.is_dir() or not Path("/srv/rice-data").is_dir() else Path("/srv/rice-data")


def _names(path):
    with os.scandir(path) as entries:
        return {entry.name for entry in entries if entry.is_dir(follow_symlinks=False)
                and not entry.name.startswith(".") and entry.name.casefold() not in SYSTEM_DIRS}


def _relative(value):
    if (not value or "\\" in value or PureWindowsPath(value).drive
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"Invalid portable path: {value!r}")
    return Path(value)


@dataclass(frozen=True)
class CampaignRef:
    disk: str
    campaign: str

    def resolve(self, root, *, projects=False, relative=None):
        """Resolve an existing target; refuse symlinks, including in its ancestry."""
        if not DISK_NAME.fullmatch(self.disk) or "/" in self.campaign or self.campaign == PROJECTS:
            raise ValueError("Invalid disk or campaign name.")
        parts = [self.disk, *([PROJECTS] if projects else []), _relative(self.campaign)]
        if relative is not None:
            parts.extend(_relative(relative).parts)
        path = Path(root)
        for part in parts:
            path = path / part
            if stat.S_ISLNK(path.lstat().st_mode):
                raise ValueError(f"Symbolic link not allowed: {path}")
        return path


@dataclass(frozen=True)
class Campaign:
    ref: CampaignRef
    status: str
    populations: tuple[str, ...] = ()


@dataclass(frozen=True)
class Disk:
    name: str
    status: str
    campaigns: tuple[Campaign, ...] = ()
    issues: tuple[str, ...] = ()


def _project_dirs(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(mode):
        raise ValueError(f"Expected a directory (not a link): {path}")
    return _names(path)


def _populations(project):
    parent = project / "populations"
    for name in sorted(_project_dirs(parent) or ()):
        manifest = parent / name / "population.json"
        try:
            mode = manifest.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"Expected a regular population manifest: {manifest}")
        yield name


def _scan_disk(path):
    raw = _names(path) - {PROJECTS}
    projects = _project_dirs(path / PROJECTS)
    campaigns, issues = [], []
    for name in sorted(raw | (projects or set())):
        ref = CampaignRef(path.name, name)
        if name not in raw:
            campaigns.append(Campaign(ref, "raw folder unavailable"))
        elif not projects or name not in projects:
            campaigns.append(Campaign(ref, "candidate"))
        else:
            try:
                project = ref.resolve(path.parent, projects=True)
                campaigns.append(Campaign(ref, "known", tuple(_populations(project))))
            except (OSError, ValueError) as exc:
                campaigns.append(Campaign(ref, "inventory unavailable"))
                issues.append(str(exc))
    return Disk(path.name, "new disk" if projects is None else "inventoried",
                tuple(campaigns), tuple(issues))


def scan_disks(root, *, mounted=os.path.ismount):
    """Scan only disk roots and the agreed project layout, never create missing paths."""
    root = Path(root)
    disks = []
    for name in sorted(_names(root)):
        if DISK_NAME.fullmatch(name):
            path = root / name
            try:
                disk = _scan_disk(path) if mounted(path) else Disk(name, "offline")
            except (OSError, ValueError) as exc:
                disk = Disk(name, "inventory unavailable", issues=(str(exc),))
            disks.append(disk)
    return disks
