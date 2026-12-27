"""Load the optional server-side environment file."""
import os
from pathlib import Path


def load_service_env(env_path: Path | None = None, override: bool = False) -> int:
    path = env_path or Path(os.getenv(
        "FITSYNC_ENV_FILE",
        str(Path(__file__).resolve().parent / ".env"),
    ))
    if not path.exists() or not path.is_file():
        return 0

    loaded = 0
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and (
                (value[0] == '"' and value[-1] == '"')
                or (value[0] == "'" and value[-1] == "'")
            ):
                value = value[1:-1]
            if key and (override or not os.environ.get(key)):
                os.environ[key] = value
                loaded += 1
    except OSError:
        return loaded
    return loaded
