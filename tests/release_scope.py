"""Select the catalog contract from the tested package version, independently of its nodes."""
from pathlib import Path
import tomllib

with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as metadata:
    RELEASE_030 = tomllib.load(metadata)["project"]["version"] in {"0.3.0", "0.3.1"}

LTX_FACEID = {"SDMLXLTX2FaceID", "SDMLXLTX2FaceIDConditioning"}
QWEN_PROMPT = "SDMLXTextGenerateQwen21"

MOSS_SCHEDULER = "MOSSImageScheduler" if RELEASE_030 else "moss"
