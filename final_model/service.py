import json

from pathlib import Path

from hybrid_inference import hybrid_verify
from safety_controller import (
    SafetyController,
    monitored_verify
)

BASE_DIR = Path(__file__).resolve().parent


class FactCheckService:

    def __init__(self, db_path):

        config = json.loads(
            (BASE_DIR / "safety_config.json")
            .read_text(encoding="utf-8")
        )

        self.controller = SafetyController(
            db_path,
            config
        )

    def verify(self, claim):

        return monitored_verify(
            claim,
            self.controller,
            inference_fn=hybrid_verify
        )

    def monitoring_status(self):

        return self.controller.get_status()