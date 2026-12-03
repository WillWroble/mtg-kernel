"""rebind_card_db_v1: only the card-database hash and the manifest pin change, and only for this build's registry."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import rebind_card_db_v1 as rebind

OLD, NEW = "064a7c989255ab3c", "0777a48028de38d7"


def release(registry_sha: str) -> Path:
    root = Path(tempfile.mkdtemp())
    init = root / "init-generated-a"
    init.mkdir()
    cards = len(json.loads(rebind.REGISTRY.read_text(encoding="utf-8"))["cards"])
    manifest = {"target": {"card_db_hash": OLD, "registry": {"path": "E:/x", "sha256": registry_sha},
                           "registry_card_count": cards}, "lineage_id": "a"}
    manifest_bytes = (json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n").encode()
    (init / "initialization.json").write_bytes(manifest_bytes)
    (init / "parameters.f32le").write_bytes(b"\0" * 8)
    state = {"feature_contract_digest": "c", "feature_encoding_digest": "e", "card_db_hash": OLD,
             "source_import": {"initialization_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                               "destination_card_db_hash": OLD}, "parameters": [0.5, -1.25], "adam_step": 8800}
    data = json.dumps(state, separators=(",", ":")).encode()
    (root / f"{hashlib.sha256(data).hexdigest()}.json").write_bytes(data)
    return root


class RebindTests(unittest.TestCase):
    def test_rewrites_only_the_card_database_binding(self):
        source = rebind.rebind(release(rebind.sha256(rebind.REGISTRY.read_bytes())), NEW, Path(tempfile.mkdtemp()))
        play_import = json.loads(Path(source["play_import"]["path"]).read_bytes())
        manifest = Path(play_import["initialization"]["path"]).read_bytes()
        self.assertEqual(json.loads(manifest)["target"]["card_db_hash"], NEW)
        state = json.loads(Path(source["checkpoint"]["path"]).read_bytes())
        self.assertEqual(state["card_db_hash"], NEW)
        self.assertEqual(state["source_import"], {"initialization_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                                                  "destination_card_db_hash": NEW})
        self.assertEqual((state["parameters"], state["adam_step"]), ([0.5, -1.25], 8800))
        self.assertEqual(source["feature_transfer"], {"expected_feature_contract_digest": "c",
                                                      "expected_feature_encoding_digest": "e"})

    def test_another_registry_is_a_card_wave_not_a_rebinding(self):
        with self.assertRaises(SystemExit):
            rebind.rebind(release("0" * 64), NEW, Path(tempfile.mkdtemp()))


if __name__ == "__main__":
    unittest.main()
