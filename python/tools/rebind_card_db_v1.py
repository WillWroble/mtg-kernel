"""Rebinds a released fresh-lineage net-8 checkpoint (e.g. A48 from
huggingface.co/mtg-kernel/archon-1-pauper) to this build's card database.

``KERNEL_CARDDB_HASH`` covers each card's generated rules as well as the
registry, so a rules change alone makes every loader refuse an older
checkpoint, and ``card_wave_transfer_v1`` refuses a change that appends no
card. This rebinding applies only when the registry is byte-identical (its
SHA-256 and card count): it rewrites the card-database hash in the fresh
initialization manifest and the checkpoint's own and origin's copies of it
and of the manifest's hash. Every parameter and moment bit is kept, so the
loaded model state is the released one.

CLI:
  rebind --release DIR --card-db-hash HEX --out DIR
  (DIR: the release's ``weights`` folder, with ``init-generated-*`` and the
  checkpoint named by its SHA-256; writes ``initialization.json``,
  ``play-import.json`` and ``checkpoint.json`` under --out and prints the
  model source.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[2] / "data" / "cards_v1.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, data: bytes) -> dict:
    path.write_bytes(data)
    return {"path": str(path.resolve()), "sha256": sha256(data)}


def rebind(release: Path, card_db_hash: str, out: Path) -> dict:
    """The rebound model source (play_import, feature_transfer, checkpoint)."""
    [init] = release.glob("init-generated-*")
    [checkpoint] = [p for p in release.glob("*.json") if p.stem == sha256(p.read_bytes())]
    manifest = json.loads((init / "initialization.json").read_text(encoding="utf-8"))
    target = manifest["target"]
    if target["registry"]["sha256"] != sha256(REGISTRY.read_bytes()) or target["registry_card_count"] != len(
            json.loads(REGISTRY.read_text(encoding="utf-8"))["cards"]):
        raise SystemExit("the release's card registry differs from this build's: a card wave, not a rebinding")
    old = target["card_db_hash"]
    if old == card_db_hash:
        raise SystemExit("the release is already bound to this card database")
    out.mkdir(parents=True, exist_ok=True)
    target["card_db_hash"] = card_db_hash
    # The canonical forms the loaders accept: sorted compact manifest plus LF,
    # the checkpoint compact in its own key order.
    manifest_pin = write(out / "initialization.json",
                         (json.dumps(manifest, separators=(",", ":"), sort_keys=True) + "\n").encode())
    parameters = init / "parameters.f32le"
    play_import = write(out / "play-import.json", json.dumps({
        "schema": "mtg-kernel-fresh-initialization-source/v1", "initialization": manifest_pin,
        "parameters": {"path": str(parameters.resolve()), "sha256": sha256(parameters.read_bytes())}}).encode())
    state = json.loads(checkpoint.read_bytes())
    origin = state["source_import"]
    if state["card_db_hash"] != old or origin["destination_card_db_hash"] != old or (
            origin["initialization_manifest_sha256"] != sha256((init / "initialization.json").read_bytes())):
        raise SystemExit("the checkpoint is not bound to the release's initialization")
    state["card_db_hash"] = origin["destination_card_db_hash"] = card_db_hash
    origin["initialization_manifest_sha256"] = manifest_pin["sha256"]
    return {"play_import": play_import,
            "feature_transfer": {"expected_feature_contract_digest": state["feature_contract_digest"],
                                 "expected_feature_encoding_digest": state["feature_encoding_digest"]},
            "checkpoint": write(out / "checkpoint.json", json.dumps(state, separators=(",", ":")).encode())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("op", choices=["rebind"])
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--card-db-hash", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(rebind(args.release, args.card_db_hash, args.out), indent=1))


if __name__ == "__main__":
    main()
