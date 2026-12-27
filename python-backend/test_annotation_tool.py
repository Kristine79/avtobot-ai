import json
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import pytest

from multimodal_benchmark import FinalAnnotationsNotReadyError, load_annotations_for_split, validate_final_annotations


def _make_manifest(ids):
    return {"_meta": {"version": "test"}, "images": [{"image_id": i, "image_path": f"imgs/{i}.jpg"} for i in ids]}


def _make_state(ids, status="pending_manual_review"):
    return {
        "_meta": {"version": "p07.final_holdout.template.v1", "status": status},
        "images": {
            i: {
                "image_id": i,
                "annotation_status": "pending_manual_review",
                "damage_present": None,
                "visible_parts": [],
                "damages": [],
                "notes": "",
            }
            for i in ids
        },
    }


def _start_server(tmp_path, status="pending_manual_review"):
    # Import here so test collection does not depend on script path hacks.
    import importlib.util, sys
    script = Path(__file__).resolve().parent / "scripts" / "serve_annotation_tool.py"
    spec = importlib.util.spec_from_file_location("serve_annotation_tool_p073_test", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    ids = ["img_a", "img_b"]
    manifest_path = tmp_path / "manifest.json"
    state_path = tmp_path / "state.json"
    export_path = tmp_path / "export.json"
    manifest_path.write_text(json.dumps(_make_manifest(ids)), encoding="utf-8")
    state_path.write_text(json.dumps(_make_state(ids, status=status)), encoding="utf-8")
    server = mod.AnnotationServer(("127.0.0.1", 0), mod.AnnotationHandler, json.loads(manifest_path.read_text(encoding="utf-8")), state_path, export_path)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return mod, server, t, port, state_path, export_path


def _post_json(port, path, payload):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode("utf-8")
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, json.loads(data.decode("utf-8"))


def test_export_uses_temp_dir_and_does_not_touch_working_annotations(tmp_path):
    mod, server, t, port, state_path, export_path = _start_server(tmp_path)
    try:
        payload = _make_state(["img_a", "img_b"], status="manually_verified")
        payload["_meta"]["status"] = "manually_verified"
        # mark one as verified enough for export write trigger; server only checks meta.status
        status, data = _post_json(port, "/api/save", payload)
        assert status == 200
        assert data["ok"] is True
        # export written only to temp export path
        assert export_path.exists()
        saved = json.loads(export_path.read_text(encoding="utf-8"))
        assert saved["_meta"]["status"] == "manually_verified"
        # working annotations dir must not get a fake/real export from this test
        work_export = Path(__file__).resolve().parent / "eval_results_multimodal" / "annotations" / "final_holdout_annotations.json"
        # It must not exist (we moved fake one away). If it exists, that means test polluted workspace.
        assert not work_export.exists()
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)


def test_fake_test_payload_is_never_exported(tmp_path):
    mod, server, t, port, state_path, export_path = _start_server(tmp_path)
    try:
        payload = _make_state(["img_a", "img_b"], status="manually_verified")
        payload["_meta"]["status"] = "manually_verified"
        payload["_meta"]["fake_test"] = True
        payload["_meta"]["artifact_kind"] = "fake_test"
        status, data = _post_json(port, "/api/save", payload)
        assert status == 200
        assert data["ok"] is True
        assert state_path.exists()
        # Fake-marked payload must not be auto-exported as ground truth
        assert not export_path.exists()
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)


def test_validate_final_annotations_rejects_fake_test_artifact():
    payload = {
        "_meta": {
            "version": "p07.final_holdout.template.v1",
            "status": "manually_verified",
            "fake_test": True,
            "artifact_kind": "fake_test",
        },
        "images": {
            "img": {
                "image_id": "img",
                "annotation_status": "manually_verified",
                "damage_present": False,
                "visible_parts": [],
                "damages": [],
                "notes": "",
            }
        },
    }
    problems = validate_final_annotations(payload)
    assert "fake_test_artifact_not_allowed_as_ground_truth" in problems


def test_load_final_annotations_rejects_template_until_verified():
    # Existing project invariant: template is not manually verified, so final split must be blocked.
    with pytest.raises(FinalAnnotationsNotReadyError):
        load_annotations_for_split("final")
