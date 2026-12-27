from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from detector import Detector, DetectorUnavailable, default_detector
from schemas import AssessmentResult, AssessmentStatus, Finding, ModelInfo, PhotoInfo


class AssessmentState(TypedDict, total=False):
    photo: PhotoInfo
    image_bytes: bytes
    warnings: list[str]
    steps: list[str]
    quality_ok: bool
    status: AssessmentStatus
    findings: list[Finding] | None
    model: ModelInfo | None
    parts: list[Any] | None
    damage_part_mappings: list[Any] | None


def quality_gate(state: AssessmentState) -> dict:
    photo = state["photo"]
    # A preliminary size gate only; not a blur or damage detector.
    ok = min(photo.width, photo.height) >= 480 and max(
        photo.width, photo.height
    ) >= 640
    return {
        "quality_ok": ok,
        "warnings": [] if ok else ["resolution_too_low"],
        "steps": ["quality_gate"],
        "findings": None,
        "model": None,
        "parts": None,
        "damage_part_mappings": None,
    }


def route_after_quality(state: AssessmentState) -> Literal["reject", "detect"]:
    return "detect" if state["quality_ok"] else "reject"


def request_new_photo(state: AssessmentState) -> dict:
    return {
        "status": "needs_new_photo",
        "steps": [*state["steps"], "request_new_photo"],
        "findings": None,
        "model": None,
        "parts": None,
        "damage_part_mappings": None,
    }


def make_detect_node(detector: Detector):
    def detect(state: AssessmentState) -> dict:
        try:
            result = detector.detect(state["photo"], state.get("image_bytes", b""))
        except DetectorUnavailable as exc:
            return {
                "status": "detector_unavailable",
                "warnings": [*state["warnings"], f"detector_error:{exc}"],
                "steps": [*state["steps"], "detect_error"],
                "findings": None,
                "model": None,
                "parts": None,
                "damage_part_mappings": None,
            }
        except Exception:
            # Never expose internal errors or fabricate findings.
            return {
                "status": "detector_unavailable",
                "warnings": [*state["warnings"], "detector_error"],
                "steps": [*state["steps"], "detect_error"],
                "findings": None,
                "model": None,
                "parts": None,
                "damage_part_mappings": None,
            }

        step = "detector_not_configured" if detector.name == "not_configured" else "detect"
        stages = result.stages if getattr(result, "stages", None) is not None else [step]
        return {
            "status": result.status,
            "warnings": [*state["warnings"], *result.warnings],
            "steps": [*state["steps"], *stages],
            "findings": result.findings,
            "model": result.model,
            "parts": getattr(result, "parts", None),
            "damage_part_mappings": getattr(result, "damage_part_mappings", None),
        }

    return detect


def build_graph(detector: Detector | None = None):
    active_detector = detector or default_detector()
    builder = StateGraph(AssessmentState)
    builder.add_node("quality_gate", quality_gate)
    builder.add_node("request_new_photo", request_new_photo)
    builder.add_node("detect", make_detect_node(active_detector))
    builder.add_edge(START, "quality_gate")
    builder.add_conditional_edges(
        "quality_gate",
        route_after_quality,
        {"reject": "request_new_photo", "detect": "detect"},
    )
    builder.add_edge("request_new_photo", END)
    builder.add_edge("detect", END)
    return builder.compile()


graph = build_graph()


def assess_photo(
    photo: PhotoInfo, image_bytes: bytes = b"", detector: Detector | None = None
) -> AssessmentResult:
    active_graph = graph if detector is None else build_graph(detector)
    state = active_graph.invoke({"photo": photo, "image_bytes": image_bytes})
    return AssessmentResult(
        status=state["status"],
        photo=state["photo"],
        warnings=state["warnings"],
        steps=state["steps"],
        findings=state.get("findings"),
        repair_cost=None,
        model=state.get("model"),
        parts=state.get("parts"),
        damage_part_mappings=state.get("damage_part_mappings"),
    )
