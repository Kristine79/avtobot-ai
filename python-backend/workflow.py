import threading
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


# ---------------------------------------------------------------------------
# Experimental hybrid orchestration (P1.0, opt-in via hybrid_config flags)
# ---------------------------------------------------------------------------

_HYBRID_GRAPH: Any = None
_HYBRID_GRAPH_LOCK = threading.Lock()


def build_hybrid_graph():
    """Compile the hybrid LangGraph orchestration.

    Flow: quality gate -> (CV analysis ∥ independent Vision LLM analysis) ->
    strategy G evidence fusion -> uncertainty/validation.
    ``demo`` mode only takes the SHA256 cache branch; ``cv_only`` skips the
    LLM node entirely. Existing legacy ``graph`` above is left untouched.
    """
    from hybrid_pipeline import (
        HybridPhotoState,
        hybrid_cv_node,
        hybrid_demo_node,
        hybrid_finalize_node,
        hybrid_fusion_node,
        hybrid_llm_node,
        hybrid_quality_gate_node,
        hybrid_request_new_photo_node,
        hybrid_route_after_quality,
    )

    builder = StateGraph(HybridPhotoState)
    builder.add_node("quality_gate", hybrid_quality_gate_node)
    builder.add_node("request_new_photo", hybrid_request_new_photo_node)
    builder.add_node("demo_evidence", hybrid_demo_node)
    builder.add_node("cv_analysis", hybrid_cv_node)
    builder.add_node("llm_analysis", hybrid_llm_node)
    builder.add_node("fusion", hybrid_fusion_node)
    builder.add_node("finalize", hybrid_finalize_node)

    builder.add_edge(START, "quality_gate")
    builder.add_conditional_edges("quality_gate", hybrid_route_after_quality)
    builder.add_edge("request_new_photo", END)
    builder.add_edge("demo_evidence", "fusion")
    builder.add_edge("cv_analysis", "fusion")
    builder.add_edge("llm_analysis", "fusion")
    builder.add_edge("fusion", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


def get_hybrid_graph():
    global _HYBRID_GRAPH
    if _HYBRID_GRAPH is None:
        with _HYBRID_GRAPH_LOCK:
            if _HYBRID_GRAPH is None:
                _HYBRID_GRAPH = build_hybrid_graph()
    return _HYBRID_GRAPH
