"""
Agricultural Disease Advisory Module
AI-Enabled Crop Disease Detection and Advisory System

How It Works (Simple English):
1. Loads the 15-class structured advisory knowledge base (backend/advisory.json)
   and validates that every class name matches saved_models/class_names.json 1-to-1.
2. Separates Prevention Measures (steps taken before infection) from Management &
   Treatment Recommendations (steps taken after symptoms appear), without inventing
   unsupported pesticide dosages or unsafe chemical prescriptions.
3. Attaches clear guidance on When to Consult an Agricultural Expert and a mandatory
   preliminary-prediction disclaimer to every single response.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import ADVISORY_PATH, CLASS_NAMES_PATH

PRELIMINARY_DISCLAIMER = (
    "Disclaimer: This AI image prediction and advisory are preliminary decision-support "
    "information only and do not replace professional laboratory or field diagnosis. "
    "Always confirm symptoms with a qualified agricultural expert before applying crop protection treatments."
)

REQUIRED_ADVISORY_FIELDS = (
    "class_name",
    "crop",
    "disease_name",
    "condition",
    "display_name",
    "is_healthy",
    "severity",
    "pathogen_type",
    "scientific_name",
    "short_description",
    "summary",
    "visible_symptoms",
    "visual_symptoms",
    "favorable_conditions",
    "prevention_measures",
    "preventive_measures",
    "management_recommendations",
    "immediate_actions",
    "organic_control",
    "chemical_control",
    "when_to_consult_expert",
    "disclaimer",
)


def load_advisory_database(advisory_path: Path = ADVISORY_PATH) -> Dict[str, Dict[str, Any]]:
    """Loads and validates all 15 disease/healthy advisories from JSON."""
    if not advisory_path.exists():
        raise FileNotFoundError(f"Advisory knowledge base not found: {advisory_path}")
    data = json.loads(advisory_path.read_text(encoding="utf-8"))
    for cname, entry in data.items():
        if entry.get("class_name") != cname:
            raise ValueError(f"Mismatched class_name key in advisory.json for '{cname}'.")
        for field in REQUIRED_ADVISORY_FIELDS:
            if field not in entry:
                raise ValueError(f"Missing required advisory field '{field}' for '{cname}'.")
    return data


def verify_advisory_class_alignment(
    advisories: Dict[str, Dict[str, Any]],
    expected_classes: Iterable[str],
) -> bool:
    """Verifies exact 1-to-1 key alignment between model class names and advisory entries."""
    expected_set = set(expected_classes)
    advisory_set = set(advisories.keys())
    if expected_set != advisory_set:
        missing = sorted(expected_set - advisory_set)
        extra = sorted(advisory_set - expected_set)
        raise ValueError(
            f"Advisory keys do not match model classes! Missing={missing}, Extra={extra}"
        )
    return True


class DiseaseAdvisoryEngine:
    """Provides safe, structured prevention, management, and expert-escalation advisories."""

    def __init__(self, advisory_path: Path = ADVISORY_PATH):
        self._advisory_path = advisory_path
        self._advisories: Dict[str, Dict[str, Any]] = load_advisory_database(advisory_path)

    @property
    def advisories(self) -> Dict[str, Dict[str, Any]]:
        return self._advisories

    def validate_against_classes(self, class_names: Iterable[str]) -> bool:
        return verify_advisory_class_alignment(self._advisories, class_names)

    def get_advisory(
        self,
        class_name: str,
        confidence_percent: Optional[float] = None,
        fallback_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Retrieves the structured advisory for a predicted class_name.
        If prediction confidence is below 80%, highlights extra caution to confirm visually.
        """
        if class_name in self._advisories:
            entry = dict(self._advisories[class_name])
        else:
            meta = fallback_meta or {}
            disease_label = meta.get("disease", class_name)
            entry = {
                "class_name": class_name,
                "crop": meta.get("crop", "Unknown"),
                "disease_name": disease_label,
                "condition": disease_label,
                "display_name": meta.get("display_name", class_name),
                "is_healthy": meta.get("is_healthy", "healthy" in class_name.lower()),
                "severity": meta.get("severity", "Unknown"),
                "pathogen_type": meta.get("pathogen", "Unknown"),
                "scientific_name": "N/A",
                "short_description": "Detailed advisory unavailable for this class.",
                "summary": "Detailed advisory unavailable for this class.",
                "visible_symptoms": [],
                "visual_symptoms": [],
                "favorable_conditions": [],
                "prevention_measures": ["Maintain clean spacing, crop rotation, and soil-level watering."],
                "preventive_measures": ["Maintain clean spacing, crop rotation, and soil-level watering."],
                "management_recommendations": ["Consult a local agricultural extension officer for field verification."],
                "immediate_actions": ["Consult a local agricultural extension officer for field verification."],
                "organic_control": [],
                "chemical_control": ["Do not apply chemicals without expert confirmation."],
                "when_to_consult_expert": ["Consult an agricultural specialist immediately because no curated profile matched this class."],
                "disclaimer": PRELIMINARY_DISCLAIMER,
            }

        if confidence_percent is not None and confidence_percent < 80.0:
            entry["confidence_note"] = (
                f"Model confidence is {confidence_percent:.1f}% (below 80%). Retake a well-lit, focused leaf photo "
                "or verify closely against the visible symptoms before taking action."
            )
        else:
            entry["confidence_note"] = None

        return entry


def main() -> None:
    """CLI self-check confirming 15-class alignment and required fields."""
    cls_data = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    class_names: List[str] = list(cls_data.get("class_names", []))
    engine = DiseaseAdvisoryEngine()
    engine.validate_against_classes(class_names)
    print(f"Verified {len(engine.advisories)}/15 advisories aligned with {CLASS_NAMES_PATH.name}.")
    for idx, cname in enumerate(class_names):
        adv = engine.get_advisory(cname)
        print(
            f"  {idx:2d}. {cname:45s} | crop={adv['crop']:11s} | prev={len(adv['prevention_measures'])} | mgmt={len(adv['management_recommendations'])} | expert={len(adv['when_to_consult_expert'])}"
        )


if __name__ == "__main__":
    main()
