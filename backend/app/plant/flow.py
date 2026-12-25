"""One photo through the gate, the preprocessing, the coverage check, the model and the open-set
threshold, in that order. The first step that stops it decides the reply."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PIL import Image

from ayurleaf.inference import PlantIdentifier
from backend.app.plant.gate import LeafGate
from backend.app.plant.preprocessing import COVERAGE_REASONS, Preprocessor
from backend.app.rag.suitability import BN_DIGITS

Status = Literal["identified", "unknown_plant", "close_photo", "not_leaf", "leaf_unclear",
                 "medical_image"]

#: Bangla worded by the researcher (2026-12-20); the English follows it. `{n}` is the number of
#: species the served model knows.
MESSAGES: dict[str, dict[str, str]] = {
    "close_photo": {
        "en": "This seems to be a photo of a whole plant or flower. Please send a clear close "
              "photo of one leaf on a white or single-colour background.",
        "bn": "এটি পুরো গাছ বা ফুলের ছবি বলে মনে হচ্ছে। অনুগ্রহ করে সাদা বা একরঙা পটভূমিতে একটি "
              "পাতার কাছ থেকে তোলা স্পষ্ট ছবি দিন।",
    },
    "not_leaf": {
        "en": "This does not seem to be a photo of a plant leaf. Please send a photo of one leaf.",
        "bn": "এটি গাছের পাতার ছবি বলে মনে হচ্ছে না। অনুগ্রহ করে একটি পাতার ছবি দিন।",
    },
    # the researcher's wording, 2026-12-21
    "medical_image": {
        "en": "This app only identifies plant leaves; it cannot read X-rays or medical images. "
              "For a medical problem, please see a doctor.",
        "bn": "এই অ্যাপ শুধু গাছের পাতা চিনতে পারে; এক্স-রে বা চিকিৎসার ছবি পড়তে পারে না। "
              "স্বাস্থ্য সমস্যার জন্য অনুগ্রহ করে ডাক্তার দেখান।",
    },
    "unknown_plant": {
        "en": "This plant does not seem to be one of the {n} medicinal plants the app knows.",
        "bn": "এই গাছটি অ্যাপের পরিচিত {n}টি ঔষধি গাছের মধ্যে নেই বলে মনে হচ্ছে।",
    },
    "leaf_unclear": {
        "en": "The leaf isn't clearly visible in the photo. Please send a clear close-up of one "
              "leaf on a white or single-colour background.",
        "bn": "পাতাটি ছবিতে ঠিকভাবে দেখা যাচ্ছে না। অনুগ্রহ করে সাদা বা একরঙা পটভূমিতে একটি পাতার কাছ "
              "থেকে তোলা স্পষ্ট ছবি দিন।",
    },
}


#: shown with every identification and on the form (the researcher's wording, 2026-12-21)
PHOTO_PRIVACY = {
    "en": "Your photo is used only to identify the plant and is never stored.",
    "bn": "আপনার ছবিটি শুধু গাছ চেনার জন্য ব্যবহার করা হয়; এটি কোথাও সংরক্ষণ করা হয় না।",
}


def message(status: str, lang: str, classes: int) -> str | None:
    """The user's text for a status; None for `identified`."""
    if status not in MESSAGES:
        return None
    n = str(classes).translate(BN_DIGITS) if lang == "bn" else str(classes)
    return MESSAGES[status][lang].format(n=n)


@dataclass(frozen=True)
class Outcome:
    """What happened to one photo. `prediction` is None if the model was not asked."""

    status: Status
    gate_scores: dict[str, float]
    prediction: dict | None = None


@dataclass
class PlantService:
    """The loaded parts of the identification path."""

    gate: LeafGate
    preprocessor: Preprocessor
    identifier: PlantIdentifier

    @property
    def classes(self) -> int:
        """Number of species the served model knows."""
        return len(self.identifier.class_names)

    def identify(self, image: Image.Image, top_k: int = 3) -> Outcome:
        """Run one photo (as opened, before any transform)."""
        gate = self.gate(image)
        if gate.decision != "leaf":
            status: Status = {"whole_plant": "close_photo", "medical": "medical_image",
                              "not_leaf": "not_leaf"}[gate.decision]
            return Outcome(status, gate.scores)
        prepared, info = self.preprocessor(image)
        if info.get("status") == "fallback" and info.get("reason") in COVERAGE_REASONS:
            return Outcome("leaf_unclear", gate.scores)
        prediction = self.identifier.predict(prepared, top_k)
        status = "identified" if prediction["known"] else "unknown_plant"
        return Outcome(status, gate.scores, prediction)
