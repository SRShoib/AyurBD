"""The answer's wording when code writes it, and a plain-text rendering of an answer.

`overview` and `explanation` say only what the records hold: how many preparations are shown and
which sources record each one. The rendering is used by the command line and for the safety
review's sample outputs.
"""

from __future__ import annotations

from backend.app.rag.models import DoseLine, Lang, RecordCard, RemedyAnswer, TextLine
from backend.app.rag.suitability import BN_DIGITS


def code_overview(condition: str, recommended: tuple[int, int], other: tuple[int, int],
                  lang: Lang) -> str:
    """One factual line about the preparations for `condition`; each pair is (shown, found)."""
    (bd, bd_all), (rest, rest_all) = recommended, other
    if lang == "bn":
        counts = (f"বাংলাদেশের সুপারিশ {bd_all}টির মধ্যে {bd}টি, কেবল তথ্যের জন্য {rest_all}টির মধ্যে "
                  f"{rest}টি").translate(BN_DIGITS)
        return (f"'{condition}'-এর জন্য তথ্যভান্ডারের প্রস্তুতি থেকে দেখানো হচ্ছে: {counts}। যেখানে মাত্রা "
                "দেখানো হয়েছে, সেখানে তার সূত্রের নাম আছে।")
    return (f"For {condition}, showing {bd} of {bd_all} preparations recommended for Bangladesh "
            f"and {rest} of {rest_all} listed for information only. Where a dose is shown, it "
            "names its source.")


def code_explanation(card: RecordCard, lang: Lang) -> str:
    """Which sources record the preparation (for any condition, so it says so)."""
    sources = ", ".join(card.listed_by)
    info = card.section == "other_source"
    if lang == "bn":
        return (f"প্রস্তুতিটি যেসব সূত্রে আছে (এই রোগের জন্যই এমন নয়): {sources}।"
                + (" কেবল তথ্যের জন্য, বাংলাদেশের সুপারিশ নয়।" if info else ""))
    return f"Formulation recorded in (not necessarily for this condition): {sources}." + (
        " For information only, not a Bangladesh recommendation." if info else "")


def _card(card: RecordCard, bangla: bool) -> list[str]:
    label = card.label_bn if bangla else card.label
    lines = [f"- {card.name} [{card.record_id}, {card.type}] - {label} (score {card.score}) "
             f"{' '.join(card.source_refs)}"]
    if rules := card.rules_bn if bangla else card.rules:
        lines.append(f"    {card.rules_heading_bn if bangla else card.rules_heading}:")
        lines += [f"      {r}" for r in rules]
    if card.explanation:
        lines.append(f"    {card.explanation}")
    return lines + _details(card.doses, card.anupana, card.contraindications, card.warnings)


def _details(doses: list[DoseLine], anupana: list[TextLine], contraindications: list[TextLine],
             warnings: list[str]) -> list[str]:
    lines = []
    for d in doses:
        lines.append(f"    dose {d.source_ref}: {d.dose_text or 'not shown'}")
        lines += [f"      note: {m}" for m in d.messages]
    for a in anupana:
        lines.append(f"    anupana {a.source_ref}: {a.text}")
        if a.note:
            lines.append(f"      note: {a.note}")
    lines += [f"    contraindication {c.source_ref}: {c.text}" for c in contraindications]
    lines += [f"    warning: {w}" for w in warnings]
    return lines


def render_text(answer: RemedyAnswer) -> str:
    """The whole answer as text; the disclaimer is always the last line."""
    bangla = answer.lang == "bn"
    lines: list[str] = []
    if answer.disease:
        lines.append(f"Condition: {answer.disease.name}")
    lines += answer.messages
    lines += [f"  ? {o.name}" + (f" / {o.name_bn}" if o.name_bn else "") + f" [{o.disease_id}]"
              for o in answer.options]
    if answer.overview:
        lines.append(answer.overview)
    if answer.recommended:
        lines.append(f"\nRecommended for Bangladesh ({len(answer.recommended)} of "
                     f"{answer.total_recommended}):")
        for card in answer.recommended:
            lines += _card(card, bangla)
    if answer.for_information:
        lines.append("\nIndian sources, for information only (not the Bangladesh recommendation):")
        for b in answer.for_information:
            lines.append(f"- {b.name} [{b.record_id}]")
            lines += _details(b.doses, b.anupana, b.contraindications, b.warnings)
    if answer.other:
        lines.append(f"\nOther sources, for information ({len(answer.other)} of "
                     f"{answer.total_other}):")
        for card in answer.other:
            lines += _card(card, bangla)
    if answer.traditional:
        lines.append("\nTraditional use in Bangladesh (folk use, not a classical formulation):")
        for t in answer.traditional:
            name = f"{t.scientific_name}" + (f" / {t.name_bn}" if t.name_bn else "")
            lines.append(f"- {name}: {', '.join(t.ailments)} ({t.source_ref})")
    lines.append("")
    lines.append(answer.disclaimer)
    return "\n".join(lines)
