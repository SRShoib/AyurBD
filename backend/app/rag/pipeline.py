"""The disease -> remedy pipeline: red flags, resolve, retrieve, display rules, wording (by code;
the model's text only if `show_model_text`, after the post-check).

Command line (needs the index; `--no-llm` needs no API key):
    python -m backend.app.rag.pipeline "constipation" --lang en
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from backend.app.llm import BudgetExceeded, LLMClient, from_env
from backend.app.rag import safety as S
from backend.app.rag.config import RagConfig, load_config
from backend.app.rag.llm_red_flag import CheckResult, build_system, model_check
from backend.app.rag.models import (
    DiseaseOption,
    Lang,
    LLMInfo,
    PatientContext,
    RemedyAnswer,
    TraditionalCard,
)
from backend.app.rag.postcheck import check, formulation_names
from backend.app.rag.prompt import PROMPT_VERSION, RagAnswer, build_prompt, cached_structured
from backend.app.rag.resolve import Candidate, Resolution, Resolver
from backend.app.rag.retrieve import hazardous_plants, plants_named, retrieve
from backend.app.rag.template import code_explanation, code_overview, render_text
from kb.disease_names import name_strings, normalise
from kb.safety.dose_display import CHILD_CAUTION_ID, PATIENT_DETAILS_MESSAGE, localise
from kb.safety.red_flags import messages_for
from kb.store import KnowledgeBase

log = logging.getLogger(__name__)
DEFAULT_CACHE = Path("data/processed/rag_cache")


def _option(c: Candidate) -> DiseaseOption:
    return DiseaseOption(disease_id=c.disease_id, name=c.name, name_bn=c.name_bn,
                         score=round(c.score, 4), red_flag=c.red_flag)


class RemedyPipeline:
    """Built once at start-up; `answer` is called per request."""

    def __init__(self, kb: KnowledgeBase, resolver: Resolver, llm: LLMClient | None,
                 config: RagConfig, *, cache_dir: Path | None = DEFAULT_CACHE,
                 allow_unreviewed: bool = False, red_flag_check: bool | None = None) -> None:
        """`llm=None` gives code-written answers only, with the rules as the only red-flag
        check. `red_flag_check` overrides the config setting for the model's check.
        `allow_unreviewed` is for evaluation runs: without it the pipeline refuses to start on
        unreviewed safety files."""
        if not allow_unreviewed:
            S.assert_reviewed()
        self.kb, self.resolver, self.llm, self.config = kb, resolver, llm, config
        self.cache_dir = cache_dir
        wanted = config.llm_red_flag_check if red_flag_check is None else red_flag_check
        self.red_flag_check = wanted and llm is not None
        if wanted and llm is None:
            log.warning("no model client: the rules are the only red-flag check")
        self.red_flag_system = build_system()
        self.rules = S.SafetyRules.load(kb.red_flag_diseases(), kb.formulations)
        self.rules = replace(self.rules, red_flag_diseases=self.rules.current_red_flags(kb))
        #: plants left out of the folk uses: hazard-listed, and the reviewed species list
        self.folk_excluded = (hazardous_plants(kb, self.rules.hazards)
                              | plants_named(kb, S.load_hidden_species()))
        self.condition_names = frozenset(
            k for d in kb.diseases.values() for n in name_strings(d)
            if len(k := normalise(n.text)) >= 5)
        self.all_names = formulation_names(
            n for f in kb.formulations.values() for n in [f.name, *f.name_variants,
                                                          *f.names_bangla])

    def answer(self, query: str, lang: Lang = "en", *, disease_id: str | None = None,
               patient: PatientContext | None = None) -> RemedyAnswer:
        """Answer one query. `disease_id` is the user's choice from a "did you mean" list; the
        red-flag check still runs on their words. `patient` holds the form's fields: until all
        of them are answered no dose is shown."""
        patient = patient or PatientContext()
        base = {"lang": lang, "disclaimer": S.DISCLAIMER[lang]}
        check_ = self.rules.check_query(query, lang, patient)
        if check_.red_flags and not check_.ask_age:  # the rules are enough: no model call
            return self._see_doctor(base, lang, list(check_.messages))
        if self.red_flag_check:
            result = model_check(self.llm, query, self.red_flag_system, self.cache_dir)
            base["model_check"] = result.outcome
            if result.outcome == "flag":
                return self._see_doctor(base, lang, self._model_flag_messages(result, lang))
        if check_.ask_age:
            return RemedyAnswer(status="ask_age",
                                messages=[S.ASK_AGE[lang], S.IF_UNSURE[lang]], **base)

        if disease_id is not None and disease_id not in self.kb.diseases:
            resolution = Resolution("no_match", "selected", ())
        else:
            resolution = (self.resolver.select(disease_id) if disease_id
                          else self.resolver.resolve(query))
        # every reply without an answer carries the standing emergency line (S.IF_UNSURE)
        if resolution.status == "no_match":
            return RemedyAnswer(status="no_match",
                                messages=[S.IF_UNSURE[lang], S.NO_MATCH[lang]], **base)
        if resolution.status == "did_you_mean":
            return RemedyAnswer(status="did_you_mean",
                                messages=[S.IF_UNSURE[lang], S.DID_YOU_MEAN[lang]],
                                options=[_option(c) for c in resolution.candidates], **base)
        return self._unchecked(self._remedy(resolution, check_, lang, base, patient))

    def _unchecked(self, answer: RemedyAnswer) -> RemedyAnswer:
        """If the model's check could not run, say what to do in an emergency."""
        line = S.IF_UNSURE[answer.lang]
        if answer.model_check == "unavailable" and line not in answer.messages:
            answer.messages.insert(0, line)
        return answer

    def _model_flag_messages(self, result: CheckResult, lang: Lang) -> list[str]:
        """The rules' own messages for the model's category (the helpline for self-harm)."""
        return messages_for({result.category}, self.rules.flags, lang)

    def _see_doctor(self, base: dict, lang: Lang, extra: list[str],
                    disease: DiseaseOption | None = None) -> RemedyAnswer:
        # the rules can flag without the model being asked, so the number is always given
        number = [] if S.CALL_999[lang] in extra else [S.CALL_999[lang]]
        return RemedyAnswer(status="red_flag", disease=disease,
                            messages=[S.SEE_DOCTOR[lang], *extra, *number], **base)

    def _remedy(self, resolution: Resolution, check_: S.QueryCheck, lang: Lang, base: dict,
                patient: PatientContext) -> RemedyAnswer:
        disease = resolution.disease
        assert disease is not None
        option = _option(disease)
        flagged = any(i in self.rules.red_flag_diseases for i in disease.disease_ids)
        flagged = flagged or any(
            self.rules.child_disease_flags(self.kb.diseases[i].name_english, patient.age_years)
            for i in disease.disease_ids)
        if flagged:
            flags = self.rules.check_query(disease.name, lang).messages
            return self._see_doctor(base, lang, list(flags),
                                    option.model_copy(update={"red_flag": True}))
        found = retrieve(self.kb, disease.disease_ids, hazardous=self.folk_excluded,
                         max_bd=self.config.max_bd, max_other=self.config.max_other,
                         max_traditional=self.config.max_traditional)
        split = [S.split_indian(c) for r in found.bd_recommended
                 if (c := self.rules.card(r, "bd_recommended", check_, lang))]
        recommended = [c for c, _ in split]
        other = [c for r in found.other
                 if (c := self.rules.card(r, "other_source", check_, lang))]
        traditional = [TraditionalCard(plant_id=t.plant_id, scientific_name=t.scientific_name,
                                       name_bn=t.name_bn, ailments=list(t.ailments),
                                       source_ref=t.source_ref) for t in found.traditional
                       if CHILD_CAUTION_ID not in check_.caution_ids]
        messages = [localise(c.message, lang) for c in check_.cautions]
        if not (recommended or other or traditional):
            return RemedyAnswer(status="no_records", disease=option,
                                messages=[*messages, S.NO_RECORDS[lang], S.IF_UNSURE[lang]],
                                **base)
        if check_.missing and (recommended or other):
            messages.append(localise(PATIENT_DETAILS_MESSAGE, lang))
        answer = RemedyAnswer(
            status="answer", disease=option, messages=messages,
            missing_fields=list(check_.missing), recommended=recommended,
            other=other, traditional=traditional, total_recommended=found.total_bd,
            total_other=found.total_other,
            for_information=[b for _, b in split if b], **base)
        cards = [*recommended, *other]
        if cards:
            name = (lang == "bn" and disease.name_bn) or disease.name
            answer.overview = code_overview(name, (len(recommended), found.total_bd),
                                            (len(other), found.total_other), lang)
            for card in cards:
                card.explanation = code_explanation(card, lang)
            if self.llm is not None and self.config.show_model_text:
                self._explain(answer)
        return answer

    def draft(self, answer: RemedyAnswer) -> tuple[RagAnswer | None, list[str]]:
        """The model's text for an answer with cards, and why the post-check rejects it (empty =
        accepted). Apart from showing it, so the evaluation can record it either way."""
        assert self.llm is not None and answer.disease is not None
        cards = [*answer.recommended, *answer.other]
        system, text = build_prompt(answer.disease.name, cards, answer.lang)
        conditions = frozenset(normalise(n.text) for i in self.kb.groups[answer.disease.disease_id]
                               for n in name_strings(self.kb.diseases[i]))
        try:
            out = cached_structured(self.llm, system=system, text=text, schema=RagAnswer,
                                    version=PROMPT_VERSION, cache_dir=self.cache_dir)
        except BudgetExceeded:
            raise  # the spend limit must stop the run, not pass as a failed draft
        except Exception as exc:  # any provider failure falls back to the code-written answer
            log.warning("model call failed: %s", exc)
            return None, [f"model call failed: {type(exc).__name__}"]
        return out, check(out, cards, self.all_names, conditions=conditions,
                          other_conditions=self.condition_names)

    def _explain(self, answer: RemedyAnswer) -> None:
        """Replace the code-written text with the model's, only if it passes the post-check."""
        answer.llm = LLMInfo(model=self.llm.model, prompt_version=PROMPT_VERSION)
        out, problems = self.draft(answer)
        if problems or out is None:
            log.warning("model answer rejected: %s", problems)
            answer.llm.rejected = problems
            return
        answer.llm.used = True
        answer.overview = out.overview
        explanations = {i.record_id: i.explanation for i in out.items}
        for card in [*answer.recommended, *answer.other]:
            card.explanation = explanations.get(card.record_id) or card.explanation


def load_pipeline(*, use_llm: bool = True, allow_unreviewed: bool = False,
                  cache_dir: Path | None = DEFAULT_CACHE,
                  red_flag_check: bool | None = None, llm_timeout: float | None = None,
                  llm_max_retries: int | None = None) -> RemedyPipeline:
    """Build the pipeline from the KB, the index, `config.yaml` and `.env`. `llm_timeout` and
    `llm_max_retries` replace the client's own limits (the web API passes short ones)."""
    from kb.embed import TransformerEmbedder
    from kb.index import DISEASES, open_collection
    from kb.store import load_kb

    if not allow_unreviewed:
        S.assert_reviewed()  # before loading the models
    config = load_config()
    if not config.embedding_model or config.tau_high is None or config.tau_low is None:
        raise RuntimeError("config.yaml has no model/thresholds: run kb.eval.embed_bench")
    kb = load_kb()
    embedder = TransformerEmbedder(config.embedding_model)
    collection = open_collection(DISEASES, model=config.embedding_model, kb=kb)
    resolver = Resolver(kb, embedder, collection, tau_high=config.tau_high,
                        tau_low=config.tau_low, top_k=config.top_k)
    llm = from_env(reasoning_effort=config.llm_reasoning_effort,
                   service_tier=config.llm_service_tier,
                   max_output_tokens=config.llm_max_output_tokens,
                   max_retries=config.llm_max_retries if llm_max_retries is None
                   else llm_max_retries, timeout=llm_timeout) if use_llm else None
    return RemedyPipeline(kb, resolver, llm, config,
                          cache_dir=cache_dir, allow_unreviewed=allow_unreviewed,
                          red_flag_check=red_flag_check)


def main() -> None:
    """Answer one query on the command line."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("query")
    ap.add_argument("--lang", choices=["en", "bn"], default="en")
    ap.add_argument("--disease-id")
    ap.add_argument("--age", type=float, help="patient age in years; no dose without it")
    ap.add_argument("--pregnancy", choices=["yes", "no", "not_applicable"],
                    help="pregnant or breastfeeding; no dose without it")
    ap.add_argument("--signs", help='emergency checklist ids, comma separated, or "none"; '
                    "no dose without it")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--allow-unreviewed", action="store_true",
                    help="development only: run although safety files are unreviewed")
    args = ap.parse_args()
    config = load_config()
    use_llm = not args.no_llm and (config.show_model_text or config.llm_red_flag_check)
    pipe = load_pipeline(use_llm=use_llm, allow_unreviewed=args.allow_unreviewed)
    signs = None
    if args.signs is not None:
        signs = frozenset(s.strip() for s in args.signs.split(",") if s.strip() != "none")
    patient = PatientContext(age_years=args.age, pregnancy_breastfeeding=args.pregnancy,
                             emergency_signs=signs)
    print(render_text(pipe.answer(args.query, args.lang, disease_id=args.disease_id,
                                  patient=patient)))


if __name__ == "__main__":
    main()
