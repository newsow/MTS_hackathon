from copy import deepcopy
import json
import threading
import time

from pydantic import ValidationError

from .backend import Generation, TransformersBackend
from .rules import enrich_and_merge, extract_rules
from .schemas import Call, Fact, Prediction
from .vendor.assemble import assemble
from .vendor.lines import from_lines
from .vendor.salvage import salvage
from .object_types import normalize_facts


class BusyError(RuntimeError):
    pass


class UnavailableError(RuntimeError):
    pass


def postprocess(call, generation, response_format="json", hybrid=True, other_type_policy="conservative"):
    warnings = []
    if response_format == "lines":
        fixed, bad = from_lines(generation.text, drop_last=generation.truncated)
        if bad:
            warnings.append("malformed_lines_dropped")
    else:
        fixed, status = salvage(generation.text)
        if status != "ok":
            warnings.append("json_" + status)
    if generation.truncated:
        warnings.append("generation_truncated")
    model_facts = assemble(call, fixed)["facts"]
    if len(model_facts) != len(json.loads(fixed)):
        warnings.append("invalid_facts_dropped")
    rule_facts = extract_rules(call) if hybrid else []
    merged = enrich_and_merge(call, model_facts, rule_facts) if hybrid else model_facts
    valid = []
    for fact in merged:
        try:
            valid.append(Fact.model_validate(fact).model_dump())
        except (ValidationError, ValueError, TypeError):
            warnings.append("invalid_facts_dropped")
    valid, type_audit = normalize_facts(valid, call, other_type_policy)
    if type_audit["changes"]:
        warnings.append("object_type_normalized")
    if type_audit["unresolved"]:
        warnings.append("object_type_unresolved")
    result = {**deepcopy(call), "facts": valid}
    Prediction.model_validate(result)
    return result, {"model_facts": len(model_facts), "rule_facts": len(rule_facts),
                    "warnings": sorted(set(warnings)), "object_type_normalization": type_audit}


class Engine:
    def __init__(self, settings, backend=None):
        self.settings = settings
        self.backend = backend or (TransformersBackend(settings) if settings.backend == "transformers" else None)
        self.lock = threading.Lock()
        self.ready = False
        self.error = None
        self.calls = 0
        self.failures = 0
        self.seconds = 0.0
        self.output_tokens = 0

    def load(self):
        if self.backend:
            self.backend.load()
        self.ready = True

    def predict(self, calls, *, include_model_output=False):
        if not self.ready:
            raise UnavailableError("Model is unavailable; check /readyz and server startup logs")
        if not self.lock.acquire(blocking=False):
            raise BusyError("Inference is busy; retry later")
        try:
            results = []
            for call in calls:
                # Revalidate even for CLI/internal use and strip any gold/extra fields.
                safe = Call.model_validate(call).model_dump(exclude_unset=True)
                started = time.perf_counter()
                generation = self.backend.generate(safe) if self.backend else Generation("[]")
                result, meta = postprocess(safe, generation, self.settings.response_format if self.backend else "json",
                                          hybrid=self.settings.hybrid or self.backend is None,
                                          other_type_policy=self.settings.other_type_policy)
                elapsed = time.perf_counter() - started
                meta.update(backend=self.settings.backend, seconds=round(elapsed, 6),
                            input_tokens=generation.input_tokens, output_tokens=generation.output_tokens)
                if include_model_output:
                    meta["raw_model_output"] = generation.text
                if self.backend is None:
                    meta["warnings"].append("rules_only_no_model")
                self.calls += 1
                self.seconds += elapsed
                self.output_tokens += generation.output_tokens
                results.append((result, meta))
            return results
        except Exception:
            self.failures += 1
            raise
        finally:
            self.lock.release()

    def health(self):
        return {"ready": self.ready, "backend": self.settings.backend,
                "device": getattr(self.backend, "device", "cpu"),
                "parameters": getattr(self.backend, "parameters", None),
                "dtype": getattr(self.backend, "dtype", None),
                "response_format": self.settings.response_format,
                "hybrid": self.settings.hybrid or self.backend is None,
                "other_type_policy": self.settings.other_type_policy,
                "error": self.error}
