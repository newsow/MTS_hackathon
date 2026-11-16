from contextlib import asynccontextmanager
import logging
import os
import time

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from .backend import InputTooLong
from .config import Settings
from .engine import BusyError, Engine, UnavailableError
from .schemas import Batch, Call, Prediction
from .object_types import UnresolvedObjectType

logger = logging.getLogger("compactfact")


def create_app(settings=None, backend=None):
    engine = Engine(settings or Settings.from_env(), backend)

    @asynccontextmanager
    async def lifespan(api):
        try:
            await run_in_threadpool(engine.load)
        except Exception:
            logger.exception("Model startup failed")
            engine.error = "Model loading failed; check configuration, weights and server logs"
        yield

    api = FastAPI(title="MTS CompactFactExtraction", version="1.0.0", lifespan=lifespan,
                  description="Факты из звонков: Qwen + LoRA, детерминированные правила и официальный JSON.")
    api.state.engine = engine

    @api.get("/", include_in_schema=False)
    def index():
        return RedirectResponse("/docs")

    @api.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        # Avoid echoing transcripts or embedded gold back into error logs/responses.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]})

    @api.middleware("http")
    async def bounded_body(request: Request, call_next):
        # Bound actual bytes as well as Content-Length (including chunked requests).
        if request.method == "POST":
            size = 0
            chunks = []
            async for chunk in request.stream():
                size += len(chunk)
                if size > 2_000_000:
                    return JSONResponse(status_code=413, content={"detail": "Request body exceeds 2 MB"})
                chunks.append(chunk)
            request._body = b"".join(chunks)
        return await call_next(request)

    def infer(calls, *, include_model_output=False):
        try:
            return engine.predict(calls, include_model_output=include_model_output)
        except BusyError as exc:
            raise HTTPException(429, str(exc), headers={"Retry-After": "2"}) from exc
        except UnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        except InputTooLong as exc:
            raise HTTPException(422, str(exc)) from exc
        except UnresolvedObjectType as exc:
            raise HTTPException(502, {"code": "unresolved_object_type", "fact_indices": exc.indices,
                                      "message": str(exc)}) from exc
        except Exception as exc:
            logger.exception("Inference failed")
            raise HTTPException(500, "Inference failed; see server logs") from exc

    @api.get("/healthz")
    def health():
        return {"status": "ok"}

    @api.get("/readyz")
    def ready(response: Response):
        response.status_code = 200 if engine.ready else 503
        return engine.health()

    @api.get("/metrics")
    def metrics():
        import psutil
        return {**engine.health(), "calls": engine.calls, "failures": engine.failures,
                "inference_seconds": round(engine.seconds, 6), "output_tokens": engine.output_tokens,
                "mean_seconds_per_call": engine.seconds / engine.calls if engine.calls else None,
                "rss_bytes": psutil.Process(os.getpid()).memory_info().rss,
                "process_cpu_seconds": sum(psutil.Process().cpu_times()[:2]),
                "unix_time": time.time()}

    @api.post("/extract", response_model=Prediction, response_model_exclude_unset=True)
    @api.post("/v1/extract", response_model=Prediction, response_model_exclude_unset=True)
    def extract(call: Call, response: Response):
        result, meta = infer([call.model_dump(exclude_unset=True)])[0]
        response.headers["X-Extraction-Backend"] = meta["backend"]
        response.headers["X-Inference-Seconds"] = str(meta["seconds"])
        if meta["warnings"]:
            response.headers["X-Extraction-Warnings"] = ",".join(meta["warnings"])
        return result

    @api.post("/v1/extract/debug")
    def debug(call: Call, include_model_output: bool = False):
        prediction, meta = infer([call.model_dump(exclude_unset=True)],
                                 include_model_output=include_model_output)[0]
        return {"prediction": prediction, "meta": meta}

    @api.post("/v1/extract/batch")
    def batch(body: Batch):
        results = infer([c.model_dump(exclude_unset=True) for c in body.calls])
        return {"predictions": [p for p, _ in results], "meta": [m for _, m in results]}

    return api


app = create_app()
