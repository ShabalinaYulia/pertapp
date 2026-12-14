from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pert import monte_carlo_pert, histogram, PERTError

app = FastAPI(title="PERT Monte-Carlo Analysis")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Work(BaseModel):
    id: str = Field(..., min_length=1)
    preds: list[str] = Field(default_factory=list)
    t_o: float = Field(..., ge=0)
    t_m: float = Field(..., ge=0)
    t_p: float = Field(..., ge=0)


class Request(BaseModel):
    works: list[Work]
    T_target: float = Field(..., ge=0)
    N: int = Field(10000, ge=100, le=500_000)
    seed: int = 42


@app.post("/api/run")
def run(req: Request):
    works = [w.model_dump() for w in req.works]
    try:
        res = monte_carlo_pert(works, req.T_target, req.N, req.seed)
    except PERTError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # ✅ Гистограмма строится из реального массива T
    res['hist'] = histogram(res['T_array'])
    # Не отправляем клиенту весь массив (может быть 500k чисел)
    del res['T_array']
    return res


@app.get("/api/health")
def health():
    return {"status": "ok"}


STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")