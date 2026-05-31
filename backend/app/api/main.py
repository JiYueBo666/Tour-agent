from fastapi import FastAPI
from app.api.routers.plan import router as plan_router

app = FastAPI(title="Tour Agent")

app.include_router(plan_router)


@app.get("/health")
def health_check():
    return {"status": "ok"}
