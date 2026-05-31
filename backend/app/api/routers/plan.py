from fastapi import HTTPException
from fastapi.routing import APIRouter
from app.models.schemas import TripRequest
from app.agents.trip_planner_agent import get_trip_planner_agent

router = APIRouter(prefix="/api/trip", tags=["plan"])


@router.post("/plan")
async def create_trip_plan(request: TripRequest):
    try:
        print(f"\n{'='*60}")
        print(f"📥 收到旅行规划请求:")
        print(f"   城市: {request.city}")
        print(f"   日期: {request.start_date} - {request.end_date}")
        print(f"{'='*60}\n")

        agent = await get_trip_planner_agent()
        result = await agent.plan_trip(request)

        print("✅ 旅行计划生成成功\n")
        return {"success": True, "message": "ok", "data": result}

    except Exception as e:
        print(f"❌ 生成旅行计划失败: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
