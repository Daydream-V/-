"""旅行规划API路由"""

from fastapi import APIRouter, HTTPException
from schemas import (
    TripRequest,
    TripPlanResponse,
    ErrorResponse
)
from trip_planner_agent import get_trip_planner_agent

from main import mcp_manager

router = APIRouter(prefix="/trip", tags=["旅行规划"])


@router.post(
    "/plan",
    response_model=TripPlanResponse,
    summary="生成旅行计划",
    description="根据用户输入的旅行需求,生成详细的旅行计划"
)
async def plan_trip(request: TripRequest):
    """
    生成旅行计划

    Args:
        request: 旅行请求参数

    Returns:
        旅行计划响应
    """
    try:
        print(f"\n{'=' * 60}")
        print(f"📥 收到旅行规划请求:")
        print(f"   城市: {request.city}")
        print(f"   日期: {request.start_date} - {request.end_date}")
        print(f"   天数: {request.travel_days}")
        print(f"{'=' * 60}\n")

        arguments = {
            "city": request.city,
            "start_date": request.start_date,
            "end_date": request.end_date,
            "travel_days": request.travel_days,

        }

        print("正在通过 MCP 调用旅行规划工具...")
        # 注意：第一个参数是服务端定义的工具名（例如 "plan_trip"），第二个是参数字典
        agent = await get_trip_planner_agent()

        trip_plan_data = await agent.plan_trip(request)

        print("旅行计划生成成功,准备返回响应\n")

        return TripPlanResponse(
            success=True,
            message="旅行计划生成成功",
            data=trip_plan_data
        )

    except Exception as e:
        print(f"❌ 生成旅行计划失败: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"生成旅行计划失败: {str(e)}"
        )


@router.get(
    "/health",
    summary="健康检查",
    description="检查旅行规划服务是否正常"
)
async def health_check():
    """健康检查"""
    try:
        # 【修改点3】通过检查 MCP 会话和工具列表来判断服务健康状态
        if not mcp_manager.session:
            raise Exception("MCP 会话未建立，服务尚未启动")

        response = await mcp_manager.session.list_tools()
        tools_count = len(response.tools)

        return {
            "status": "healthy",
            "service": "trip-planner",
            "mcp_tools_count": tools_count
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"服务不可用: {str(e)}"
        )

