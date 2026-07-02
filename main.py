# mcp_manager.py
import os
from contextlib import asynccontextmanager, AsyncExitStack
from typing import Optional, Dict, Any
from fastapi import FastAPI
from openai import OpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client



class MCPManager:
    def __init__(self):
        self.exit_stack = AsyncExitStack()
        self.session: Optional[ClientSession] = None
        self.openai_api_key = os.getenv("LLM_API_KEY")
        self.base_url = os.getenv("LLM_BASE_URL")
        self.model = os.getenv("LLM_MODEL_ID")

        if not self.openai_api_key:
            print("⚠️ 警告: 未找到 OpenAI API Key，LLM 功能将不可用")
        else:
            self.llm_client = OpenAI(api_key=self.openai_api_key, base_url=self.base_url)

    async def connect_to_server(self, server_script_path: str):
        """建立连接并创建会话对象"""
        is_python = server_script_path.endswith('.py')
        command = "python" if is_python else "node"

        server_params = StdioServerParameters(
            command=command,
            args=[server_script_path],
            env=None
        )

        stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
        read_stream, write_stream = stdio_transport

        self.session = await self.exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
        await self.session.initialize()

        response = await self.session.list_tools()
        tools = response.tools
        print(f"\n✅ 成功连接到 MCP 服务器，支持以下工具: {[tool.name for tool in tools]}")

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]):
        """通过已建立的会话，远程调用服务端工具"""
        if not self.session:
            raise RuntimeError("MCP 客户端尚未连接，请先调用 connect_to_server")

        result = await self.session.call_tool(tool_name, arguments)

        if result.content and hasattr(result.content[0], 'text'):
            return result.content[0].text
        return result.content


# 创建全局单例
mcp_manager = MCPManager()


# 【核心修改】定义 FastAPI 的生命周期管理器
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ================= 启动阶段 (Startup) =================
    print("\n" + "=" * 60)
    settings = get_settings()
    print(f"🚀 {settings.app_name} v{settings.app_version}")
    print("=" * 60)

    # 打印配置信息并验证
    print_config()
    try:
        validate_config()
        print("\n✅ 配置验证通过")
    except ValueError as e:
        print(f"\n❌ 配置验证失败:\n{e}")
        raise

    # 建立 MCP 连接
    print("🚀 FastAPI 启动中，正在建立 MCP 连接...")
    await mcp_manager.connect_to_server("amap_service_MCP.py")

    print("\n" + "=" * 60)
    print("📚 API文档: http://localhost:8000/docs")
    print("📖 ReDoc文档: http://localhost:8000/redoc")
    print("🌐 前端界面: http://localhost:8000")
    print("=" * 60 + "\n")

    yield  # 应用在此处运行，处理 HTTP 请求

    # ================= 关闭阶段 (Shutdown) =================
    print("\n" + "=" * 60)
    print("👋 应用正在关闭...")
    print("🔌 正在断开 MCP 连接...")
    print("=" * 60 + "\n")

    await mcp_manager.exit_stack.aclose()


"""FastAPI主应用"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from config import get_settings, validate_config, print_config
import trip, poi, map as map_routes
from pathlib import Path
import os

# 获取配置
settings = get_settings()

# 创建FastAPI应用
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="基于HelloAgents框架的智能旅行规划助手API",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_cors_origins_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(trip.router, prefix="/api")
app.include_router(poi.router, prefix="/api")
app.include_router(map_routes.router, prefix="/api")

# 获取当前文件所在目录
BASE_DIR = Path(__file__).resolve().parent


@app.get("/", response_class=HTMLResponse)
async def root():
    """根路径 - 返回前端界面"""
    frontend_path = BASE_DIR / "frontend.html"
    if frontend_path.exists():
        return FileResponse(frontend_path)
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "redoc": "/redoc",
        "message": "前端页面未找到"
    }


@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.api.main:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )

