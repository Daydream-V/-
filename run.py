"""启动脚本"""

import uvicorn
from config import get_settings

if __name__ == "__main__":
    settings = get_settings()

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level=settings.log_level.lower()
    )

"""
pip install langchain==0.3.25 langchain-community==0.3.24 langchain-core==0.3.72 langchain-openai==0.3.18 langchain-text-splitters==0.3.8

pip install langchain-mcp-adapters==0.1.7
"""