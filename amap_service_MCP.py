from mcp.server.fastmcp import FastMCP
from typing import Dict, Any, Optional
import os
import requests
from dotenv import load_dotenv

load_dotenv()


# 1. 初始化 MCP 服务器
mcp = FastMCP("高德MCP")


# 2. 安全获取 API Key
def get_api_key() -> str:
    """从环境变量中获取高德地图 API Key"""
    api_key = os.getenv("AMAP_API_KEY")
    if not api_key:
        raise ValueError("高德地图API Key未配置，请在环境变量中设置 AMAP_API_KEY")
    return api_key


@mcp.tool()
def search_poi(keywords: str, city: str, citylimit: bool = True) -> Dict[str, Any]:
    """搜索景点

    Args:
        keywords: 搜索关键词
        city: 城市名称
        citylimit: 是否限制在城市范围内
    """
    api_key = get_api_key()
    url = "https://restapi.amap.com/v3/place/text"
    params = {
        "key": api_key,
        "keywords": keywords,
        "city": city,
        "citylimit": str(citylimit).lower()
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            return {"error": f"高德API业务报错：{data.get('info', '未知错误')}"}
        return data
    except requests.exceptions.Timeout:
        return {"error": "请求高德地图API超时，请稍后重试"}
    except requests.exceptions.RequestException as e:
        return {"error": f"网络请求失败：{str(e)}"}
    except Exception as e:
        return {"error": f"程序发生未知错误：{str(e)}"}


@mcp.tool()
def get_weather(city: str) -> str:
    """查询指定城市的实时天气状况

    Args:
        city: 目标城市名称（中文全称）
    """
    api_key = get_api_key()
    url = "https://restapi.amap.com/v3/weather/weatherInfo"
    params = {
        "key": api_key,
        "city": city,
        "extensions": "base"
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            return f"高德API业务报错：{data.get('info', '未知错误')}"
        if not data.get("lives"):
            return f"未找到城市{city}的天气信息，请检查城市名称是否正确"
    except requests.exceptions.Timeout:
        return "请求高德地图API超时，请稍后重试"
    except requests.exceptions.RequestException as e:
        return f"网络请求失败：{str(e)}"
    except Exception as e:
        return f"程序发生未知错误：{str(e)}"

    live_data = data["lives"][0]
    return (
        f" {live_data['city']} 实时天气\n"
        f"当前温度：{live_data['temperature']}℃\n"
        f"天气状况：{live_data['weather']}\n"
        f"风向风力：{live_data['winddirection']}风 {live_data['windpower']}级\n"
        f"空气湿度：{live_data['humidity']}%"
    )


@mcp.tool()
def plan_route(
    origin: str,
    destination: str,
    route_type: str = "walking",
    city: str = None,
) -> Dict[str, Any]:
    """规划路线（支持步行、驾车、公共交通）

    Args:
        origin: 起点经纬度，格式：经度,纬度
        destination: 终点经纬度，格式：经度,纬度
        route_type: 路线类型 (walking 步行/driving 驾车/transit 公共交通)
        city: 城市（公交规划时必填）
    """
    api_key = get_api_key()
    tool_map = {
        "walking": "https://restapi.amap.com/v3/direction/walking",
        "driving": "https://restapi.amap.com/v3/direction/driving",
        "transit": "https://restapi.amap.com/v3/direction/transit/integrated"
    }
    url = tool_map.get(route_type, tool_map["walking"])

    params = {
        "key": api_key,
        "origin": origin,
        "destination": destination
    }

    if route_type == "transit":
        if not city:
            return {"error": "公交路线规划（transit）必须提供城市信息"}
        params["city"] = city

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"路线规划请求失败: {str(e)}"}


@mcp.tool()
def geocode(address: str, city: Optional[str] = None) -> Dict[str, Any]:
    """地理编码（将结构化地址转换为经纬度坐标）

    Args:
        address: 地址
        city: 城市（可选，提高解析准确率）
    """
    api_key = get_api_key()
    url = "https://restapi.amap.com/v3/geocode/geo"
    params = {"key": api_key, "address": address}
    if city:
        params["city"] = city

    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


@mcp.tool()
def get_poi_detail(poi_id: str) -> Dict[str, Any]:
    """获取地点的详细信息

    Args:
        poi_id: POI ID
    """
    api_key = get_api_key()
    url = "https://restapi.amap.com/v3/place/detail"
    params = {"key": api_key, "id": poi_id}

    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


# 4. 主程序指定运行方法（stdio 进程启动）
if __name__ == "__main__":
    mcp.run(transport='stdio')