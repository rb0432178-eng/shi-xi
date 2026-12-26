"""天气查询工具：使用 Open-Meteo 免费接口，无需额外 API Key。"""

import json
from typing import Any, Dict

import requests
from langchain_core.tools import tool


class WeatherError(RuntimeError):
    """天气查询失败。"""


WEATHER_CODES = {
    0: "晴",
    1: "晴间多云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "大毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "强阵雨",
    82: "暴雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷暴",
    96: "雷暴伴小冰雹",
    99: "雷暴伴大冰雹",
}


def _weather_name(code: Any) -> str:
    try:
        return WEATHER_CODES.get(int(code), f"未知天气({code})")
    except (TypeError, ValueError):
        return "未知天气"


class WeatherService:
    """Open-Meteo 天气查询。"""

    GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout

    def _get_json(self, url: str, params: Dict[str, Any]) -> Dict:
        try:
            response = requests.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            raise WeatherError(f"天气接口请求失败: {exc}") from exc
        except ValueError as exc:
            raise WeatherError(f"天气接口返回格式错误: {exc}") from exc

    def get_weather(self, city: str, days: int = 3) -> Dict:
        city = city.strip()
        if not city:
            raise WeatherError("城市名称不能为空")

        geo = self._get_json(
            self.GEO_URL,
            {
                "name": city,
                "count": 1,
                "language": "zh",
                "format": "json",
            },
        )
        locations = geo.get("results") or []
        if not locations:
            raise WeatherError(f"找不到城市：{city}")

        location = locations[0]
        days = max(1, min(7, days))
        data = self._get_json(
            self.FORECAST_URL,
            {
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current_weather": "true",
                "daily": (
                    "temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,weather_code"
                ),
                "timezone": "auto",
                "forecast_days": days,
            },
        )

        current = data.get("current_weather", {})
        daily_data = data.get("daily", {})
        daily = []
        dates = daily_data.get("time", [])
        for index, date in enumerate(dates[:days]):
            daily.append(
                {
                    "date": date,
                    "weather": _weather_name(
                        daily_data.get("weather_code", [])[index]
                    ),
                    "min_temperature": daily_data.get(
                        "temperature_2m_min", []
                    )[index],
                    "max_temperature": daily_data.get(
                        "temperature_2m_max", []
                    )[index],
                    "precipitation_probability": daily_data.get(
                        "precipitation_probability_max", []
                    )[index],
                }
            )

        return {
            "city": location.get("name", city),
            "admin": location.get("admin1", ""),
            "country": location.get("country", ""),
            "timezone": data.get("timezone", ""),
            "current": {
                "time": current.get("time"),
                "temperature": current.get("temperature"),
                "weather": _weather_name(current.get("weathercode")),
                "wind_speed_kmh": current.get("windspeed"),
                "wind_direction_deg": current.get("winddirection"),
            },
            "daily": daily,
            "provider": "Open-Meteo",
        }


def format_weather(data: Dict) -> str:
    """把天气结果格式化为便于大模型阅读的一段文字。"""
    current = data.get("current", {})
    lines = [
        (
            f"{data.get('city', '')}当前天气：{current.get('weather', '')}，"
            f"气温 {current.get('temperature')}°C，"
            f"风速 {current.get('wind_speed_kmh')} km/h。"
        )
    ]
    for item in data.get("daily", []):
        lines.append(
            f"{item['date']}：{item['weather']}，"
            f"{item['min_temperature']}~{item['max_temperature']}°C，"
            f"降水概率 {item['precipitation_probability']}%。"
        )
    return "\n".join(lines)


@tool
def get_weather(city: str, days: int = 3) -> str:
    """查询指定城市当前天气和未来几天的天气预报。

    Args:
        city: 城市名称，例如"上海"、"北京"、"深圳"。
        days: 预报天数，1-7 天，默认 3 天。
    """
    try:
        data = WeatherService().get_weather(city, days=days)
        data["formatted"] = format_weather(data)
        return json.dumps(data, ensure_ascii=False)
    except Exception as exc:
        return json.dumps(
            {"error": f"天气查询失败: {exc}"},
            ensure_ascii=False,
        )
