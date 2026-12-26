"""客服业务工具：订单查询、产品查询。

数据为教学演示用的本地模拟数据，接入真实数据库时只需替换查询函数内部实现。
"""

import json
from typing import Any, Dict

from langchain_core.tools import tool

ORDERS: Dict[str, Dict[str, Any]] = {
    "ORD001": {
        "订单号": "ORD001",
        "状态": "已发货",
        "商品": "iPhone 15 Pro 256GB 原色钛金属",
        "数量": 1,
        "金额": 8999.00,
        "下单时间": "2026-12-20 10:30",
        "物流公司": "顺丰速运",
        "物流单号": "SF1234567890",
        "预计送达": "2026-12-25",
    },
    "ORD002": {
        "订单号": "ORD002",
        "状态": "已签收",
        "商品": "华为 Mate 80 Pro 512GB",
        "数量": 1,
        "金额": 7999.00,
        "下单时间": "2026-12-15 14:05",
        "物流公司": "京东物流",
        "物流单号": "JD9876543210",
        "签收时间": "2026-12-18 16:20",
    },
    "ORD003": {
        "订单号": "ORD003",
        "状态": "待付款",
        "商品": "AirPods Pro 2",
        "数量": 2,
        "金额": 3598.00,
        "下单时间": "2026-12-24 09:00",
        "物流公司": None,
        "物流单号": None,
    },
}

PRODUCTS: Dict[str, Dict[str, Any]] = {
    "iPhone 15 Pro": {
        "产品": "iPhone 15 Pro",
        "价格": 7999.00,
        "起售价说明": "128GB 版本 7999 元起",
        "库存": "有货",
        "版本": {
            "128GB": 7999.00,
            "256GB": 8999.00,
            "512GB": 10999.00,
        },
        "颜色": ["原色钛金属", "黑色钛金属", "白色钛金属", "蓝色钛金属"],
        "参数": "A17 Pro 芯片，6.1 英寸超视网膜 XDR 显示屏，4800 万像素主摄",
        "别名": ["iphone15pro", "苹果15pro", "苹果 15 pro"],
    },
    "华为 Mate 80 Pro": {
        "产品": "华为 Mate 80 Pro",
        "价格": 6999.00,
        "起售价说明": "12GB+256GB 版本 6999 元起",
        "库存": "有货",
        "版本": {
            "12GB+256GB": 6999.00,
            "12GB+512GB": 7999.00,
            "16GB+1TB": 9499.00,
        },
        "颜色": ["曜金黑", "雪域白", "丹霞红"],
        "参数": "麒麟旗舰芯片，6.7 英寸 OLED 曲面屏，支持卫星通信",
        "别名": ["华为mate80", "mate80", "华为 mate80 pro", "华为 mate 80"],
    },
    "AirPods Pro 2": {
        "产品": "AirPods Pro 2",
        "价格": 1799.00,
        "起售价说明": "USB-C 充电盒版本 1799 元",
        "库存": "有货",
        "版本": {"USB-C 充电盒版": 1799.00},
        "颜色": ["白色"],
        "参数": "主动降噪，自适应通透模式，单次续航约 6 小时",
        "别名": ["airpods pro", "airpodspro2", "airpods pro2", "苹果降噪耳机"],
    },
    "小米 15": {
        "产品": "小米 15",
        "价格": 4299.00,
        "起售价说明": "12GB+256GB 版本 4299 元起",
        "库存": "有货",
        "版本": {
            "12GB+256GB": 4299.00,
            "12GB+512GB": 4599.00,
        },
        "颜色": ["黑色", "白色", "丁香紫", "浅草绿"],
        "参数": "骁龙 8 至尊版，6.36 英寸 1.5K 直屏，徕卡三摄",
        "别名": ["xiaomi15", "小米15"],
    },
}


def _normalize(text: str) -> str:
    """去掉空格、连字符并转小写，方便模糊匹配产品名。"""
    return (
        text.strip()
        .lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
    )


def query_order(order_id: str) -> Dict[str, Any] | None:
    """查询订单，返回字典；不存在时返回 None。"""
    return ORDERS.get(order_id.strip().upper())


def query_product(product_name: str) -> Dict[str, Any] | None:
    """按产品名或别名查询产品，返回字典；不存在时返回 None。"""
    key = _normalize(product_name)
    if not key:
        return None

    for name, info in PRODUCTS.items():
        candidates = [_normalize(name), *(_normalize(alias) for alias in info.get("别名", []))]
        for candidate in candidates:
            if key in candidate or candidate in key:
                return info
    return None


@tool
def lookup_order(order_id: str) -> str:
    """查询订单的状态、商品、金额和物流信息。

    Args:
        order_id: 订单号，例如 ORD001、ORD002。
    """
    order = query_order(order_id)
    if order is None:
        return json.dumps(
            {
                "found": False,
                "message": f"未查询到订单 {order_id}，请核对订单号是否正确。",
                "available_order_ids": list(ORDERS.keys()),
            },
            ensure_ascii=False,
        )
    return json.dumps({"found": True, **order}, ensure_ascii=False)


@tool
def lookup_product(product_name: str) -> str:
    """查询产品的价格、库存、版本和规格参数。

    Args:
        product_name: 产品名称，例如 iPhone 15 Pro、华为 Mate 80 Pro、AirPods Pro 2。
    """
    product = query_product(product_name)
    if product is None:
        return json.dumps(
            {
                "found": False,
                "message": f"未查询到产品“{product_name}”，目前没有该产品的在售信息。",
                "available_products": list(PRODUCTS.keys()),
            },
            ensure_ascii=False,
        )

    data = {key: value for key, value in product.items() if key != "别名"}
    return json.dumps({"found": True, **data}, ensure_ascii=False)


TOOLS = [lookup_order, lookup_product]
