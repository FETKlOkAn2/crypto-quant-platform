"""
Paper Trading Engine -- Production-grade order simulation
=========================================================

A drop-in replacement for live exchange connectivity that simulates
realistic trading conditions without risking real capital.

Architecture:
    MarketDataFeed -> PaperExecutionEngine -> PaperAccount
                            |
                       PaperOrderBook
                            |
                        EventBus

Usage:
    from core.paper_trading import PaperClient, TradingMode

    # Create a paper client (drop-in Kraken replacement)
    client = PaperClient(initial_balance=10000.0)

    # Use it exactly like a Kraken client
    client.add_order('buy', 'XXBTZUSD', 0.001, 50000)
    balance = client.get_account_balance()

    # Switch modes dynamically
    mode = TradingMode.resolve("paper")
    client = mode.create_client()
"""

from core.paper_trading.account import PaperAccount
from core.paper_trading.client import PaperClient
from core.paper_trading.data_feed import LiveDataFeed, MarketDataFeed, ReplayDataFeed
from core.paper_trading.events import Event, EventBus, EventType
from core.paper_trading.execution import ExecutionConfig, PaperExecutionEngine
from core.paper_trading.mode import TradingMode
from core.paper_trading.order_book import Order, OrderStatus, OrderType, PaperOrderBook

__all__ = [
    "PaperAccount",
    "PaperOrderBook",
    "Order",
    "OrderStatus",
    "OrderType",
    "PaperExecutionEngine",
    "ExecutionConfig",
    "EventBus",
    "Event",
    "EventType",
    "MarketDataFeed",
    "LiveDataFeed",
    "ReplayDataFeed",
    "PaperClient",
    "TradingMode",
]
