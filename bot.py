"""
APEX PROP — EMA-200 Scale-Out Trading Bot
==========================================
Runs via GitHub Actions on a schedule.
Reads market data from Bybit, checks EMA-200 crossover,
manages positions, logs everything to GitHub Gist.

Strategy (Pine Script V6 → Python):
- Entry: EMA-200 crossover/crossunder
- TP1: +2% → close 80%
- TP2: +4% → close 20% of remaining
- TP3: +6% → close all remaining
- SL:  -1% hard stop (before TP1)
- Trailing: 2% from high/low after TP1 (floor = breakeven)
- Position size: 20% of equity per entry
- Max pyramid: 5 levels
"""

import os
import json
import time
import hmac
import hashlib
import logging
import requests
import numpy as np
from datetime import datetime, timezone
from dataclasses import dataclass, asdict, field
from typing import Optional

# ─── Logging ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger("apex")

# ─── Config from environment ────────────────────────────────
API_KEY        = os.environ.get("BYBIT_API_KEY", "")
API_SECRET     = os.environ.get("API_SECRET", "")
TESTNET        = os.environ.get("BYBIT_TESTNET", "true").lower() == "true"
GIST_TOKEN     = os.environ.get("GIST_TOKEN", "")
GIST_ID        = os.environ.get("GIST_ID", "")
TIMEFRAME      = os.environ.get("TIMEFRAME", "60")          # minutes
TOKENS         = os.environ.get("TOKENS", "BTCUSDT,SOLUSDT,VIRTUALUSDT,HYPEUSDT,SUIUSDT,ZECUSDT").split(",")
CATEGORY       = "linear"                                    # USDT perpetuals

BASE_URL = (
    "https://api-testnet.bybit.com" if TESTNET
    else "https://api.bybit.com"
)

# Strategy params (match Pine Script)
EMA_LENGTH     = int(os.environ.get("EMA_LENGTH", "200"))
POS_SIZE_PCT   = float(os.environ.get("POSITION_SIZE_PCT", "20")) / 100
SL_PCT         = float(os.environ.get("SL_PCT", "1")) / 100
TP1_PCT        = float(os.environ.get("TP1_PCT", "2")) / 100
TP1_CLOSE_PCT  = float(os.environ.get("TP1_CLOSE_PCT", "80")) / 100
TP2_PCT        = float(os.environ.get("TP2_PCT", "4")) / 100
TP2_CLOSE_PCT  = float(os.environ.get("TP2_CLOSE_PCT", "20")) / 100
TP3_PCT        = float(os.environ.get("TP3_PCT", "6")) / 100
TRAIL_PCT      = float(os.environ.get("TRAIL_PCT", "2")) / 100
MAX_PYRAMID    = int(os.environ.get("MAX_PYRAMID", "5"))

# Prop firm risk limits
MAX_DD_PCT     = float(os.environ.get("MAX_DD_PCT", "10")) / 100
DAILY_DD_PCT   = float(os.environ.get("DAILY_DD_PCT", "5")) / 100
MAX_POSITIONS  = int(os.environ.get("MAX_POSITIONS", "5"))
LEVERAGE       = int(os.environ.get("LEVERAGE", "1"))


# ─── Bybit API client ────────────────────────────────────────
class BybitClient:
    def __init__(self, api_key: str, api_secret: str, base_url: str):
        self.api_key    = api_key
        self.api_secret = api_secret
        self.base_url   = base_url
        self.recv_window = "5000"

    def _sign(self, params: str) -> str:
        ts = str(int(time.time() * 1000))
        payload = ts + self.api_key + self.recv_window + params
        return hmac.new(
            self.api_secret.encode(), payload.encode(), hashlib.sha256
        ).hexdigest(), ts

    def _headers(self, params: str) -> dict:
        sig, ts = self._sign(params)
        return {
            "X-BAPI-API-KEY":    self.api_key,
            "X-BAPI-SIGN":       sig,
            "X-BAPI-TIMESTAMP":  ts,
            "X-BAPI-RECV-WINDOW": self.recv_window,
            "Content-Type":      "application/json",
        }

    def get(self, path: str, params: dict = None) -> dict:
        params = params or {}
        qs = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        url = f"{self.base_url}{path}"
        headers = self._headers(qs)
        r = requests.get(url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
        if data.get("retCode") != 0:
            raise RuntimeError(f"Bybit error {data['retCode']}: {data.get('retMsg')}")
        return data["result"]

    def post(self, path: str, body: dict) -> dict:
        body_str = json.dumps(body)
        headers  = self._headers(body_str)
        url      = f"{self.base_url}{path}"
        r = requests.post(url, data=body_str, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
        if data.get("retCode") != 0:
            raise RuntimeError(f"Bybit error {data['retCode']}: {data.get('retMsg')}")
        return data["result"]

    # ── Market data ──────────────────────────────────────────
    def get_klines(self, symbol: str, interval: str, limit: int = 210) -> list:
        """Returns list of [timestamp, open, high, low, close, volume]"""
        result = self.get("/v5/market/kline", {
            "category": CATEGORY,
            "symbol":   symbol,
            "interval": interval,
            "limit":    limit,
        })
        # Bybit returns newest first — reverse
        return list(reversed(result["list"]))

    def get_ticker(self, symbol: str) -> dict:
        result = self.get("/v5/market/tickers", {
            "category": CATEGORY,
            "symbol":   symbol,
        })
        return result["list"][0]

    def get_wallet_balance(self) -> dict:
        result = self.get("/v5/account/wallet-balance", {
            "accountType": "UNIFIED",
        })
        coins = result["list"][0]["coin"]
        usdt  = next((c for c in coins if c["coin"] == "USDT"), {})
        return {
            "equity":          float(usdt.get("equity", 0)),
            "available":       float(usdt.get("availableToWithdraw", 0)),
            "unrealised_pnl":  float(usdt.get("unrealisedPnl", 0)),
            "wallet_balance":  float(usdt.get("walletBalance", 0)),
        }

    def get_positions(self, symbol: str = "") -> list:
        params = {"category": CATEGORY, "settleCoin": "USDT"}
        if symbol:
            params["symbol"] = symbol
        result = self.get("/v5/position/list", params)
        return [p for p in result["list"] if float(p.get("size", 0)) > 0]

    def get_open_orders(self, symbol: str) -> list:
        result = self.get("/v5/order/realtime", {
            "category": CATEGORY,
            "symbol":   symbol,
        })
        return result.get("list", [])

    # ── Order management ─────────────────────────────────────
    def set_leverage(self, symbol: str, leverage: int):
        try:
            self.post("/v5/position/set-leverage", {
                "category":     CATEGORY,
                "symbol":       symbol,
                "buyLeverage":  str(leverage),
                "sellLeverage": str(leverage),
            })
            log.info(f"Leverage set: {symbol} → {leverage}×")
        except Exception as e:
            log.warning(f"Leverage set failed for {symbol}: {e}")

    def set_margin_mode(self, symbol: str):
        try:
            self.post("/v5/position/switch-isolated", {
                "category":    CATEGORY,
                "symbol":      symbol,
                "tradeMode":   1,  # 1 = isolated, 0 = cross
                "buyLeverage": str(LEVERAGE),
                "sellLeverage": str(LEVERAGE),
            })
        except Exception as e:
            log.warning(f"Margin mode set failed for {symbol}: {e}")

    def place_market_order(self, symbol: str, side: str, qty: float) -> dict:
        """side: Buy or Sell"""
        return self.post("/v5/order/create", {
            "category":   CATEGORY,
            "symbol":     symbol,
            "side":       side,
            "orderType":  "Market",
            "qty":        str(round(qty, 6)),
            "timeInForce": "IOC",
        })

    def close_position_pct(self, symbol: str, side: str,
                            position_qty: float, close_pct: float) -> dict:
        """Close `close_pct` fraction of an open position."""
        close_qty = round(position_qty * close_pct, 6)
        close_side = "Sell" if side == "Buy" else "Buy"
        return self.post("/v5/order/create", {
            "category":    CATEGORY,
            "symbol":      symbol,
            "side":        close_side,
            "orderType":   "Market",
            "qty":         str(close_qty),
            "timeInForce": "IOC",
            "reduceOnly":  True,
        })

    def cancel_all_orders(self, symbol: str):
        try:
            self.post("/v5/order/cancel-all", {
                "category": CATEGORY,
                "symbol":   symbol,
            })
        except Exception as e:
            log.warning(f"Cancel orders failed for {symbol}: {e}")

    def get_instrument_info(self, symbol: str) -> dict:
        result = self.get("/v5/market/instruments-info", {
            "category": CATEGORY,
            "symbol":   symbol,
        })
        return result["list"][0]


# ─── EMA calculation ─────────────────────────────────────────
def calc_ema(closes: list, length: int) -> list:
    closes = [float(c) for c in closes]
    k = 2 / (length + 1)
    ema = [closes[0]]
    for price in closes[1:]:
        ema.append(price * k + ema[-1] * (1 - k))
    return ema


# ─── State management via GitHub Gist ───────────────────────
class GistState:
    """Persists bot state in a GitHub Gist between runs."""

    FILENAME = "apex_state.json"

    def __init__(self, token: str, gist_id: str):
        self.token   = token
        self.gist_id = gist_id
        self.headers = {
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json",
        }

    def load(self) -> dict:
        if not self.gist_id:
            log.warning("No GIST_ID — using empty state")
            return self._default_state()
        try:
            r = requests.get(
                f"https://api.github.com/gists/{self.gist_id}",
                headers=self.headers, timeout=10
            )
            r.raise_for_status()
            content = r.json()["files"][self.FILENAME]["content"]
            return json.loads(content)
        except Exception as e:
            log.error(f"Failed to load state: {e}")
            return self._default_state()

    def save(self, state: dict):
        if not self.gist_id or not self.token:
            log.warning("No GIST credentials — state not saved")
            return
        try:
            requests.patch(
                f"https://api.github.com/gists/{self.gist_id}",
                headers=self.headers,
                json={"files": {self.FILENAME: {"content": json.dumps(state, indent=2)}}},
                timeout=10
            )
            log.info("State saved to Gist")
        except Exception as e:
            log.error(f"Failed to save state: {e}")

    def _default_state(self) -> dict:
        return {
            "positions":       {},   # symbol → position state
            "trades":          [],   # completed trade log
            "equity_curve":    [],   # [{ts, equity}]
            "initial_equity":  None,
            "peak_equity":     None,
            "daily_start":     None,
            "daily_start_eq":  None,
            "last_run":        None,
            "run_count":       0,
        }


# ─── Position state ──────────────────────────────────────────
@dataclass
class PositionState:
    symbol:           str
    side:             str          # "Buy" or "Sell"
    entry_price:      float
    qty:              float
    remaining_qty:    float
    entry_time:       str
    tp1_reached:      bool  = False
    tp2_reached:      bool  = False
    tp3_reached:      bool  = False
    high_since_entry: float = 0.0
    low_since_entry:  float = float("inf")
    pyramid_level:    int   = 0
    partial_exits:    list  = field(default_factory=list)

    def update_extremes(self, high: float, low: float):
        self.high_since_entry = max(self.high_since_entry, high)
        self.low_since_entry  = min(self.low_since_entry, low)

    def sl_price(self) -> float:
        if self.side == "Buy":
            return self.entry_price * (1 - SL_PCT)
        return self.entry_price * (1 + SL_PCT)

    def tp1_price(self) -> float:
        return self.entry_price * (1 + TP1_PCT) if self.side == "Buy" \
               else self.entry_price * (1 - TP1_PCT)

    def tp2_price(self) -> float:
        return self.entry_price * (1 + TP2_PCT) if self.side == "Buy" \
               else self.entry_price * (1 - TP2_PCT)

    def tp3_price(self) -> float:
        return self.entry_price * (1 + TP3_PCT) if self.side == "Buy" \
               else self.entry_price * (1 - TP3_PCT)

    def trailing_stop(self) -> float:
        if self.side == "Buy":
            ts = self.high_since_entry * (1 - TRAIL_PCT)
            return max(self.entry_price, ts)
        else:
            ts = self.low_since_entry * (1 + TRAIL_PCT)
            return min(self.entry_price, ts)

    def unrealised_pnl(self, price: float) -> float:
        if self.side == "Buy":
            return (price - self.entry_price) * self.remaining_qty
        return (self.entry_price - price) * self.remaining_qty


# ─── Main bot logic ──────────────────────────────────────────
class ApexBot:
    def __init__(self):
        self.client = BybitClient(API_KEY, API_SECRET, BASE_URL)
        self.gist   = GistState(GIST_TOKEN, GIST_ID)
        self.state  = self.gist.load()
        self.now    = datetime.now(timezone.utc).isoformat()

    def run(self):
        log.info(f"{'='*50}")
        log.info(f"APEX BOT RUN — {'TESTNET' if TESTNET else 'LIVE'}")
        log.info(f"Tokens: {TOKENS} | TF: {TIMEFRAME}m | Leverage: {LEVERAGE}×")
        log.info(f"{'='*50}")

        # ── Get account state ─────────────────────────────
        try:
            wallet = self.client.get_wallet_balance()
        except Exception as e:
            log.error(f"Cannot reach Bybit: {e}")
            return

        equity = wallet["equity"]
        log.info(f"Account equity: ${equity:,.2f} | Unrealised PnL: ${wallet['unrealised_pnl']:,.2f}")

        # ── Initialise state ──────────────────────────────
        if self.state["initial_equity"] is None:
            self.state["initial_equity"] = equity
            self.state["peak_equity"]    = equity
            log.info(f"First run — initial equity set to ${equity:,.2f}")

        self.state["peak_equity"] = max(self.state["peak_equity"], equity)
        peak = self.state["peak_equity"]
        initial = self.state["initial_equity"]

        # ── Prop firm risk checks ─────────────────────────
        drawdown = (peak - equity) / peak if peak > 0 else 0
        if drawdown >= MAX_DD_PCT:
            log.error(f"MAX DRAWDOWN BREACHED: {drawdown*100:.2f}% ≥ {MAX_DD_PCT*100:.0f}% — BOT HALTED")
            self._record_equity(equity)
            self.gist.save(self.state)
            return

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self.state["daily_start"] != today:
            self.state["daily_start"]    = today
            self.state["daily_start_eq"] = equity
        daily_dd = (self.state["daily_start_eq"] - equity) / self.state["daily_start_eq"] \
                   if self.state["daily_start_eq"] else 0
        if daily_dd >= DAILY_DD_PCT:
            log.warning(f"Daily DD limit reached: {daily_dd*100:.2f}% — no new trades today")
            self._process_exits_only()
            self._record_equity(equity)
            self.gist.save(self.state)
            return

        # ── Process each token ────────────────────────────
        for symbol in TOKENS:
            try:
                self._process_symbol(symbol, equity)
            except Exception as e:
                log.error(f"Error processing {symbol}: {e}")

        # ── Record equity snapshot ────────────────────────
        self._record_equity(equity)
        self.state["last_run"]  = self.now
        self.state["run_count"] = self.state.get("run_count", 0) + 1

        # ── Save state ────────────────────────────────────
        self.gist.save(self.state)
        log.info(f"Run complete. Total trades logged: {len(self.state['trades'])}")

    def _process_symbol(self, symbol: str, equity: float):
        log.info(f"\n── {symbol} ──────────────────────")

        # Get klines for EMA calculation
        klines = self.client.get_klines(symbol, TIMEFRAME, limit=EMA_LENGTH + 10)
        if len(klines) < EMA_LENGTH + 2:
            log.warning(f"{symbol}: Not enough bars ({len(klines)})")
            return

        closes = [float(k[4]) for k in klines]
        highs  = [float(k[2]) for k in klines]
        lows   = [float(k[3]) for k in klines]

        ema    = calc_ema(closes, EMA_LENGTH)
        cur_close, cur_high, cur_low = closes[-1], highs[-1], lows[-1]
        prev_close = closes[-2]
        cur_ema    = ema[-1]
        prev_ema   = ema[-2]

        log.info(f"Close: {cur_close:.4f} | EMA-{EMA_LENGTH}: {cur_ema:.4f}")

        # ── Manage existing position ──────────────────────
        pos_key = symbol
        pos_state = self.state["positions"].get(pos_key)

        if pos_state:
            ps = PositionState(**pos_state)
            ps.update_extremes(cur_high, cur_low)

            # Verify position still exists on Bybit
            live_positions = self.client.get_positions(symbol)
            live_pos = next((p for p in live_positions), None)

            if not live_pos:
                log.info(f"{symbol}: Position closed externally — clearing state")
                self._log_trade(ps, cur_close, "external_close")
                del self.state["positions"][pos_key]
                pos_state = None
            else:
                # Update remaining qty from live data
                ps.remaining_qty = float(live_pos["size"])
                ps.side = live_pos["side"]
                self._manage_exits(symbol, ps, cur_close, cur_high, cur_low, live_pos)
                self.state["positions"][pos_key] = asdict(ps)
                return  # Don't try new entry if position open

        # ── Entry signal (EMA crossover) ──────────────────
        long_signal  = prev_close <= prev_ema and cur_close > cur_ema
        short_signal = prev_close >= prev_ema and cur_close < cur_ema

        open_positions = len([p for p in self.state["positions"].values()])
        if open_positions >= MAX_POSITIONS:
            log.info(f"Max positions reached ({MAX_POSITIONS}) — no new entry")
            return

        if long_signal:
            log.info(f"{symbol}: LONG SIGNAL — EMA crossover UP")
            self._open_position(symbol, "Buy", cur_close, equity)
        elif short_signal:
            log.info(f"{symbol}: SHORT SIGNAL — EMA crossunder DOWN")
            self._open_position(symbol, "Sell", cur_close, equity)
        else:
            log.info(f"{symbol}: No signal")

    def _open_position(self, symbol: str, side: str, price: float, equity: float):
        # Get instrument info for qty precision
        try:
            info = self.client.get_instrument_info(symbol)
            lot_filter = next(f for f in info["lotSizeFilter"].items())
            min_qty    = float(info["lotSizeFilter"]["minOrderQty"])
            qty_step   = float(info["lotSizeFilter"]["qtyStep"])
        except Exception as e:
            log.warning(f"Instrument info failed: {e} — using defaults")
            min_qty, qty_step = 0.001, 0.001

        # Calculate position size: 20% of equity
        size_usdt = equity * POS_SIZE_PCT
        qty       = size_usdt / price

        # Round to step
        qty = max(min_qty, round(qty / qty_step) * qty_step)

        log.info(f"Opening {side} {symbol}: qty={qty} @ ~${price:.4f} (${size_usdt:.2f} USDT)")

        # Set leverage and margin mode before entry
        self.client.set_leverage(symbol, LEVERAGE)
        self.client.set_margin_mode(symbol)

        try:
            order = self.client.place_market_order(symbol, side, qty)
            log.info(f"Order placed: {order}")
        except Exception as e:
            log.error(f"Order failed for {symbol}: {e}")
            return

        # Record position state
        ps = PositionState(
            symbol=symbol,
            side=side,
            entry_price=price,
            qty=qty,
            remaining_qty=qty,
            entry_time=self.now,
            high_since_entry=price,
            low_since_entry=price,
        )
        self.state["positions"][symbol] = asdict(ps)
        log.info(f"Position recorded: {symbol} {side} {qty} @ {price}")

    def _manage_exits(self, symbol: str, ps: PositionState, price: float,
                      high: float, low: float, live_pos: dict):
        """Check all exit conditions and execute partial closes."""

        if ps.side == "Buy":
            # Hard SL (before TP1)
            if not ps.tp1_reached and low <= ps.sl_price():
                log.warning(f"{symbol}: STOP LOSS HIT @ {ps.sl_price():.4f}")
                self._close_all(symbol, ps, ps.sl_price(), "stop_loss")
                return

            # TP1: +2% → close 80%
            if not ps.tp1_reached and high >= ps.tp1_price():
                log.info(f"{symbol}: TP1 HIT @ {ps.tp1_price():.4f} — closing 80%")
                try:
                    self.client.close_position_pct(symbol, ps.side, ps.remaining_qty, TP1_CLOSE_PCT)
                    ps.tp1_reached = True
                    closed_qty = ps.remaining_qty * TP1_CLOSE_PCT
                    ps.remaining_qty -= closed_qty
                    pnl = (ps.tp1_price() - ps.entry_price) * closed_qty
                    ps.partial_exits.append({"reason": "TP1", "price": ps.tp1_price(), "qty": closed_qty, "pnl": pnl})
                    log.info(f"TP1 exit: ${pnl:+.2f} | Remaining qty: {ps.remaining_qty:.4f}")
                except Exception as e:
                    log.error(f"TP1 close failed: {e}")

            # Trailing stop (after TP1)
            if ps.tp1_reached:
                trail = ps.trailing_stop()
                if low <= trail:
                    log.info(f"{symbol}: TRAILING STOP @ {trail:.4f}")
                    self._close_all(symbol, ps, trail, "trailing_stop")
                    return

            # TP2: +4% → close 20% of remaining
            if ps.tp1_reached and not ps.tp2_reached and high >= ps.tp2_price():
                log.info(f"{symbol}: TP2 HIT @ {ps.tp2_price():.4f} — closing 20% of remaining")
                try:
                    self.client.close_position_pct(symbol, ps.side, ps.remaining_qty, TP2_CLOSE_PCT)
                    ps.tp2_reached = True
                    closed_qty = ps.remaining_qty * TP2_CLOSE_PCT
                    ps.remaining_qty -= closed_qty
                    pnl = (ps.tp2_price() - ps.entry_price) * closed_qty
                    ps.partial_exits.append({"reason": "TP2", "price": ps.tp2_price(), "qty": closed_qty, "pnl": pnl})
                    log.info(f"TP2 exit: ${pnl:+.2f}")
                except Exception as e:
                    log.error(f"TP2 close failed: {e}")

            # TP3: +6% → close all
            if ps.tp2_reached and not ps.tp3_reached and high >= ps.tp3_price():
                log.info(f"{symbol}: TP3 HIT @ {ps.tp3_price():.4f} — closing ALL")
                self._close_all(symbol, ps, ps.tp3_price(), "tp3")
                return

        else:  # Short
            if not ps.tp1_reached and high >= ps.sl_price():
                log.warning(f"{symbol}: STOP LOSS HIT @ {ps.sl_price():.4f}")
                self._close_all(symbol, ps, ps.sl_price(), "stop_loss")
                return

            if not ps.tp1_reached and low <= ps.tp1_price():
                log.info(f"{symbol}: TP1 HIT @ {ps.tp1_price():.4f} — closing 80%")
                try:
                    self.client.close_position_pct(symbol, ps.side, ps.remaining_qty, TP1_CLOSE_PCT)
                    ps.tp1_reached = True
                    closed_qty = ps.remaining_qty * TP1_CLOSE_PCT
                    ps.remaining_qty -= closed_qty
                    pnl = (ps.entry_price - ps.tp1_price()) * closed_qty
                    ps.partial_exits.append({"reason": "TP1", "price": ps.tp1_price(), "qty": closed_qty, "pnl": pnl})
                    log.info(f"TP1 exit: ${pnl:+.2f}")
                except Exception as e:
                    log.error(f"TP1 close failed: {e}")

            if ps.tp1_reached:
                trail = ps.trailing_stop()
                if high >= trail:
                    log.info(f"{symbol}: TRAILING STOP @ {trail:.4f}")
                    self._close_all(symbol, ps, trail, "trailing_stop")
                    return

            if ps.tp1_reached and not ps.tp2_reached and low <= ps.tp2_price():
                log.info(f"{symbol}: TP2 HIT @ {ps.tp2_price():.4f}")
                try:
                    self.client.close_position_pct(symbol, ps.side, ps.remaining_qty, TP2_CLOSE_PCT)
                    ps.tp2_reached = True
                    closed_qty = ps.remaining_qty * TP2_CLOSE_PCT
                    ps.remaining_qty -= closed_qty
                    pnl = (ps.entry_price - ps.tp2_price()) * closed_qty
                    ps.partial_exits.append({"reason": "TP2", "price": ps.tp2_price(), "qty": closed_qty, "pnl": pnl})
                    log.info(f"TP2 exit: ${pnl:+.2f}")
                except Exception as e:
                    log.error(f"TP2 close failed: {e}")

            if ps.tp2_reached and not ps.tp3_reached and low <= ps.tp3_price():
                log.info(f"{symbol}: TP3 HIT @ {ps.tp3_price():.4f} — closing ALL")
                self._close_all(symbol, ps, ps.tp3_price(), "tp3")
                return

        log.info(f"{symbol}: Position managed | SL={ps.sl_price():.4f} | TP1={ps.tp1_price():.4f} | Trail={ps.trailing_stop():.4f}")

    def _close_all(self, symbol: str, ps: PositionState, price: float, reason: str):
        """Close entire remaining position."""
        try:
            self.client.close_position_pct(symbol, ps.side, ps.remaining_qty, 1.0)
        except Exception as e:
            log.error(f"Close all failed for {symbol}: {e}")
        self._log_trade(ps, price, reason)
        if symbol in self.state["positions"]:
            del self.state["positions"][symbol]

    def _log_trade(self, ps: PositionState, exit_price: float, reason: str):
        if ps.side == "Buy":
            gross_pnl = (exit_price - ps.entry_price) * ps.remaining_qty
        else:
            gross_pnl = (ps.entry_price - exit_price) * ps.remaining_qty
        comm = exit_price * ps.remaining_qty * 0.0005  # 0.05% commission
        net_pnl = gross_pnl - comm

        # Add partial exit PnL
        partial_pnl = sum(e.get("pnl", 0) for e in ps.partial_exits)
        total_pnl = net_pnl + partial_pnl

        trade = {
            "symbol":      ps.symbol,
            "side":        ps.side,
            "entry_price": ps.entry_price,
            "exit_price":  exit_price,
            "qty":         ps.qty,
            "entry_time":  ps.entry_time,
            "exit_time":   self.now,
            "reason":      reason,
            "pnl":         round(total_pnl, 4),
            "partial_exits": ps.partial_exits,
        }
        self.state["trades"].append(trade)
        pnl_str = f"+${total_pnl:.2f}" if total_pnl >= 0 else f"-${abs(total_pnl):.2f}"
        log.info(f"Trade closed: {ps.symbol} {ps.side} | {reason} | PnL: {pnl_str}")

    def _record_equity(self, equity: float):
        self.state["equity_curve"].append({
            "ts":     self.now,
            "equity": round(equity, 4),
        })
        # Keep last 1000 snapshots
        self.state["equity_curve"] = self.state["equity_curve"][-1000:]

    def _process_exits_only(self):
        """Process exit conditions only — no new entries (daily DD limit)."""
        for symbol, pos_data in list(self.state["positions"].items()):
            try:
                ps = PositionState(**pos_data)
                ticker = self.client.get_ticker(symbol)
                price  = float(ticker["lastPrice"])
                high   = float(ticker.get("highPrice24h", price))
                low    = float(ticker.get("lowPrice24h", price))
                ps.update_extremes(high, low)
                live   = self.client.get_positions(symbol)
                if live:
                    self._manage_exits(symbol, ps, price, high, low, live[0])
                    self.state["positions"][symbol] = asdict(ps)
            except Exception as e:
                log.error(f"Exit-only processing failed for {symbol}: {e}")


if __name__ == "__main__":
    if not API_KEY or not API_SECRET:
        log.error("BYBIT_API_KEY and API_SECRET environment variables required")
        exit(1)
    bot = ApexBot()
    bot.run()
