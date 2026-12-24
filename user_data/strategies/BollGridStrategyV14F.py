from datetime import datetime, timedelta
from typing import Optional

import talib.abstract as ta
from pandas import DataFrame

import freqtrade.vendor.qtpylib.indicators as qtpylib
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, informative


class BollGridStrategyV14F(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "5m"
    can_short = False
    startup_candle_count = 100
    process_only_new_candles = True

    # ---- Risk (stop-loss disabled) ----
    stoploss = -0.99                # effectively disabled
    trailing_stop = False
    minimal_roi = {"0": 100}
    use_exit_signal = True
    position_adjustment_enable = False

    # ---- Cooldown ----
    cooldown_hours = 3

    # ---- Regime ----
    trend_candles = 16
    trend_thr = 0.0

    # ---- Entry gate ----
    mono_down_periods = 7

    # ---- Momentum entry (UP regime) ----
    buy_rise_min = 0.00012
    buy_rise_max = 0.005
    mom_up_periods = 3
    use_vol_confirm = True
    stake_up_usdt = 100.0

    # ---- Dip-buy entry (DOWN regime) ----
    use_confirm_down = True
    bb_window = 20
    rsi_buy = 37
    adx_max = 20
    width_min = 0.016
    width_max = 0.05
    down_entry_block = -0.03
    stake_down_usdt = 80.0

    # ---- Exits (all take-profit oriented) ----
    use_vol_drop = False
    sell_volume_min = 400000
    sell_drop = 0.0002
    hold_up_periods = 6
    exit_profit_min = 0.006
    dip_quick_tp = 0.010
    target_factor = 0.4
    
    # 动态 trail_start 基础参数及档位配置
    trail_start = 0.019          # 基础起点 (1.5%)
    trail_start_max = 0.048       # 最高档位 (4.8%)
    trail_giveback = 0.005
    timeout_hours = 24

    @informative("1h")
    def populate_indicators_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)
        dataframe["ema_slope"] = dataframe["ema50"].pct_change(3)
        return dataframe

    @informative("15m")
    def populate_indicators_15m(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        close = dataframe["close"]
        dataframe["trend_4h"] = close.pct_change(self.trend_candles)

        diff = close.diff()
        down_step = (diff < 0).astype(int)
        up_step = (diff > 0).astype(int)

        n_down = self.mono_down_periods - 1
        n_hold = self.hold_up_periods - 1
        n_entry = self.mom_up_periods - 1
        
        dataframe["mono_down"] = (down_step.rolling(n_down).sum() == n_down).astype(int)
        dataframe["mono_up"] = (up_step.rolling(n_hold).sum() == n_hold).astype(int)
        dataframe["mono_up_entry"] = (up_step.rolling(n_entry).sum() == n_entry).astype(int)

        # 扩展：计算连续上涨的 15m 周期累计数（用于动态追踪止盈档位计算）
        # 通过对 up_step 进行连续计数或者滚动求和，反映多周期持续走强的强度
        dataframe["mono_up_streak"] = up_step.rolling(4).sum()  # 最近4个15m周期内的上涨K线数或持续度
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        bb = qtpylib.bollinger_bands(
            qtpylib.typical_price(dataframe), window=self.bb_window, stds=2
        )
        dataframe["bb_lower"] = bb["lower"]
        dataframe["bb_mid"] = bb["mid"]
        dataframe["bb_upper"] = bb["upper"]
        dataframe["bb_width"] = (bb["upper"] - bb["lower"]) / bb["mid"]

        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["adx"] = ta.ADX(dataframe, timeperiod=14)

        dataframe["rise_3c"] = dataframe["close"] - dataframe["close"].shift(3)
        dataframe["vol_3c"] = dataframe["volume"].rolling(3).sum()
        dataframe["vol_avg"] = dataframe["vol_3c"].rolling(96).mean()
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        trend = dataframe["trend_4h_15m"]
        up = trend > self.trend_thr
        down = trend <= self.trend_thr
        base = (dataframe["mono_down_15m"] != 1) & (dataframe["volume"] > 0)

        # ---- Momentum entry (UP regime) ----
        mom = (
            up
            & base
            & (dataframe["rise_3c"] >= self.buy_rise_min)
            & (dataframe["rise_3c"] <= self.buy_rise_max)
            & (dataframe["mono_up_entry_15m"] == 1)
            & (dataframe["close"] > dataframe["ema50_1h"])
        )
        if self.use_vol_confirm:
            mom = mom & (dataframe["vol_3c"] > dataframe["vol_avg"])

        # ---- Dip-buy entry (DOWN regime) ----
        if self.use_confirm_down:
            touch = (dataframe["close"].shift(1) <= dataframe["bb_lower"].shift(1)) & (
                dataframe["close"] > dataframe["open"]
            )
            rsi_ok = dataframe["rsi"].shift(1) < self.rsi_buy
        else:
            touch = dataframe["close"] <= dataframe["bb_lower"]
            rsi_ok = dataframe["rsi"] < self.rsi_buy

        dip = (
            down
            & base
            & touch
            & rsi_ok
            & (trend > self.down_entry_block)
            & (dataframe["adx"] < self.adx_max)
            & (dataframe["bb_width"] > self.width_min)
            & (dataframe["bb_width"] < self.width_max)
            & (dataframe["ema_slope_1h"] > -0.004)
            & (dataframe["close"] > dataframe["ema50_1h"] * 0.97)
        )

        dataframe.loc[dip, ["enter_long", "enter_tag"]] = (1, "dip_down")
        dataframe.loc[mom, ["enter_long", "enter_tag"]] = (1, "mom_up")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> bool:
        closed = Trade.get_trades_proxy(pair=pair, is_open=False)
        last_close = None
        for t in closed:
            cd = t.close_date_utc
            if cd is not None and (last_close is None or cd > last_close):
                last_close = cd
        if last_close is not None and current_time - last_close < timedelta(hours=self.cooldown_hours):
            return False
        return True

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        if entry_tag == "mom_up":
            stake = self.stake_up_usdt
        else:
            stake = self.stake_down_usdt

        # 遵守交易所最小和最大下单金额限制
        if min_stake:
            stake = max(stake, min_stake)
        return min(stake, max_stake)

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) == 0:
            return None
        last = dataframe.iloc[-1]

        # 1. vol_drop
        if self.use_vol_drop and last["vol_3c"] >= self.sell_volume_min and last["rise_3c"] < -self.sell_drop:
            return "vol_drop"

        # 2. 持仓锁定（Hold Lock）：若在连续的几个 15 分钟周期持续强力上涨（mono_up_15m == 1），暂不平仓（让利润奔跑）
        if last["mono_up_15m"] == 1:
            return None

        # 3. 标签专属止盈
        if trade.enter_tag == "dip_down":
            if current_profit >= self.dip_quick_tp:
                return "dip_quick_tp"
            target = last["bb_mid"] + self.target_factor * (last["bb_upper"] - last["bb_mid"])
            if last["close"] >= target and current_profit >= self.exit_profit_min:
                return "boll_target"
        elif trade.enter_tag == "mom_up":
            regime_down = bool(last["trend_4h_15m"] <= self.trend_thr)
            if regime_down and current_profit >= self.exit_profit_min:
                return "regime_flip_tp"

        # 4. 动态档位 Trail lock（根据连续 N 个 15 分钟周期的走强程度动态调整 trail_start，最高至 8%）
        streak = last.get("mono_up_streak_15m", 1)  # 获取15分钟周期的连续走强强度
        
        # 动态计算档位：例如根据 streak 划分档位，streak 越高，trail_start 越高（从 1.5% 阶梯式提升至最高 8%）
        # 假设 streak 范围在 1 到 4 之间，将其映射到 [0.015, 0.08] 区间
        dynamic_trail_start = self.trail_start + (
            (min(max(streak, 1), 4) - 1) / 3.0
        ) * (self.trail_start_max - self.trail_start)

        max_rate = trade.max_rate if trade.max_rate else current_rate
        peak_profit = max_rate / trade.open_rate - 1
        if (
            peak_profit >= dynamic_trail_start
            and current_profit <= peak_profit - self.trail_giveback
            and current_profit > 0
        ):
            return "trail_lock"

        # 5. Timeout – ONLY exit if already in profit
        held_hours = (current_time - trade.open_date_utc).total_seconds() / 3600
        if current_profit > 0 and held_hours > self.timeout_hours:
            return "timeout_tp"

        # No pure loss-cutting exits remain
        return None
