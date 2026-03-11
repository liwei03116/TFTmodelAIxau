"""
Trading Strategy Module
Combines model predictions with trading rules and position management
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class TradingStrategy:
    def __init__(
        self,
        min_confidence: float = 0.30,
        min_move_pct: float = 0.10,
        enable_trailing_stop: bool = True,
        trailing_distance_pips: float = 50,
        partial_close_pct: float = 0.5,
        use_time_filter: bool = True,
        allowed_hours: List[int] = None,
        risk_manager = None,
    ):
        self.min_confidence = min_confidence
        self.min_move_pct = min_move_pct
        self.enable_trailing_stop = enable_trailing_stop
        self.trailing_distance_pips = trailing_distance_pips
        self.partial_close_pct = partial_close_pct
        self.use_time_filter = use_time_filter
        self.risk_manager = risk_manager
        if allowed_hours is None:
            allowed_hours = list(range(7, 20))
        self.allowed_hours = allowed_hours
        self.last_signal_time = None
        self.min_signal_interval = timedelta(minutes=15)
        logger.info(
            f"Strategy initialized: conf>={min_confidence}, move>={min_move_pct}%, "
            f"trailing={enable_trailing_stop}, dynamic_rr={risk_manager is not None}"
        )

    def generate_signal(self, prediction: Dict) -> Dict:
        if self.use_time_filter and not self._is_trading_hours():
            return {'signal': 'HOLD', 'reason': "Outside trading hours"}
        if self.last_signal_time:
            time_since_last = datetime.now() - self.last_signal_time
            if time_since_last < self.min_signal_interval:
                return {'signal': 'HOLD', 'reason': f"Too soon after last signal ({time_since_last.seconds}s)"}
        confidence = prediction.get('confidence', 0)
        if confidence < self.min_confidence:
            return {'signal': 'HOLD', 'reason': f"Low confidence: {confidence:.2f} < {self.min_confidence}"}
        move_pct = abs(prediction.get('move_pct', 0))
        if move_pct < self.min_move_pct:
            return {'signal': 'HOLD', 'reason': f"Small predicted move: {move_pct:.2f}% < {self.min_move_pct}%"}
        direction = prediction.get('direction', 'NEUTRAL')
        if direction == 'NEUTRAL':
            return {'signal': 'HOLD', 'reason': "Neutral prediction"}
        q10 = prediction['q10']
        q50 = prediction['q50']
        q90 = prediction['q90']
        current_price = prediction['current_price']
        if self.risk_manager:
            rr_ratio = self.risk_manager.get_dynamic_rr_ratio(confidence)
        else:
            if confidence >= 0.85:
                rr_ratio = 3.0
            elif confidence >= 0.7:
                rr_ratio = 2.0
            elif confidence >= 0.5:
                rr_ratio = 1.0
            else:
                rr_ratio = 0.5
        if direction == 'UP':
            entry = current_price
            stop_loss = q10
            risk = entry - stop_loss
            if risk <= 0:
                return {'signal': 'HOLD', 'reason': "Invalid stop loss (not below entry)"}
            take_profit = entry + (risk * rr_ratio)
            take_profit_2 = take_profit + risk
            actual_rr = (take_profit - entry) / risk
            self.last_signal_time = datetime.now()
            return {
                'signal': 'BUY',
                'entry_price': entry,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'take_profit_2': take_profit_2,
                'confidence': confidence,
                'reward_risk_ratio': actual_rr,
                'reason': f"UP prediction: {move_pct:.2f}% move, {confidence:.2f} confidence, 1:{rr_ratio} R:R"
            }
        elif direction == 'DOWN':
            entry = current_price
            stop_loss = q90
            risk = stop_loss - entry
            if risk <= 0:
                return {'signal': 'HOLD', 'reason': "Invalid stop loss (not above entry)"}
            take_profit = entry - (risk * rr_ratio)
            take_profit_2 = take_profit - risk
            actual_rr = (entry - take_profit) / risk
            self.last_signal_time = datetime.now()
            return {
                'signal': 'SELL',
                'entry_price': entry,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'take_profit_2': take_profit_2,
                'confidence': confidence,
                'reward_risk_ratio': actual_rr,
                'reason': f"DOWN prediction: {move_pct:.2f}% move, {confidence:.2f} confidence, 1:{rr_ratio} R:R"
            }
        return {'signal': 'HOLD', 'reason': "Unknown direction"}

    def _verify_market_reversal(self, position: Dict, prediction: Dict, profit: float) -> Dict:
        pos_type = position['type']
        pred_direction = prediction.get('direction', 'NEUTRAL')
        pred_confidence = prediction.get('confidence', 0)
        predicted_move = prediction.get('move_pct', 0)
        if pred_direction == 'NEUTRAL':
            return {'is_reversal': False, 'confidence_level': 'NONE', 'should_exit': False, 'reason': "Prediction is NEUTRAL"}
        if (pos_type == 'BUY' and pred_direction == 'UP') or (pos_type == 'SELL' and pred_direction == 'DOWN'):
            return {'is_reversal': False, 'confidence_level': 'NONE', 'should_exit': False, 'reason': "Prediction confirms position direction"}
        high_confidence_reversal = pred_confidence >= 0.75
        medium_confidence_reversal = 0.60 <= pred_confidence < 0.75
        strong_move = abs(predicted_move) >= 0.30
        moderate_move = 0.15 <= abs(predicted_move) < 0.30
        if profit >= 200:
            return {'is_reversal': True, 'confidence_level': 'HIGH' if high_confidence_reversal else 'MEDIUM',
                    'should_exit': False, 'reason': f"BIG WINNER ${profit:.2f} - PROTECTED"}
        if profit < 0:
            return {'is_reversal': True, 'confidence_level': 'HIGH', 'should_exit': True,
                    'reason': f"CUTTING LOSS ${profit:.2f} on reversal"}
        if 100 <= profit < 200:
            if high_confidence_reversal and strong_move:
                return {'is_reversal': True, 'confidence_level': 'HIGH', 'should_exit': True,
                        'reason': f"Strong reversal: ${profit:.2f} profit"}
            else:
                return {'is_reversal': True, 'confidence_level': 'MEDIUM', 'should_exit': False,
                        'reason': f"MEDIUM WINNER ${profit:.2f} - Reversal not strong enough"}
        if 50 <= profit < 100:
            if (high_confidence_reversal and moderate_move) or (medium_confidence_reversal and strong_move):
                return {'is_reversal': True, 'confidence_level': 'MEDIUM', 'should_exit': True,
                        'reason': f"Medium reversal: ${profit:.2f} profit"}
            else:
                return {'is_reversal': True, 'confidence_level': 'LOW', 'should_exit': False,
                        'reason': f"SMALL WINNER ${profit:.2f} - Weak reversal signal"}
        if 0 < profit < 50:
            if pred_confidence >= 0.55:
                return {'is_reversal': True, 'confidence_level': 'MEDIUM', 'should_exit': True,
                        'reason': f"Tiny winner ${profit:.2f} - Taking profit on reversal"}
            else:
                return {'is_reversal': True, 'confidence_level': 'LOW', 'should_exit': False,
                        'reason': f"Tiny winner ${profit:.2f} - Reversal too weak"}
        return {'is_reversal': True, 'confidence_level': 'LOW', 'should_exit': False,
                'reason': f"Reversal detected but criteria not met"}

    def manage_position(self, position: Dict, current_price: float, prediction: Dict) -> Dict:
        pos_type = position['type']
        entry_price = position['price_open']
        current_sl = position['sl']
        current_tp = position['tp']
        volume = position['volume']
        profit = position['profit']
        reversal_check = self._verify_market_reversal(position, prediction, profit)
        if reversal_check['should_exit']:
            return {'action': 'CLOSE_FULL', 'reason': reversal_check['reason']}
        elif reversal_check['is_reversal'] and not reversal_check['should_exit']:
            logger.info(f"Reversal detected but NOT closing: {reversal_check['reason']}")
        if pos_type == 'BUY':
            if current_price >= current_tp and not position.get('tp1_closed', False):
                return {'action': 'CLOSE_PARTIAL', 'close_volume': volume * self.partial_close_pct,
                        'reason': f"First target reached: {current_price:.2f} >= {current_tp:.2f}"}
            if self.enable_trailing_stop and profit > 0:
                trailing_sl = current_price - (self.trailing_distance_pips * 0.0001)
                if trailing_sl > current_sl:
                    return {'action': 'TRAIL_STOP', 'new_stop_loss': trailing_sl,
                            'reason': f"Trailing stop: {current_sl:.5f} -> {trailing_sl:.5f}"}
        elif pos_type == 'SELL':
            if current_price <= current_tp and not position.get('tp1_closed', False):
                return {'action': 'CLOSE_PARTIAL', 'close_volume': volume * self.partial_close_pct,
                        'reason': f"First target reached: {current_price:.2f} <= {current_tp:.2f}"}
            if self.enable_trailing_stop and profit > 0:
                trailing_sl = current_price + (self.trailing_distance_pips * 0.0001)
                if trailing_sl < current_sl:
                    return {'action': 'TRAIL_STOP', 'new_stop_loss': trailing_sl,
                            'reason': f"Trailing stop: {current_sl:.5f} -> {trailing_sl:.5f}"}
        return {'action': 'HOLD', 'reason': "Position management: no action needed"}

    def _is_trading_hours(self) -> bool:
        current_hour = datetime.utcnow().hour
        return current_hour in self.allowed_hours

    def get_market_regime(self, market_data: pd.DataFrame) -> str:
        if len(market_data) < 50:
            return 'unknown'
        close = market_data['close'].values
        sma_20 = pd.Series(close).rolling(20).mean()
        sma_slope = (sma_20.iloc[-1] - sma_20.iloc[-10]) / sma_20.iloc[-10]
        high = market_data['high'].values
        low = market_data['low'].values
        tr = np.maximum(high - low, np.abs(high - np.roll(close, 1)))
        atr_20 = pd.Series(tr).rolling(20).mean().iloc[-1]
        avg_atr = pd.Series(tr).rolling(50).mean().iloc[-1]
        price_range = (close.max() - close.min()) / close.mean()
        if sma_slope > 0.02:
            return 'trending_up'
        elif sma_slope < -0.02:
            return 'trending_down'
        elif atr_20 > avg_atr * 1.5:
            return 'volatile'
        else:
            return 'ranging'

    def adjust_parameters_for_regime(self, regime: str):
        if regime in ('trending_up', 'trending_down'):
            self.min_confidence = 0.85
            self.min_move_pct = 0.12
            logger.info(f"Adjusted for {regime}: confidence={self.min_confidence}, move={self.min_move_pct}%")
        elif regime == 'ranging':
            self.min_confidence = 0.92
            self.min_move_pct = 0.18
            logger.info(f"Adjusted for {regime}: confidence={self.min_confidence}, move={self.min_move_pct}%")
        elif regime == 'volatile':
            self.min_confidence = 0.93
            self.min_move_pct = 0.20
            self.trailing_distance_pips = 75
            logger.info(f"Adjusted for {regime}: confidence={self.min_confidence}, move={self.min_move_pct}%")