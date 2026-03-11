"""
Risk Management Module
Position sizing, risk control, and portfolio management
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class RiskManager:
    def __init__(
        self,
        account_balance: float = 10000.0,
        max_daily_loss: float = 4.0,
        max_daily_profit: float = 5.0,
        risk_low_confidence: float = 0.5,
        risk_medium_confidence: float = 1.0,
        risk_high_confidence: float = 2.0,
        max_lot_size: float = 2.0,
        max_open_positions: int = 2,
        max_leverage: float = 10.0,
        same_direction_only: bool = True,
        rr_defensive: float = 0.5,
        rr_normal: float = 1.0,
        rr_strong: float = 2.0,
        rr_high: float = 3.0,
        pip_value: float = 1.0,
        spread_cost_per_microlot: float = 0.5,
        commission_per_lot: float = 6.0,
        max_spread_pips: float = 25,
        slippage_tolerance_pips: float = 10,
        consecutive_loss_reduction: float = 0.5,
        max_consecutive_losses: int = 2,
        max_correlation: float = 0.7,
    ):
        self.account_balance = account_balance
        self.max_daily_loss = max_daily_loss
        self.max_daily_profit = max_daily_profit
        self.risk_low_confidence = risk_low_confidence
        self.risk_medium_confidence = risk_medium_confidence
        self.risk_high_confidence = risk_high_confidence
        self.max_lot_size = max_lot_size
        self.max_open_positions = max_open_positions
        self.max_leverage = max_leverage
        self.same_direction_only = same_direction_only
        self.rr_defensive = rr_defensive
        self.rr_normal = rr_normal
        self.rr_strong = rr_strong
        self.rr_high = rr_high
        self.pip_value = pip_value
        self.spread_cost_per_microlot = spread_cost_per_microlot
        self.commission_per_lot = commission_per_lot
        self.max_spread_pips = max_spread_pips
        self.slippage_tolerance_pips = slippage_tolerance_pips
        self.consecutive_loss_reduction = consecutive_loss_reduction
        self.max_consecutive_losses = max_consecutive_losses
        self.max_correlation = max_correlation
        self.daily_pnl = 0.0
        self.daily_start_balance = None
        self.last_reset_date = None
        self.trades_today = 0
        self.consecutive_losses = 0
        self.risk_reduction_active = False
        logger.info(
            f"Risk manager initialized: Account=${account_balance:.2f}, "
            f"Max daily loss={max_daily_loss}% (${account_balance * max_daily_loss / 100:.2f}), "
            f"Max daily profit={max_daily_profit}% (${account_balance * max_daily_profit / 100:.2f})"
        )

    def is_trading_hours_valid(self) -> Dict:
        now = datetime.now()
        current_hour = now.hour
        current_minute = now.minute
        current_day = now.weekday()
        if current_day == 5:
            return {'ok': False, 'reason': "MARKET CLOSED - Weekend (Saturday)"}
        if current_day == 6:
            if current_hour < 23:
                return {'ok': False, 'reason': "MARKET CLOSED - Weekend (Sunday before 23:00)"}
            return {'ok': False, 'reason': "VOLATILE PERIOD - Last hour of day (23:00-23:59)"}
        if current_hour <= 1:
            return {'ok': False, 'reason': f"VOLATILE PERIOD - First 2 hours of day (00:00-01:59)"}
        if current_hour >= 23:
            return {'ok': False, 'reason': f"VOLATILE PERIOD - Last hour of day (23:00-23:59)"}
        if current_day == 4 and current_hour >= 21:
            return {'ok': False, 'reason': "MARKET CLOSING - Friday after 21:00 (market closes at 22:00)"}
        return {'ok': True, 'reason': 'Trading hours valid'}

    def get_dynamic_risk_percent(self, confidence: float) -> float:
        reduction_factor = 1.0
        if self.risk_reduction_active:
            reduction_factor = self.consecutive_loss_reduction
            logger.info(f"Risk reduction active: {reduction_factor}x multiplier")
        if confidence < 0.5:
            risk_pct = self.risk_low_confidence
        elif confidence < 0.7:
            risk_pct = self.risk_medium_confidence
        elif confidence < 0.85:
            t = (confidence - 0.7) / (0.85 - 0.7)
            risk_pct = self.risk_medium_confidence + t * (self.risk_high_confidence - self.risk_medium_confidence)
        else:
            risk_pct = self.risk_high_confidence
        risk_pct *= reduction_factor
        logger.info(f"Confidence {confidence:.2f} → Risk {risk_pct:.2f}%")
        return risk_pct

    def get_dynamic_rr_ratio(self, confidence: float) -> float:
        if confidence < 0.5:
            rr = self.rr_defensive
        elif confidence < 0.7:
            rr = self.rr_normal
        elif confidence < 0.85:
            rr = self.rr_strong
        else:
            rr = self.rr_high
        logger.info(f"Confidence {confidence:.2f} → R:R 1:{rr}")
        return rr

    def reset_daily_stats(self, current_balance: float):
        today = datetime.now().date()
        if self.last_reset_date != today:
            self.daily_pnl = 0.0
            self.daily_start_balance = current_balance
            self.last_reset_date = today
            self.trades_today = 0
            logger.info(f"Daily stats reset - Starting balance: ${current_balance:.2f}")

    def check_daily_risk_limit(self, current_balance: float) -> Dict:
        if self.daily_start_balance is None:
            self.daily_start_balance = current_balance
            return {'ok': True, 'reason': "First check of the day", 'daily_loss': 0.0, 'daily_loss_pct': 0.0}
        daily_loss = self.daily_start_balance - current_balance
        daily_loss_pct = (daily_loss / self.daily_start_balance) * 100
        daily_profit = current_balance - self.daily_start_balance
        daily_profit_pct = (daily_profit / self.daily_start_balance) * 100
        max_loss_amount = self.daily_start_balance * (self.max_daily_loss / 100)
        if daily_loss >= max_loss_amount:
            logger.error(f"🚨 DAILY LOSS LIMIT HIT: ${daily_loss:.2f} ({daily_loss_pct:.2f}%)")
            return {'ok': False, 'reason': f"Daily loss limit exceeded", 'daily_loss': daily_loss, 'daily_loss_pct': daily_loss_pct}
        max_profit_amount = self.daily_start_balance * (self.max_daily_profit / 100)
        if daily_profit >= max_profit_amount:
            logger.info(f"🎯 DAILY PROFIT TARGET HIT: ${daily_profit:.2f} ({daily_profit_pct:.2f}%)")
            return {'ok': False, 'reason': f"Daily profit target reached", 'daily_profit': daily_profit, 'daily_profit_pct': daily_profit_pct}
        return {'ok': True, 'reason': "Within daily limits", 'daily_loss': daily_loss, 'daily_loss_pct': daily_loss_pct}

    def calculate_position_size(self, account_balance: float, entry_price: float, stop_loss: float,
                                confidence: float, symbol_info: Dict) -> Dict:
        try:
            risk_pct = self.get_dynamic_risk_percent(confidence)
            risk_amount = account_balance * (risk_pct / 100)
            sl_distance = abs(entry_price - stop_loss)
            if sl_distance == 0:
                return {'ok': False, 'reason': "Stop loss cannot equal entry price"}
            point = symbol_info['point']
            contract_size = symbol_info['contract_size']
            volume_min = symbol_info['volume_min']
            volume_max = symbol_info['volume_max']
            volume_step = symbol_info['volume_step']
            sl_pips = sl_distance / (point * 10)
            volume = risk_amount / (sl_pips * self.pip_value)
            volume = round(volume / volume_step) * volume_step
            if volume > self.max_lot_size:
                logger.warning(f"Volume {volume:.2f} exceeds max {self.max_lot_size}, capping")
                volume = self.max_lot_size
            volume = max(volume_min, min(volume_max, volume))
            spread_cost = volume * 100 * self.spread_cost_per_microlot
            commission_cost = volume * self.commission_per_lot
            total_cost = spread_cost + commission_cost
            actual_risk = (volume * sl_pips * self.pip_value) + total_cost
            actual_risk_pct = (actual_risk / account_balance) * 100
            return {
                'volume': volume,
                'risk_amount': volume * sl_pips * self.pip_value,
                'total_cost': total_cost,
                'risk_percent': actual_risk_pct,
                'stop_loss_pips': sl_pips,
                'confidence': confidence,
                'spread_cost': spread_cost,
                'commission_cost': commission_cost,
                'ok': True,
                'reason': None
            }
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return {'ok': False, 'reason': str(e)}

    def validate_spread(self, current_spread_pips: float) -> Dict:
        if current_spread_pips > self.max_spread_pips:
            return {'ok': False, 'reason': f"Spread {current_spread_pips:.1f} pips exceeds max {self.max_spread_pips} pips"}
        return {'ok': True, 'reason': f"Spread acceptable"}

    def validate_trade(self, signal: Dict, account_info: Dict, open_positions: list, current_spread_pips: float = 0) -> Dict:
        self.reset_daily_stats(account_info['balance'])
        if signal['signal'] == 'HOLD':
            return {'approved': False, 'reason': "No trading signal"}
        hours_check = self.is_trading_hours_valid()
        if not hours_check['ok']:
            return {'approved': False, 'reason': hours_check['reason']}
        daily_check = self.check_daily_risk_limit(account_info['equity'])
        if not daily_check['ok']:
            return {'approved': False, 'reason': daily_check['reason']}
        if current_spread_pips > 0:
            spread_check = self.validate_spread(current_spread_pips)
            if not spread_check['ok']:
                return {'approved': False, 'reason': spread_check['reason']}
        if len(open_positions) >= self.max_open_positions:
            return {'approved': False, 'reason': f"Max positions reached: {len(open_positions)}/{self.max_open_positions}"}
        if self.same_direction_only and len(open_positions) > 0:
            existing_direction = open_positions[0]['type']
            new_direction = signal['signal']
            if existing_direction != new_direction:
                return {'approved': False, 'reason': f"Direction mismatch: existing={existing_direction}, new={new_direction}. Close existing trades first."}
        confidence = signal.get('confidence', 0)
        min_rr = self.get_dynamic_rr_ratio(confidence)
        if signal.get('reward_risk_ratio', 0) < min_rr:
            return {'approved': False, 'reason': f"R:R {signal.get('reward_risk_ratio', 0):.2f} < {min_rr} (conf={confidence:.2f})"}
        if confidence < 0.30:
            return {'approved': False, 'reason': f"Confidence too low: {confidence:.2f} < 0.30"}
        current_leverage = account_info['equity'] / account_info['balance'] if account_info['balance'] > 0 else 1.0
        if current_leverage >= self.max_leverage:
            return {'approved': False, 'reason': f"Max leverage reached: {current_leverage:.1f}x"}
        return {'approved': True, 'reason': "All risk checks passed"}

    def should_close_opposite_positions(self, open_positions: list, new_signal_direction: str) -> Dict:
        if not self.same_direction_only or len(open_positions) == 0:
            return {'should_close': False, 'positions_to_close': [], 'reason': "No opposite positions"}
        opposite_positions = []
        for pos in open_positions:
            if pos['type'] != new_signal_direction:
                opposite_positions.append(pos['ticket'])
        if opposite_positions:
            return {'should_close': True, 'positions_to_close': opposite_positions,
                    'reason': f"Close {len(opposite_positions)} opposite position(s)"}
        return {'should_close': False, 'positions_to_close': [], 'reason': "All positions same direction"}

    def should_close_position(self, position: Dict, current_price: float, prediction: Dict) -> Dict:
        pos_type = position['type']
        profit = position.get('profit', 0)
        pred_direction = prediction.get('direction', 'NEUTRAL')
        pred_confidence = prediction.get('confidence', 0)
        predicted_move = abs(prediction.get('move_pct', 0))
        is_opposite_direction = (
            (pos_type == 'BUY' and pred_direction == 'DOWN') or
            (pos_type == 'SELL' and pred_direction == 'UP')
        )
        if not is_opposite_direction:
            return {'should_close': False, 'reason': "Prediction aligns with position"}
        if profit >= 200:
            logger.info(f"BIG WINNER ${profit:.2f} - PROTECTED")
            return {'should_close': False, 'reason': f"BIG WINNER ${profit:.2f} - PROTECTED"}
        if profit < 0:
            return {'should_close': True, 'reason': f"Cutting loss ${profit:.2f} on reversal"}
        if 100 <= profit < 200:
            if pred_confidence >= 0.75 and predicted_move >= 0.30:
                return {'should_close': True, 'reason': f"Strong reversal: ${profit:.2f}, conf {pred_confidence:.2f}"}
            else:
                return {'should_close': False, 'reason': f"Reversal not strong enough for ${profit:.2f} winner"}
        if 50 <= profit < 100:
            if (pred_confidence >= 0.75 and predicted_move >= 0.15) or (pred_confidence >= 0.65 and predicted_move >= 0.30):
                return {'should_close': True, 'reason': f"Medium reversal: ${profit:.2f}"}
            else:
                return {'should_close': False, 'reason': f"Weak reversal for ${profit:.2f} winner"}
        if 0 < profit < 50:
            if pred_confidence >= 0.60:
                return {'should_close': True, 'reason': f"Taking tiny profit ${profit:.2f} on reversal"}
            else:
                return {'should_close': False, 'reason': f"Reversal too weak for ${profit:.2f} winner"}
        return {'should_close': False, 'reason': "Reversal criteria not met"}

    def update_daily_pnl(self, trade_pnl: float, was_winner: bool):
        self.trades_today += 1
        if was_winner:
            if self.consecutive_losses > 0:
                logger.info(f"✅ Win breaks losing streak of {self.consecutive_losses}")
            self.consecutive_losses = 0
            self.risk_reduction_active = False
        else:
            self.consecutive_losses += 1
            logger.warning(f"❌ Loss #{self.consecutive_losses} in a row")
            if self.consecutive_losses >= self.max_consecutive_losses:
                self.risk_reduction_active = True
                logger.warning(f"🚨 RISK REDUCTION ACTIVE: reducing risk by {(1 - self.consecutive_loss_reduction) * 100:.0f}%")
        logger.info(f"Daily P&L: ${self.daily_pnl:.2f} | Trades today: {self.trades_today}")

    def close_all_positions_for_protection(self, mt5_connector) -> int:
        logger.error("🚨 CLOSING ALL POSITIONS - DAILY LOSS LIMIT HIT")
        positions = mt5_connector.get_open_positions()
        closed_count = 0
        for pos in positions:
            ticket = pos['ticket']
            logger.info(f"Closing position #{ticket}...")
            result = mt5_connector.close_position(ticket)
            if result and result.get('success'):
                closed_count += 1
                logger.info(f"✓ Position #{ticket} closed")
            else:
                logger.error(f"✗ Failed to close position #{ticket}")
        logger.info(f"Closed {closed_count}/{len(positions)} positions")
        return closed_count

    def get_risk_report(self, account_info: Dict, open_positions: list) -> Dict:
        balance = account_info['balance']
        equity = account_info['equity']
        total_exposure = sum(pos['volume'] * pos['price_current'] for pos in open_positions)
        current_leverage = total_exposure / equity if equity > 0 else 0
        if self.daily_start_balance:
            daily_loss = self.daily_start_balance - balance
            daily_risk_used = (daily_loss / self.daily_start_balance) * 100
        else:
            daily_risk_used = 0
        return {
            'open_positions': len(open_positions),
            'max_positions': self.max_open_positions,
            'current_leverage': current_leverage,
            'max_leverage': self.max_leverage,
            'daily_risk_used': daily_risk_used,
            'daily_risk_limit': self.max_daily_loss,
            'daily_pnl': self.daily_pnl,
            'trades_today': self.trades_today,
            'can_trade': (len(open_positions) < self.max_open_positions and
                          daily_risk_used < self.max_daily_loss and
                          current_leverage < self.max_leverage)
        }