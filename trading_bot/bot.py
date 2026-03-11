"""
Main Trading Bot Orchestrator
Coordinates all components and executes trading loop
"""
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional
import logging
import traceback
import json
import MetaTrader5 as mt5
import os
import sys
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.text import Text
from mt5_connector import MT5Connection
from model_predictor import ModelPredictor
from strategy import TradingStrategy
from risk_manager import RiskManager
from trade_logger import TradeLogger

console = Console(force_terminal=True, legacy_windows=False)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('bot.log', encoding='utf-8')]
)
logger = logging.getLogger(__name__)

TEST_MODE = False
TIMEFRAME_MAP = {
    '1m': mt5.TIMEFRAME_M1,
    '5m': mt5.TIMEFRAME_M5,
    '15m': mt5.TIMEFRAME_M15,
    '30m': mt5.TIMEFRAME_M30,
    '1h': mt5.TIMEFRAME_H1,
    '4h': mt5.TIMEFRAME_H4,
    '1d': mt5.TIMEFRAME_D1,
}

class TradingBot:
    def __init__(self, symbol: str = "XAUUSD", timeframe: str = "15m",
                 model_checkpoint: str = None, scaler_path: str = None, manifest_path: str = None,
                 strategy_config: Dict = None, risk_config: Dict = None, mt5_config: Dict = None,
                 update_interval: int = 60):
        self.symbol = symbol
        self.timeframe_str = timeframe
        self.timeframe = TIMEFRAME_MAP.get(timeframe, mt5.TIMEFRAME_M15)
        self.update_interval = update_interval
        self.running = False
        self.iteration = 0
        self.last_prediction = None
        self.last_signal = None
        self.stats = {'total_trades': 0, 'wins': 0, 'losses': 0, 'total_profit': 0.0}
        self.active_trades = {}
        self.logger = logger  # instance logger

        os.system('cls' if os.name == 'nt' else 'clear')
        self._show_startup_banner()

        with Progress(SpinnerColumn(), TextColumn("[cyan]{task.description}"), console=console) as progress:
            task = progress.add_task("[cyan]Connecting to MetaTrader 5...", total=None)
            self.mt5 = MT5Connection(**(mt5_config or {}))
            if not self.mt5.connect():
                console.print("[red]✗ Failed to connect to MT5[/red]")
                raise ConnectionError("Failed to connect to MT5")
            progress.update(task, completed=True)
            console.print("[green]✓ Connected to MT5[/green]")

            task = progress.add_task(f"[cyan]Initializing {symbol}...", total=None)
            if not self.mt5.initialize_symbol(symbol):
                console.print(f"[red]✗ Failed to initialize {symbol}[/red]")
                raise ConnectionError(f"Failed to initialize symbol {symbol}")
            progress.update(task, completed=True)
            console.print(f"[green]✓ Symbol {symbol} ready[/green]")

            task = progress.add_task("[cyan]Loading TFT model...", total=None)
            self.predictor = ModelPredictor(
                checkpoint_path=model_checkpoint,
                scaler_path=scaler_path,
                manifest_path=manifest_path
            )
            progress.update(task, completed=True)
            console.print(f"[green]+ Model loaded[/green]")

            task = progress.add_task("[cyan]Initializing risk manager...", total=None)
            self.risk_manager = RiskManager(**(risk_config or {}))
            progress.update(task, completed=True)
            console.print(f"[green]+ Risk manager ready[/green]")

            task = progress.add_task("[cyan]Initializing strategy...", total=None)
            if strategy_config:
                strategy_config['risk_manager'] = self.risk_manager
            else:
                strategy_config = {'risk_manager': self.risk_manager}
            self.strategy = TradingStrategy(**strategy_config)
            progress.update(task, completed=True)
            console.print(f"[green]+ Strategy initialized[/green]")

            task = progress.add_task("[cyan]Initializing trade logger...", total=None)
            trade_log_config = (risk_config or {}).get('trade_log_file', 'trading_bot/trade_log.csv')
            enable_logging = (risk_config or {}).get('enable_trade_logging', True)
            self.trade_logger = TradeLogger(trade_log_config) if enable_logging else None
            progress.update(task, completed=True)
            if enable_logging:
                console.print(f"[green]+ Trade logger active: {trade_log_config}[/green]")
            else:
                console.print(f"[yellow]- Trade logging disabled[/yellow]")

        console.print("\n[bold green]" + "="*60 + "[/bold green]")
        console.print("[bold green]           TRADING BOT READY[/bold green]")
        console.print("[bold green]" + "="*60 + "[/bold green]\n")

    def _show_startup_banner(self):
        console.print("\n[bold cyan]" + "="*60 + "[/bold cyan]")
        console.print("[bold cyan]        AI-POWERED TRADING BOT[/bold cyan]")
        console.print("[bold cyan]" + "="*60 + "[/bold cyan]")
        console.print(f"[white]Symbol:[/white] [cyan]{self.symbol}[/cyan]")
        console.print(f"[white]Timeframe:[/white] [cyan]{self.timeframe_str}[/cyan]")
        console.print(f"[white]Update Cycle:[/white] [cyan]{self.update_interval}s[/cyan]")
        console.print(f"[white]Model:[/white] [green]Temporal Fusion Transformer[/green]")
        console.print("[bold cyan]" + "="*60 + "[/bold cyan]")
        console.print("[dim]Press Ctrl+C to stop[/dim]\n")

    def run(self):
        self.running = True
        try:
            while self.running:
                self.iteration += 1
                loop_start = time.time()
                self._show_iteration_header()
                try:
                    with Progress(
                        SpinnerColumn(),
                        TextColumn("[bold blue]{task.description}"),
                        BarColumn(bar_width=40),
                        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                        console=console
                    ) as progress:
                        main_task = progress.add_task("[cyan]Processing cycle...", total=100)
                        self._execute_cycle(progress, main_task)
                        progress.update(main_task, completed=100)
                except Exception as e:
                    console.print(f"[red]✗ Error: {str(e)}[/red]")
                    self.logger.error(f"Error in bot cycle: {e}")
                    self.logger.error(traceback.format_exc())
                elapsed = time.time() - loop_start
                sleep_time = max(0, self.update_interval - elapsed)
                console.print(f"\n[dim]Cycle completed in {elapsed:.2f}s[/dim]")
                if sleep_time > 0:
                    with Progress(
                        TextColumn("[bold yellow]Next update in:"),
                        BarColumn(bar_width=40, complete_style="yellow"),
                        TextColumn("[bold]{task.fields[time_left]:.1f}s"),
                        console=console, transient=True
                    ) as progress:
                        task = progress.add_task("waiting", total=sleep_time, time_left=sleep_time)
                        for i in range(int(sleep_time * 10)):
                            time.sleep(0.1)
                            remaining = sleep_time - (i * 0.1)
                            progress.update(task, completed=i * 0.1, time_left=remaining)
                        progress.update(task, completed=sleep_time, time_left=0)
                console.print("\n")
        except KeyboardInterrupt:
            console.print("\n[yellow]⚠️  Keyboard interrupt received[/yellow]")
        finally:
            self.stop()

    def _show_iteration_header(self):
        console.print("\n[bold cyan]" + "═" * 70 + "[/bold cyan]")
        console.print(f"[bold white]  Iteration #{self.iteration}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}[/bold white]")
        console.print("[bold cyan]" + "═" * 70 + "[/bold cyan]\n")

    def _execute_cycle(self, progress=None, main_task=None):
        def update_progress(value, description=None):
            if progress and main_task is not None:
                progress.update(main_task, completed=value, description=description or "Processing...")
        update_progress(10, "[cyan]Fetching account info...")
        account_info = self.mt5.get_account_info()
        if not account_info:
            console.print("[red]✗ Failed to get account info[/red]")
            return
        update_progress(20, "[cyan]Checking risk limits...")
        daily_check = self.risk_manager.check_daily_risk_limit(account_info['equity'])
        if not daily_check['ok']:
            console.print(f"[red]🚨 {daily_check['reason']}[/red]")
            console.print("[red]Closing all positions...[/red]")
            self.risk_manager.close_all_positions_for_protection(self.mt5)
            return
        update_progress(30, "[cyan]Fetching open positions...")
        open_positions = self.mt5.get_open_positions(self.symbol)
        update_progress(40, "[cyan]Getting market info...")
        symbol_info = self.mt5.get_symbol_info(self.symbol)
        spread_pips = symbol_info.get('spread', 0) / 10 if symbol_info else 0
        update_progress(50, "[cyan]Fetching market data (200 bars)...")
        market_data = self.mt5.get_latest_bars(symbol=self.symbol, timeframe=self.timeframe, count=200)
        if market_data is None or len(market_data) < 128:
            console.print(f"[red]✗ Insufficient data: {len(market_data) if market_data is not None else 0} bars (need 128+)[/red]")
            return
        current_price = market_data['close'].iloc[-1]
        update_progress(70, "[cyan]Running AI prediction...")
        try:
            prediction = self.predictor.predict(market_data)
            self.last_prediction = prediction
            self._test_mode_active = False
            if TEST_MODE and self.iteration % 3 == 1:
                signal_count = (self.iteration // 3)
                is_buy_signal = (signal_count % 2 == 0)
                if is_buy_signal:
                    self.logger.info("TEST MODE: Injecting fake BUY signal")
                    prediction = {
                        'move_pct': 0.25, 'direction': 'UP', 'confidence': 0.75,
                        'q50': current_price * 1.0025, 'q10': current_price * 0.999,
                        'q90': current_price * 1.005, 'current_price': current_price,
                        'ok': True
                    }
                else:
                    self.logger.info("TEST MODE: Injecting fake SELL signal")
                    prediction = {
                        'move_pct': 0.25, 'direction': 'DOWN', 'confidence': 0.75,
                        'q50': current_price * 0.9975, 'q10': current_price * 0.995,
                        'q90': current_price * 1.001, 'current_price': current_price,
                        'ok': True
                    }
                console.print("[yellow]⚠️  TEST MODE: Fake signal injected[/yellow]")
                self._test_mode_active = True
        except Exception as e:
            console.print(f"[red]✗ Prediction error: {str(e)}[/red]")
            self.logger.error(f"Prediction error: {e}")
            return
        update_progress(85, "[cyan]Generating trading signal...")
        signal = self.strategy.generate_signal(prediction)
        self.last_signal = signal
        update_progress(95, "[cyan]Updating dashboard...")
        self._display_dashboard(account_info, open_positions, current_price, spread_pips, prediction, signal, daily_check)
        if len(open_positions) < self.risk_manager.max_open_positions:
            if signal['signal'] != 'HOLD':
                self._check_new_trade(prediction, account_info, open_positions, spread_pips)
        if open_positions:
            self._manage_open_positions(open_positions, current_price, prediction)

    def _display_dashboard(self, account_info, positions, price, spread, prediction, signal, daily_check):
        table = Table(show_header=False, border_style="cyan", padding=(0, 1))
        table.add_column("Item", style="bold white", width=20)
        table.add_column("Value", style="cyan")
        equity_color = "green" if account_info['equity'] >= account_info['balance'] else "red"
        table.add_row("[bold yellow]ACCOUNT[/bold yellow]", "")
        table.add_row("  Balance", f"[white]${account_info['balance']:,.2f}[/white]")
        table.add_row("  Equity", f"[{equity_color}]${account_info['equity']:,.2f}[/{equity_color}]")
        table.add_row("  P&L", f"[{equity_color}]{account_info['profit']:+,.2f}[/{equity_color}]")
        table.add_row("  Free Margin", f"[white]${account_info['free_margin']:,.2f}[/white]")
        daily_loss_pct = daily_check.get('daily_loss_pct', 0)
        daily_color = "red" if daily_loss_pct > 2 else "yellow" if daily_loss_pct > 1 else "green"
        table.add_row("", "")
        table.add_row("[bold yellow]DAILY RISK[/bold yellow]", "")
        table.add_row("  Daily Loss", f"[{daily_color}]${daily_check.get('daily_loss', 0):.2f} ({daily_loss_pct:.2f}%)[/{daily_color}]")
        table.add_row("", "")
        table.add_row(f"[bold yellow]MARKET ({self.symbol})[/bold yellow]", "")
        table.add_row("  Current Price", f"[white]${price:,.2f}[/white]")
        table.add_row("  Spread", f"[white]{spread:.1f} pips[/white]")
        table.add_row("  Open Positions", f"[cyan]{len(positions)}[/cyan]")
        if prediction and prediction.get('ok', False):
            direction_color = "green" if prediction['direction'] == 'UP' else "red" if prediction['direction'] == 'DOWN' else "yellow"
            conf_color = "green" if prediction['confidence'] >= 0.7 else "yellow" if prediction['confidence'] >= 0.5 else "red"
            table.add_row("", "")
            table.add_row("[bold yellow]AI PREDICTION[/bold yellow]", "")
            table.add_row("  Direction", f"[{direction_color}]{prediction['direction']}[/{direction_color}]")
            table.add_row("  Confidence", f"[{conf_color}]{prediction['confidence']:.2%}[/{conf_color}]")
            table.add_row("  Expected Move", f"[white]{prediction['move_pct']:+.2f}%[/white]")
            table.add_row("  Target (q50)", f"[cyan]${prediction['q50']:,.2f}[/cyan]")
            table.add_row("  Range", f"[dim]${prediction['q10']:,.2f} - ${prediction['q90']:,.2f}[/dim]")
        else:
            table.add_row("", "")
            table.add_row("[bold yellow]AI PREDICTION[/bold yellow]", "")
            table.add_row("  Status", f"[red]✗ Error: {prediction.get('reason', 'Unknown error')}[/red]")
        if signal and signal.get('signal'):
            signal_color = "green" if signal['signal'] == 'BUY' else "red" if signal['signal'] == 'SELL' else "yellow"
            table.add_row("", "")
            table.add_row("[bold yellow]SIGNAL[/bold yellow]", "")
            table.add_row("  Action", f"[{signal_color}]{signal['signal']}[/{signal_color}]")
            table.add_row("  Reason", f"[dim]{signal.get('reason', 'N/A')[:40]}[/dim]")
        console.print("\n[bold cyan]" + "="*70 + "[/bold cyan]")
        console.print(f"[bold white]Trading Dashboard - Iteration #{self.iteration}[/bold white]")
        console.print("[bold cyan]" + "="*70 + "[/bold cyan]")
        console.print(table)

    def _manage_open_positions(self, positions: list, current_price: float, prediction: Dict):
        for pos in positions:
            ticket = pos['ticket']
            pos_type = pos['type']
            profit = pos['profit']
            self.logger.info(f"Position #{ticket} ({pos_type}): ${profit:.2f} profit")
            close_decision = self.risk_manager.should_close_position(pos, current_price, prediction)
            if close_decision['should_close']:
                self.logger.info(f"Closing position: {close_decision['reason']}")
                result = self.mt5.close_position(ticket)
                if result and result.get('success'):
                    self.logger.info(f"✓ Position closed successfully")
                    was_winner = profit > 0
                    self.risk_manager.update_daily_pnl(profit, was_winner)
                    if self.trade_logger:
                        account_info = self.mt5.get_account_info()
                        if ticket in self.active_trades:
                            trade_id = self.active_trades[ticket]['trade_id']
                            entry_time = self.active_trades[ticket]['entry_time']
                            duration_minutes = (datetime.now() - entry_time).total_seconds() / 60
                            del self.active_trades[ticket]
                        else:
                            trade_id = f"{self.symbol}_{ticket}_UNKNOWN"
                            duration_minutes = None
                        self.trade_logger.log_trade_close(
                            trade_id=trade_id, ticket=ticket, exit_price=result.get('exit_price', 0),
                            pips=result.get('pips', 0), profit_loss=result.get('profit', 0),
                            balance_after=account_info.get('balance', 0),
                            close_reason=close_decision.get('reason', 'UNKNOWN'),
                            duration_minutes=duration_minutes, slippage=None, notes=""
                        )
                continue
            mgmt_action = self.strategy.manage_position(pos, current_price, prediction)
            if mgmt_action['action'] == 'CLOSE_FULL':
                self.logger.info(f"Strategy says close: {mgmt_action['reason']}")
                result = self.mt5.close_position(ticket)
                if result and result.get('success'):
                    self.logger.info(f"✓ Position closed")
                    was_winner = profit > 0
                    self.risk_manager.update_daily_pnl(profit, was_winner)
                    if self.trade_logger:
                        account_info = self.mt5.get_account_info()
                        if ticket in self.active_trades:
                            trade_id = self.active_trades[ticket]['trade_id']
                            entry_time = self.active_trades[ticket]['entry_time']
                            duration_minutes = (datetime.now() - entry_time).total_seconds() / 60
                            del self.active_trades[ticket]
                        else:
                            trade_id = f"{self.symbol}_{ticket}_UNKNOWN"
                            duration_minutes = None
                        self.trade_logger.log_trade_close(
                            trade_id=trade_id, ticket=ticket, exit_price=result.get('exit_price', 0),
                            pips=result.get('pips', 0), profit_loss=result.get('profit', 0),
                            balance_after=account_info.get('balance', 0),
                            close_reason=mgmt_action.get('reason', 'STRATEGY'),
                            duration_minutes=duration_minutes, slippage=None, notes=""
                        )
            elif mgmt_action['action'] == 'CLOSE_PARTIAL':
                self.logger.info(f"Partial close: {mgmt_action['reason']} (not implemented)")
            elif mgmt_action['action'] == 'TRAIL_STOP':
                self.logger.info(f"Trailing stop: {mgmt_action['reason']} (not implemented)")
            else:
                self.logger.info(f"Hold position: {mgmt_action['reason']}")

    def _check_new_trade(self, prediction: Dict, account_info: Dict, open_positions: list, spread_pips: float = 0):
        signal = self.last_signal
        if signal['signal'] == 'HOLD':
            return
        close_check = self.risk_manager.should_close_opposite_positions(open_positions, signal['signal'])
        if close_check['should_close']:
            console.print(f"[yellow]⚠  {close_check['reason']}[/yellow]")
            console.print(f"[yellow]   Closing {len(close_check['positions_to_close'])} opposite position(s)...[/yellow]")
            for ticket in close_check['positions_to_close']:
                self.logger.info(f"Closing opposite position {ticket}")
                result = self.mt5.close_position(ticket)
                if result and result.get('success'):
                    console.print(f"[green]✓ Closed position {ticket}[/green]")
                    profit = result.get('profit', 0)
                    was_winner = profit > 0
                    self.risk_manager.update_daily_pnl(profit, was_winner)
                    if self.trade_logger:
                        account_info_updated = self.mt5.get_account_info()
                        if ticket in self.active_trades:
                            trade_id = self.active_trades[ticket]['trade_id']
                            entry_time = self.active_trades[ticket]['entry_time']
                            duration_minutes = (datetime.now() - entry_time).total_seconds() / 60
                            del self.active_trades[ticket]
                        else:
                            trade_id = f"{self.symbol}_{ticket}_UNKNOWN"
                            duration_minutes = None
                        self.trade_logger.log_trade_close(
                            trade_id=trade_id, ticket=ticket, exit_price=result.get('exit_price', 0),
                            pips=result.get('pips', 0), profit_loss=result.get('profit', 0),
                            balance_after=account_info_updated.get('balance', 0),
                            close_reason="DIRECTION_CHANGE", duration_minutes=duration_minutes,
                            slippage=None, notes="Closed for opposite direction trade"
                        )
                else:
                    console.print(f"[red]✗ Failed to close position {ticket}[/red]")
                    self.logger.error(f"Failed to close opposite position {ticket}")
                    return
            # Refresh account info and positions after closing
            account_info = self.mt5.get_account_info()
            open_positions = self.mt5.get_open_positions(self.symbol)
        validation = self.risk_manager.validate_trade(signal, account_info, open_positions, spread_pips)
        if not validation['approved']:
            console.print(f"[yellow]⚠  Trade rejected: {validation['reason']}[/yellow]")
            return
        symbol_info = self.mt5.get_symbol_info(self.symbol)
        if not symbol_info:
            console.print("[red]✗ Failed to get symbol info[/red]")
            return
        position_size = self.risk_manager.calculate_position_size(
            account_balance=account_info['balance'],
            entry_price=signal['entry_price'],
            stop_loss=signal['stop_loss'],
            confidence=signal['confidence'],
            symbol_info=symbol_info
        )
        if not position_size['ok']:
            console.print(f"[red]✗ Position sizing failed: {position_size.get('reason', 'Unknown')}[/red]")
            return
        volume = position_size['volume']
        console.print("\n[bold green]" + "="*60 + "[/bold green]")
        console.print("[bold white]EXECUTING TRADE[/bold white]")
        console.print("[bold green]" + "="*60 + "[/bold green]")
        trade_table = Table(show_header=False, border_style="green")
        trade_table.add_column("Item", style="bold white")
        trade_table.add_column("Value", style="cyan")
        signal_color = "green" if signal['signal'] == 'BUY' else "red"
        trade_table.add_row("Action", f"[{signal_color}]{signal['signal']}[/{signal_color}]")
        trade_table.add_row("Entry Price", f"${signal['entry_price']:,.2f}")
        trade_table.add_row("Stop Loss", f"${signal['stop_loss']:,.2f}")
        trade_table.add_row("Take Profit", f"${signal['take_profit']:,.2f}")
        trade_table.add_row("Volume", f"{volume:.2f} lots")
        trade_table.add_row("Risk Amount", f"${position_size['risk_amount']:.2f}")
        trade_table.add_row("Risk %", f"{position_size['risk_percent']:.2f}%")
        trade_table.add_row("R:R Ratio", f"1:{signal['reward_risk_ratio']:.2f}")
        trade_table.add_row("Confidence", f"{signal['confidence']:.2%}")
        console.print(trade_table)
        order_result = self.mt5.send_order(
            symbol=self.symbol,
            order_type=signal['signal'],
            volume=volume,
            price=signal['entry_price'],
            sl=signal['stop_loss'],
            tp=signal['take_profit'],
            comment=f"TFT_{signal['confidence']:.2f}"
        )
        if order_result is not None and order_result.get('retcode', 0) == 10009:
            ticket = order_result.get('order', 0)
            console.print(f"[bold green]✅ Trade executed successfully! Ticket: {ticket}[/bold green]\n")
            self.stats['total_trades'] += 1
            if self.trade_logger:
                trade_id = f"{self.symbol}_{ticket}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                self.active_trades[ticket] = {'trade_id': trade_id, 'entry_time': datetime.now()}
                self.trade_logger.log_trade_open(
                    trade_id=trade_id, ticket=ticket, symbol=self.symbol, action=signal['signal'],
                    volume=volume, entry_price=signal['entry_price'], stop_loss=signal['stop_loss'],
                    take_profit=signal['take_profit'],
                    ai_prediction={
                        'direction': prediction.get('direction', ''),
                        'confidence': signal['confidence'],
                        'move_pct': prediction.get('move_pct', 0),
                        'q10': prediction.get('q10', 0),
                        'q50': prediction.get('q50', 0),
                        'q90': prediction.get('q90', 0)
                    },
                    risk_details={
                        'risk_amount': position_size['risk_amount'],
                        'risk_percent': position_size['risk_percent'],
                        'rr_ratio': signal['reward_risk_ratio']
                    },
                    balance=account_info['balance'],
                    equity=account_info['equity'],
                    spread=spread_pips,
                    notes="TEST_MODE" if hasattr(self, '_test_mode_active') and self._test_mode_active else ""
                )
        else:
            error_msg = order_result.get('comment', 'Unknown error') if order_result else 'No response from MT5'
            console.print(f"[bold red]❌ Trade failed: {error_msg}[/bold red]\n")
            return
        self.logger.info(f"Position size: {volume:.2f} lots | Risk: ${position_size['risk_amount']:.2f} ({position_size['risk_percent']:.2f}%) | Confidence: {position_size['confidence']:.2f}")

    def stop(self):
        console.print("\n")
        console.print("[bold yellow]" + "═" * 70 + "[/bold yellow]")
        console.print("[bold yellow]           Stopping Trading Bot[/bold yellow]")
        console.print("[bold yellow]" + "=" * 70 + "[/bold yellow]")
        self.running = False
        console.print("\n[bold yellow]SESSION SUMMARY[/bold yellow]")
        summary_table = Table(show_header=False, border_style="yellow")
        summary_table.add_column("Metric", style="bold white")
        summary_table.add_column("Value", style="cyan")
        summary_table.add_row("Total Iterations", str(self.iteration))
        summary_table.add_row("Total Trades", str(self.stats['total_trades']))
        summary_table.add_row("Wins", f"[green]{self.stats['wins']}[/green]")
        summary_table.add_row("Losses", f"[red]{self.stats['losses']}[/red]")
        win_rate = (self.stats['wins'] / self.stats['total_trades'] * 100) if self.stats['total_trades'] > 0 else 0
        summary_table.add_row("Win Rate", f"{win_rate:.1f}%")
        console.print(summary_table)
        if self.trade_logger:
            console.print("\n[bold cyan]TRADE LOG STATISTICS[/bold cyan]")
            log_stats = self.trade_logger.get_statistics()
            if log_stats.get('total_trades', 0) > 0:
                log_table = Table(show_header=False, border_style="cyan")
                log_table.add_column("Metric", style="bold white")
                log_table.add_column("Value", style="cyan")
                log_table.add_row("Total Logged", str(log_stats['total_trades']))
                log_table.add_row("Wins", f"[green]{log_stats['wins']}[/green]")
                log_table.add_row("Losses", f"[red]{log_stats['losses']}[/red]")
                log_table.add_row("Win Rate", f"{log_stats['win_rate']:.1f}%")
                log_table.add_row("Profit Factor", f"{log_stats['profit_factor']:.2f}")
                log_table.add_row("Avg Win", f"[green]${log_stats['avg_win']:.2f}[/green]")
                log_table.add_row("Avg Loss", f"[red]${log_stats['avg_loss']:.2f}[/red]")
                log_table.add_row("Total Profit", f"${log_stats['total_profit']:.2f}")
                console.print(log_table)
            else:
                console.print("[yellow]No completed trades in log yet[/yellow]")
        self.mt5.disconnect()
        console.print("\n[green]+ Disconnected from MT5[/green]")
        console.print("[bold green]Trading bot stopped successfully[/bold green]\n")

    def get_status(self) -> Dict:
        account_info = self.mt5.get_account_info()
        open_positions = self.mt5.get_open_positions(self.symbol)
        risk_report = self.risk_manager.get_risk_report(account_info, open_positions)
        return {
            'running': self.running,
            'iteration': self.iteration,
            'last_update': datetime.now(),
            'account': account_info,
            'open_positions': len(open_positions),
            'last_prediction': self.last_prediction,
            'last_signal': self.last_signal,
            'risk_report': risk_report
        }

def main():
    config = {
        'symbol': 'XAUUSD',
        'timeframe': '15m',
        'update_interval': 30,
        'model_checkpoint': 'artifacts/checkpoints/tft_XAUUSD_15m_128x3_final.ckpt',
        'scaler_path': None,
        'manifest_path': None,
        'strategy_config': {
            'min_confidence': 0.50,
            'min_move_pct': 0.15,
            'enable_trailing_stop': True,
            'trailing_distance_pips': 50,
            'partial_close_pct': 0.5,
            'use_time_filter': True,
            'allowed_hours': list(range(0, 24)),
        },
        'risk_config': {
            'account_balance': 10000.0,
            'max_daily_loss': 4.0,
            'risk_low_confidence': 0.5,
            'risk_medium_confidence': 1.0,
            'risk_high_confidence': 2.0,
            'max_lot_size': 2.0,
            'max_open_positions': 2,
            'max_spread_pips': 25,
            'rr_defensive': 0.5,
            'rr_normal': 1.0,
            'rr_strong': 2.0,
            'rr_high': 3.0,
            'max_consecutive_losses': 2,
            'consecutive_loss_reduction': 0.5,
        },
        'mt5_config': {
            'login': 52587216,
            'password': 'YOUR_PASSWORD',
            'server': 'ICMarketsSC-Demo',
        }
    }
    try:
        bot = TradingBot(**config)
        bot.run()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()