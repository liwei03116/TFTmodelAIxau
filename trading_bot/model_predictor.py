"""
Model Prediction Service
Wrapper for TFT model inference with live market data
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Optional, Dict, Tuple
import logging
sys.path.append(str(Path(__file__).parent.parent))
from src.inference.api import predict_r3_quantiles

logger = logging.getLogger(__name__)

class ModelPredictor:
    def __init__(self, checkpoint_path: str = None, scaler_path: str = None, manifest_path: str = None):
        detected = None
        if checkpoint_path is None or scaler_path is None or manifest_path is None:
            logger.info("Auto-detecting missing model files...")
            detected = get_latest_model()
        if checkpoint_path is None:
            checkpoint_path = detected['checkpoint']
            logger.info(f"Auto-detected checkpoint: {checkpoint_path}")
        else:
            logger.info(f"Using specified checkpoint: {checkpoint_path}")
        if scaler_path is None:
            scaler_path = detected['scaler']
            logger.info(f"Auto-detected scaler: {scaler_path}")
        else:
            logger.info(f"Using specified scaler: {scaler_path}")
        if manifest_path is None:
            manifest_path = detected['manifest']
            logger.info(f"Auto-detected manifest: {manifest_path}")
        else:
            logger.info(f"Using specified manifest: {manifest_path}")
        self.checkpoint_path = Path(checkpoint_path)
        self.scaler_path = Path(scaler_path)
        self.manifest_path = Path(manifest_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        if not self.scaler_path.exists():
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        logger.info(f"Model predictor initialized with checkpoint: {self.checkpoint_path.name}")

    def predict(self, market_data: pd.DataFrame) -> Optional[Dict]:
        try:
            required_cols = ['timestamp', 'open', 'high', 'low', 'close', 'tick_volume']
            missing_cols = [col for col in required_cols if col not in market_data.columns]
            if missing_cols:
                return {'ok': False, 'reason': f"Missing columns: {missing_cols}"}
            if len(market_data) < 128:
                return {'ok': False, 'reason': f"Insufficient data: {len(market_data)} bars (need 128)"}
            logger.info(f"Making prediction with {len(market_data)} bars")
            result = predict_r3_quantiles(
                latest_bars_df=market_data,
                checkpoint_path=self.checkpoint_path,
                scaler_path=self.scaler_path,
                manifest_path=self.manifest_path
            )
            if not result['ok']:
                logger.error(f"Prediction failed: {result['reason']}")
                return result
            q10 = result['q10']
            q50 = result['q50']
            q90 = result['q90']
            current_price = market_data['close'].iloc[-1]
            predicted_move = q50 - current_price
            move_pct = (predicted_move / current_price) * 100
            prediction_range = q90 - q10
            confidence = max(0.0, 1.0 - (prediction_range / current_price))
            if move_pct > 0.1:
                direction = 'UP'
            elif move_pct < -0.1:
                direction = 'DOWN'
            else:
                direction = 'NEUTRAL'
            return {
                'q10': q10,
                'q50': q50,
                'q90': q90,
                'current_price': current_price,
                'predicted_move': predicted_move,
                'move_pct': move_pct,
                'confidence': confidence,
                'direction': direction,
                'prediction_range': prediction_range,
                'ok': True,
                'reason': None
            }
        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            return {'ok': False, 'reason': str(e)}

    def get_trading_signal(self, market_data: pd.DataFrame, min_confidence: float = 0.50, min_move_pct: float = 0.15) -> Dict:
        prediction = self.predict(market_data)
        if not prediction['ok']:
            return {'signal': 'HOLD', 'ok': False, 'reason': prediction['reason'], 'prediction': prediction}
        direction = prediction['direction']
        confidence = prediction['confidence']
        move_pct = abs(prediction['move_pct'])
        current_price = prediction['current_price']
        q10 = prediction['q10']
        q50 = prediction['q50']
        q90 = prediction['q90']
        if confidence < min_confidence:
            return {'signal': 'HOLD', 'ok': True, 'reason': f"Low confidence: {confidence:.2f} < {min_confidence}",
                    'confidence': confidence, 'prediction': prediction}
        if move_pct < min_move_pct:
            return {'signal': 'HOLD', 'ok': True, 'reason': f"Small expected move: {move_pct:.2f}% < {min_move_pct}%",
                    'confidence': confidence, 'prediction': prediction}
        if direction == 'UP':
            signal = 'BUY'
            entry_price = current_price
            stop_loss = q10
            take_profit = q90
        elif direction == 'DOWN':
            signal = 'SELL'
            entry_price = current_price
            stop_loss = q90
            take_profit = q10
        else:
            signal = 'HOLD'
            entry_price = current_price
            stop_loss = None
            take_profit = None
        if signal in ['BUY', 'SELL'] and stop_loss and take_profit:
            risk = abs(entry_price - stop_loss)
            reward = abs(take_profit - entry_price)
            reward_risk_ratio = reward / risk if risk > 0 else 0
        else:
            reward_risk_ratio = 0
        return {
            'signal': signal,
            'confidence': confidence,
            'entry_price': entry_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'expected_move': prediction['predicted_move'],
            'move_pct': prediction['move_pct'],
            'reward_risk_ratio': reward_risk_ratio,
            'prediction': prediction,
            'ok': True,
            'reason': None
        }

def get_latest_model() -> Dict:
    artifacts_dir = Path(__file__).parent.parent / "artifacts"
    checkpoints = sorted(artifacts_dir.glob("checkpoints/*.ckpt"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not checkpoints:
        raise FileNotFoundError("No model checkpoints found")
    checkpoint = checkpoints[0]
    scalers = sorted(artifacts_dir.glob("scalers/scaler_*.pkl"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not scalers:
        raise FileNotFoundError("No scaler files found")
    scaler = scalers[0]
    manifest = artifacts_dir / "manifests" / "feature_manifest.json"
    if not manifest.exists():
        raise FileNotFoundError("Feature manifest not found")
    logger.info(f"Using latest model: checkpoint={checkpoint.name}, scaler={scaler.name}")
    return {'checkpoint': str(checkpoint), 'scaler': str(scaler), 'manifest': str(manifest)}