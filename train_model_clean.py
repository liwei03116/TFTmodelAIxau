"""
CLEAN TRAINING SCRIPT FOR TFT MODEL
====================================

This script trains a Temporal Fusion Transformer model for XAUUSD 15-minute predictions.
It uses the same feature engineering as the inference pipeline and saves all artifacts:
- Model checkpoint (.ckpt)
- Robust scaler (.pkl)
- Feature manifest (.json)

Usage:
    python train_model_clean.py
"""

import os
import sys
import warnings
import json
import shutil
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
import pytorch_forecasting as pf
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))
from src.features.features_15m import add_15m_features
from src.preprocessing.time_index import add_time_index
from src.preprocessing.scalers import RobustScalerStore
from src.utils.seeding import set_global_seeds
from src.config import DEFAULT_CONFIG, ensure_artifact_dirs

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    # Data parameters
    'csv_path': 'XAUUSD_15M.csv',
    'lookback_bars': 128,
    'horizon_bars': 3,
    
    # Train/val/test split
    'train_pct': 0.70,
    'val_pct': 0.15,
    'test_pct': 0.15,
    
    # Model architecture
    'hidden_size': 160,
    'attention_head_size': 4,
    'dropout': 0.15,
    'hidden_continuous_size': 8,
    
    # Training parameters
    'batch_size': 64,
    'learning_rate': 0.0003,
    'max_epochs': 30,
    'gradient_clip_val': 0.1,
    'early_stop_patience': 999,
    
    # Loss function
    'quantiles': [0.1, 0.5, 0.9],
    
    # Output paths (relative to project root)
    'artifacts_dir': 'artifacts',
    'logs_dir': 'lightning_logs',
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    set_global_seeds(seed)

def load_and_prepare_data(csv_path):
    """Load CSV and standardize columns, robust to different time/header casings."""
    print(f"\n📊 Loading data from {csv_path}...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"   Loaded {len(df):,} rows")
    print(f"   Raw columns: {list(df.columns)}")

    # Normalize column names
    canon_map = {c: c.strip().lower() for c in df.columns}
    time_candidates = ['time (utc)', 'time_utc', 'timestamp', 'time', 'date', 'datetime']
    found_time_col = None
    for col, lc in canon_map.items():
        if lc in time_candidates:
            found_time_col = col
            break
    if found_time_col is None:
        raise KeyError(f"No time column found. Expected one of {time_candidates}. Got: {list(df.columns)}")

    rename_rules = {}
    for original in df.columns:
        lc = original.lower()
        if original == found_time_col:
            rename_rules[original] = 'timestamp'
        elif lc == 'open':
            rename_rules[original] = 'open'
        elif lc == 'high':
            rename_rules[original] = 'high'
        elif lc == 'low':
            rename_rules[original] = 'low'
        elif lc == 'close':
            rename_rules[original] = 'close'
        elif lc == 'volume':
            rename_rules[original] = 'tick_volume'   # match MT5 column name
    df = df.rename(columns=rename_rules)

    required = ['timestamp', 'open', 'high', 'low', 'close', 'tick_volume']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns after rename: {missing}. Present: {list(df.columns)}")

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    print(f"   Using time column: {found_time_col} -> 'timestamp'")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"   Close price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

    return df

def create_features(df, lookback, horizon):
    """Create features using shared pipeline and add target."""
    print(f"\n🔧 Creating features...")
    
    # Use the shared feature engineering from src.features
    df, new_cols = add_15m_features(df)
    
    # Add target: N-bar forward return
    df['target'] = df['close'].pct_change(horizon).shift(-horizon)
    
    # Add time index and series_id
    df = add_time_index(df, freq_minutes=15)
    df['series_id'] = 'XAUUSD'
    
    # Drop NaN rows (from feature calculation and target shift)
    initial_rows = len(df)
    df = df.dropna()
    dropped_rows = initial_rows - len(df)
    
    print(f"   Created {len(new_cols)} features from shared pipeline")
    print(f"   Dropped {dropped_rows} rows with NaN values")
    print(f"   Final dataset: {len(df):,} rows")
    
    return df

def split_data(df, train_pct, val_pct, test_pct):
    """Split data into train/val/test sets chronologically."""
    print(f"\n✂️  Splitting data: {train_pct:.0%} train / {val_pct:.0%} val / {test_pct:.0%} test")
    n = len(df)
    train_end = int(n * train_pct)
    val_end = int(n * (train_pct + val_pct))
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    print(f"   Train: {len(train_df):,} rows ({train_df['timestamp'].min()} to {train_df['timestamp'].max()})")
    print(f"   Val:   {len(val_df):,} rows ({val_df['timestamp'].min()} to {val_df['timestamp'].max()})")
    print(f"   Test:  {len(test_df):,} rows ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})")
    
    return train_df, val_df, test_df

def create_dataset(train_df, val_df, config):
    """Create TimeSeriesDataSet for TFT."""
    print(f"\n🎯 Creating TimeSeriesDataSet...")
    print(f"   Encoder length: {config['lookback_bars']} bars")
    print(f"   Prediction length: {config['horizon_bars']} bars")
    
    # Identify feature columns (all except target, time_idx, series_id)
    exclude_cols = {'target', 'time_idx', 'series_id', 'timestamp'}
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]
    
    # TFT requires known and unknown real features.
    # For simplicity, we put all features as unknown.
    time_varying_known = []      # features known in the future (none here)
    time_varying_unknown = feature_cols
    
    # Create training dataset
    training = TimeSeriesDataSet(
        train_df,
        time_idx='time_idx',
        target='target',
        group_ids=['series_id'],
        min_encoder_length=config['lookback_bars'],
        max_encoder_length=config['lookback_bars'],
        min_prediction_length=config['horizon_bars'],
        max_prediction_length=config['horizon_bars'],
        time_varying_known_reals=time_varying_known,
        time_varying_unknown_reals=time_varying_unknown,
        static_categoricals=['series_id'],
        target_normalizer=GroupNormalizer(groups=['series_id'], transformation='softplus'),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )
    
    # Create validation dataset
    validation = TimeSeriesDataSet.from_dataset(training, val_df, predict=False, stop_randomization=True)
    
    print(f"   Training samples: {len(training):,}")
    print(f"   Validation samples: {len(validation):,}")
    
    return training, validation, feature_cols

def create_model(dataset, config):
    """Create TFT model."""
    print(f"\n🤖 Creating TFT model...")
    print(f"   Hidden size: {config['hidden_size']}")
    print(f"   Attention heads: {config['attention_head_size']}")
    print(f"   Dropout: {config['dropout']}")
    print(f"   Learning rate: {config['learning_rate']}")
    
    model = TemporalFusionTransformer.from_dataset(
        dataset,
        learning_rate=config['learning_rate'],
        hidden_size=config['hidden_size'],
        attention_head_size=config['attention_head_size'],
        dropout=config['dropout'],
        hidden_continuous_size=config['hidden_continuous_size'],
        loss=QuantileLoss(quantiles=config['quantiles']),
        log_interval=10,
        reduce_on_plateau_patience=4,
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    return model

def train_model(model, train_dataset, val_dataset, config):
    """Train the TFT model and return trainer and best model path."""
    print(f"\n🚀 Starting training...")
    print(f"   Max epochs: {config['max_epochs']}")
    print(f"   Batch size: {config['batch_size']}")
    print(f"   Early stopping patience: {config['early_stop_patience']}")
    
    # Create data loaders
    train_dataloader = train_dataset.to_dataloader(
        train=True,
        batch_size=config['batch_size'],
        num_workers=2 if torch.cuda.is_available() else 0,
        persistent_workers=torch.cuda.is_available(),
        pin_memory=torch.cuda.is_available(),
    )
    val_dataloader = val_dataset.to_dataloader(
        train=False,
        batch_size=config['batch_size'] * 2,
        num_workers=2 if torch.cuda.is_available() else 0,
        persistent_workers=torch.cuda.is_available(),
        pin_memory=torch.cuda.is_available(),
    )
    
    # Prepare artifact directories
    checkpoint_dir = Path(config['artifacts_dir']) / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Callbacks
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        min_delta=1e-4,
        patience=config['early_stop_patience'],
        verbose=True,
        mode='min'
    )
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='tft_XAUUSD_15m_best',
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        save_last=True,
    )
    lr_logger = LearningRateMonitor(logging_interval='epoch')
    
    # Logger (optional)
    try:
        logger = TensorBoardLogger(save_dir=config['logs_dir'], name='tft_training')
    except:
        logger = None
    
    # Accelerator
    if torch.cuda.is_available():
        accelerator = 'auto'
        devices = 1
        print(f"   Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        accelerator = 'cpu'
        devices = 1
        print(f"   Using CPU (training will be slower)")
    
    trainer = pl.Trainer(
        max_epochs=config['max_epochs'],
        accelerator=accelerator,
        devices=devices,
        precision='32-true',
        gradient_clip_val=config['gradient_clip_val'],
        callbacks=[early_stop_callback, checkpoint_callback, lr_logger],
        logger=logger,
        enable_progress_bar=True,
        enable_model_summary=True,
        deterministic=False,
        log_every_n_steps=10,
        num_sanity_val_steps=0,
    )
    
    print(f"\n{'='*70}")
    print(f"TRAINING STARTED - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")
    
    trainer.fit(
        model,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )
    
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETED - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")
    
    best_model_path = checkpoint_callback.best_model_path
    print(f"✅ Best model saved to: {best_model_path}")
    print(f"   Best validation loss: {checkpoint_callback.best_model_score:.6f}")
    
    return trainer, best_model_path

def evaluate_model(model, test_df, train_dataset, config):
    """Evaluate model on test set with robust handling of prediction output."""
    print(f"\n📈 Evaluating model on test set...")
    
    test_dataset = TimeSeriesDataSet.from_dataset(train_dataset, test_df, predict=False, stop_randomization=True)
    test_dataloader = test_dataset.to_dataloader(train=False, batch_size=config['batch_size'] * 2, num_workers=0)
    
    # Get predictions and targets
    pred_result = model.predict(test_dataloader, return_x=True, return_y=True, mode='quantiles')
    
    # --- Extraction logic (based on observed structure) ---
    # pred_result is a Prediction object of length 5:
    #   [0] prediction tensor (batch, horizon, quantiles)
    #   [1] dict with input data (not needed)
    #   [2] None
    #   [3] None
    #   [4] tuple (target, weight) – we need the first element
    
    # Extract prediction tensor
    out = pred_result[0]  # shape (batch, horizon, quantiles)
    
    # Extract target from last element
    last = pred_result[-1]  # tuple (target, weight)
    if isinstance(last, (tuple, list)) and len(last) > 0:
        target_tensor = last[0]  # shape (batch, horizon)
    else:
        raise ValueError("Unexpected format for target in pred_result[-1]")
    
    # Convert to numpy
    actuals = target_tensor.cpu().numpy()   # shape (batch, horizon)
    pred_output = out.cpu().numpy()         # shape (batch, horizon, quantiles)
    
    # Take the last horizon step for both actuals and predictions
    # (we predict 3 steps ahead, and we want the final step forecast)
    if actuals.ndim == 2 and actuals.shape[1] == config['horizon_bars']:
        actuals = actuals[:, -1]            # shape (batch,)
    else:
        # Fallback: if shape is unexpected, try to flatten
        if actuals.ndim > 1 and actuals.shape[1] == 1:
            actuals = actuals[:, 0]
        else:
            print(f"⚠️  Unexpected actuals shape: {actuals.shape}, attempting to use as is")
    
    # Extract median quantile (index 1) for the last horizon step
    if pred_output.ndim == 3:
        preds_q50 = pred_output[:, -1, 1]   # shape (batch,)
    elif pred_output.ndim == 2:
        preds_q50 = pred_output[:, 1]       # shape (batch,)
    else:
        preds_q50 = pred_output             # fallback
    
    # Ensure 1D
    if preds_q50.ndim > 1 and preds_q50.shape[1] == 1:
        preds_q50 = preds_q50[:, 0]
    
    # Ensure same length
    min_len = min(len(actuals), len(preds_q50))
    actuals = actuals[:min_len]
    preds_q50 = preds_q50[:min_len]
    
    # Calculate metrics
    mae = np.mean(np.abs(actuals - preds_q50))
    rmse = np.sqrt(np.mean((actuals - preds_q50) ** 2))
    mape = np.mean(np.abs((actuals - preds_q50) / (actuals + 1e-8))) * 100
    
    # Directional accuracy
    actual_direction = np.sign(actuals)
    pred_direction = np.sign(preds_q50)
    directional_accuracy = np.mean(actual_direction == pred_direction) * 100
    
    print(f"\n   📊 Test Set Metrics:")
    print(f"   MAE:  {mae:.6f}")
    print(f"   RMSE: {rmse:.6f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   Directional Accuracy: {directional_accuracy:.2f}%")
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'directional_accuracy': directional_accuracy
    }

def verify_checkpoint(checkpoint_path, expected_horizon):
    """Verify the trained checkpoint has correct prediction length."""
    print(f"\n🔍 Verifying checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'dataset_parameters' in checkpoint:
        params = checkpoint['dataset_parameters']
        pred_len = params.get('max_prediction_length')
        print(f"   Checkpoint prediction length: {pred_len}")
        if pred_len != expected_horizon:
            print(f"   ⚠️  WARNING: max_prediction_length ({pred_len}) != horizon_bars ({expected_horizon})")
            return False
        else:
            print(f"   ✅ Checkpoint parameters are correct!")
            return True
    else:
        print(f"   ❌ No dataset_parameters found in checkpoint!")
        return False

def save_artifacts(model, train_df, feature_cols, config, best_model_path):
    """Save scaler and manifest after training."""
    print(f"\n💾 Saving artifacts...")
    
    artifacts_dir = Path(config['artifacts_dir'])
    scalers_dir = artifacts_dir / 'scalers'
    manifests_dir = artifacts_dir / 'manifests'
    scalers_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    
    # Fit scaler on the training features (all feature columns)
    scaler = RobustScalerStore()
    scaler.fit(train_df, feature_cols)
    
    # Save scaler with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    scaler_path = scalers_dir / f'scaler_{timestamp}.pkl'
    scaler.save(scaler_path)
    print(f"   ✅ Scaler saved to: {scaler_path}")
    
    # Save manifest
    manifest = {
        'feature_columns': feature_cols,
        'scaled_columns': feature_cols,
        'known_future_reals': [],
        'unknown_reals': feature_cols,
    }
    manifest_path = manifests_dir / 'feature_manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"   ✅ Manifest saved to: {manifest_path}")
    
    # Also copy the best model to a final name with dimensions
    final_checkpoint = artifacts_dir / 'checkpoints' / f"tft_XAUUSD_15m_{config['lookback_bars']}x{config['horizon_bars']}_final.ckpt"
    shutil.copy(best_model_path, final_checkpoint)
    print(f"   ✅ Final checkpoint: {final_checkpoint}")
    
    return scaler_path, manifest_path

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """Main training pipeline."""
    
    print("\n" + "="*70)
    print("  TFT MODEL TRAINING - CLEAN VERSION WITH ARTIFACTS")
    print("="*70)
    
    set_seed(42)
    print("✓ Random seed set to 42")
    
    # Load data
    df = load_and_prepare_data(CONFIG['csv_path'])
    
    # Create features
    df = create_features(df, CONFIG['lookback_bars'], CONFIG['horizon_bars'])
    
    # Split data
    train_df, val_df, test_df = split_data(df, CONFIG['train_pct'], CONFIG['val_pct'], CONFIG['test_pct'])
    
    # Create datasets
    train_dataset, val_dataset, feature_cols = create_dataset(train_df, val_df, CONFIG)
    
    # Create model
    model = create_model(train_dataset, CONFIG)
    
    # Train model
    trainer, best_model_path = train_model(model, train_dataset, val_dataset, CONFIG)
    
    # Load best model for evaluation
    best_model = TemporalFusionTransformer.load_from_checkpoint(best_model_path)
    if torch.cuda.is_available():
        best_model = best_model.to('cuda')
    
    # Evaluate on test set
    metrics = evaluate_model(best_model, test_df, train_dataset, CONFIG)
    
    # Verify checkpoint
    checkpoint_valid = verify_checkpoint(best_model_path, CONFIG['horizon_bars'])
    
    # Save scaler and manifest
    scaler_path, manifest_path = save_artifacts(best_model, train_df, feature_cols, CONFIG, best_model_path)
    
    # Summary
    print(f"\n{'='*70}")
    print("  TRAINING SUMMARY")
    print(f"{'='*70}")
    print(f"\n✅ Training completed successfully!")
    print(f"\n📁 Model saved to: {best_model_path}")
    print(f"📁 Scaler saved to: {scaler_path}")
    print(f"📁 Manifest saved to: {manifest_path}")
    print(f"\n📊 Test Metrics:")
    print(f"   - Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
    print(f"   - MAPE: {metrics['mape']:.2f}%")
    print(f"   - MAE: {metrics['mae']:.6f}")
    print(f"   - RMSE: {metrics['rmse']:.6f}")
    print(f"\n✓ Checkpoint verification: {'PASSED' if checkpoint_valid else 'FAILED'}")
    print(f"\n{'='*70}\n")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)