# AI Crypto Trading Bot — Complete Feature Registry
*Last updated: 2026-05-02 (Session 3)*

---

## Architecture Overview

```
main.py
├── Sentiment (news, social, on-chain)
├── WebSocket Manager (unicorn-binance-websocket-api)
├── ML Ensemble (LSTM + CNN-BiLSTM + Trees + RL + TFT + PatchTST + N-BEATS + GNN)
├── Risk Manager (Kelly + ATR + dynamic sizing + GARCH)
├── Exit Engine (Hard SL + TP + MFE-Adaptive Trailing Stop)
├── Strategy Selector (60+ strategies, regime-aware)
├── Symbol Scanner (215 symbols, bulk ticker, composite score)
├── Portfolio Optimizer (HRP + Black-Litterman + Risk Parity)
├── Paper Trader / Live Trader
├── Telegram Bot
└── Dash Dashboard
```

---

## Original Build (Session 1)

### Core Infrastructure
| File | Description |
|------|-------------|
| `core/config_manager.py` | Dot-notation YAML config + credentials access, auto-loads on import |
| `core/logger.py` | Colored console + rotating daily file logger (30-day retention) |
| `core/checkpoint.py` | Atomic checkpoint (write→rename), backup versioning |
| `core/event_bus.py` | Pub/sub event bus with Events constants |
| `database/models.py` | SQLAlchemy ORM: Trade, Snapshot, TrainingRecord, ModelPerformance, StrategyPerformance, SentimentSnapshot, DailyPerformance |
| `database/db_manager.py` | All CRUD with consistent function signatures |

### Data Layer
| File | Description |
|------|-------------|
| `data/binance_client.py` | Full Binance REST wrapper, retry decorator, place_order, bulk tickers, position info |
| `data/websocket_manager.py` | unicorn-binance-websocket-api, lazy start on first trade, bulk subscribe all ranked symbols |
| `data/market_data.py` | OHLCV with TTL cache, multi-timeframe, futures extras, orderbook features |

### Analysis Layer
| File | Description |
|------|-------------|
| `analysis/indicators.py` | All TA-Lib + pandas-ta indicators (78 columns): EMA/SMA/DEMA/TEMA/KAMA, Ichimoku, SuperTrend, SAR, ADX, VWAP, RSI (7/14/21), MACD, Stochastic, CCI, Williams%R, MOM, ROC, MFI, ATR, Bollinger, Keltner, Donchian, TTM Squeeze, OBV, CVD, Z-score, LinReg |
| `analysis/patterns.py` | 61 TA-Lib CDL patterns + chart patterns (H&S, triangles, cup&handle) + harmonic patterns (Gartley/Bat/Butterfly/Crab/ABCD) + Wyckoff + Elliott Wave |
| `analysis/signal_processor.py` | Kalman Filter, Wavelet (PyWavelets), Fourier cycles, HMM 4-state regime (bull/bear/ranging/volatile), RQA, Hurst Exponent, `enrich_dataframe()` |

### ML Layer (Original)
| File | Description |
|------|-------------|
| `ml/features.py` | 200+ features: all indicators, Kalman/wavelet/Fourier, MTF alignment, futures extras, orderbook, sentiment, time features (sin/cos), rolling stats, pattern encoding, regime encoding |
| `ml/models/lstm_model.py` | Stacked LSTM/GRU, bidirectional, AttentionLayer, residual connection, LayerNorm, multi-task heads (direction/magnitude/volatility) |
| `ml/models/cnn_bilstm_model.py` | 1D-CNN + BiLSTM + MultiHeadSelfAttention, 5 output heads (direction/magnitude/volatility/mfe_ratio/confidence) |
| `ml/models/xgboost_model.py` | XGBoost + LightGBM + CatBoost ensemble, SHAP TreeExplainer, 5-fold CV |
| `ml/models/ensemble.py` | Master ensemble with dynamic weight adjustment, 50-trade accuracy buffers, regime-specific routing |
| `ml/rl/trading_env.py` | Gymnasium env: 4 actions, variable leverage, slippage, Sharpe/Sortino reward shaping |
| `ml/rl/rl_agents.py` | PPO, DQN (prioritized replay), A2C, + **NEW: SAC, TD3, CQL (Offline RL), HierarchicalRL** |
| `ml/trainer.py` | Full training + incremental update, triple barrier labels, purged k-fold, regime-specific models, GARCH vol, online learning |

### Strategies (60+)
| Category | Strategies |
|----------|-----------|
| Trend | EMACross (9/21, 21/50, 50/200), TripleEMA, MACD, Ichimoku, SuperTrend, ADX, ParabolicSAR, Donchian, VWAP, LinearRegression |
| Mean Reversion | RSI (28/72, 25/75), BollingerBand, ZScore (×2), VWAP, Keltner, Stochastic, CCI, WilliamsR |
| Momentum | ROC (×2), DualMomentum, MFI Divergence, OBV Divergence, CVD, VolumeSurge (×2) |
| Breakout | ATRVolatility (×2), RangeBreakout (×2), BollingerSqueeze, SupportResistance, VolumeBreakout (×2), OpeningRange |
| Order Flow | OrderBookImbalance (×2), FundingRate, LongShortRatio, OpenInterestDivergence |
| Pattern | Candlestick, ChartPattern, HarmonicPattern, ElliottWave, WyckoffPhase |
| Statistical Arb | KalmanTrend, WaveletTrend, FourierCycle, HurstExponent |
| Sentiment | FearGreed, SentimentMomentum, OnChainSignal |
| **Selector** | `strategies/selector.py` — aggregates all 60+ with regime-aware weights, dynamic performance adjustment |

### Trading Engine
| File | Description |
|------|-------------|
| `trading/scanner.py` | 215 symbols scored per scan, composite score (trend/vol/volume/momentum/regime/pattern/history), **bulk ticker API (1 call for all symbols)**, 120s interval |
| `trading/risk_manager.py` | Kelly + fixed fractional + volatility-scaled position sizing, **GARCH-dynamic sizing**, max 5 concurrent, min 2 concurrent, 100% capital usage, correlation filter, daily kill switch, AI leverage unlock (≥65% WR + 100 trades → +5x leverage) |
| `trading/exit_engine.py` | **MFE/MAE Adaptive Exit**: Hard SL → TP → Trailing stop (activates at 1.5% profit, tightens 50% at 75% of historical MFE) → Time exit (300 bars). MFE Profile Library (200-sample rolling per symbol/strategy) |
| `trading/paper_trader.py` | WebSocket lazy-start, bulk subscription to all ranked symbols, real-time P&L, DB persistence, training record saving |
| `trading/live_trader.py` | Real Binance orders, reconciliation loop, SL/TP orders placed immediately, kill-switch handler |

### Portfolio & Sentiment
| File | Description |
|------|-------------|
| `portfolio/optimizer.py` | HRP (Hierarchical Risk Parity), Black-Litterman with AI views, MVO, Risk Parity, Min Variance, Max Sharpe, Multi-asset Kelly |
| `sentiment/news_analyzer.py` | 10 RSS feeds + NewsAPI + CryptoPanic, FinBERT + VADER ensemble, recency-weighted aggregation |
| `sentiment/social_analyzer.py` | Reddit (PRAW + public JSON), Twitter API v2, StockTwits, VADER + TextBlob, sentiment momentum |
| `sentiment/onchain.py` | Fear & Greed Index, BTC dominance, funding rate aggregate, OI trend, stablecoin ratio → composite macro score |
| `notifications/telegram_bot.py` | Trade open/close alerts, daily summary, kill switch, leverage upgrade, model retrain notifications |

### Dashboard
| File | Description |
|------|-------------|
| `dashboard/app.py` | Dash factory, Bootstrap DARKLY theme |
| `dashboard/layouts/main_layout.py` | Full UI: KPI cards, positions table (with SL/TP/Time columns), equity curve, P&L distribution, strategy performance, scanner panel, AI panel, sentiment panel, risk panel, log tail |
| `dashboard/callbacks/trade_callbacks.py` | Positions table, equity curve, P&L histogram, strategy bar chart, scanner table, log tail |
| `dashboard/callbacks/control_callbacks.py` | Start/Stop/Emergency, capital set, mode switch, retrain trigger, AI panel, sentiment panel, risk panel |

---

## Session 2 Bug Fixes & Improvements

### API Rate Limiting Fix
- Scanner now fetches ALL 558 symbol tickers in **1 API call** (`_fetch_bulk_tickers()`) instead of 558 individual calls. Weight: 40 vs 558.
- Scan interval increased to 120 seconds
- WebSocket subscribes ALL ranked symbols immediately after each scan (not just per-trade), eliminating price REST calls for exit checks

### WebSocket Architecture Fix
- Lazy WebSocket start: only starts on first trade open to avoid 100% CPU spin on idle manager
- Bulk subscription: all 215 ranked symbols subscribed at once after scanner result
- Live prices now flow to exit engine for real-time SL/TP/trailing stop checks

### Dashboard Fixes
- Open positions table: added **SL**, **TP**, **Time opened** columns
- Fixed Qty showing 0 (key name mismatch resolved)
- Fixed Portfolio Heat % (was showing >100% — now uses initial capital as denominator)
- All key names unified between paper_trader and dashboard

### Trading Parameter Changes
- Max concurrent trades: 10 → **5**
- Min concurrent trades: **2** (bot always tries to maintain minimum 2 open)
- Capital per trade: 10% → **dynamic** (100% capital distributed across 2–5 slots)
- Portfolio Heat threshold: 80% → correctly calculated against initial capital

---

## New Advanced Features (Session 2 Additions)

### ML Labels (`ml/labels.py`)
- **Triple Barrier Labeling** (López de Prado) — proper training labels using profit target + stop loss + time barrier simultaneously. Far more realistic than simple direction labels.
- **Meta-Labeling** — second model predicts WHEN primary signals are reliable (bet sizing 0–1)
- **Fractional Differencing (FFD)** — stationarity with memory preservation (d=0.4)
- **Concurrency-based sample weights** — reduces redundancy from overlapping barrier labels
- **Purged k-Fold Cross Validation** — prevents lookahead leakage with embargo periods

### ML Uncertainty (`ml/uncertainty.py`)
- **Monte Carlo Dropout** — 50 forward passes at inference, mean + std as uncertainty
- **Conformal Prediction** — distribution-free prediction intervals with coverage guarantee
- **Isotonic Calibration** — maps raw confidence scores to true probabilities
- **Bayesian Bootstrap** — posterior distribution over model predictions

### Advanced Mathematics (`analysis/advanced_math.py`)
- **GARCH/EGARCH Volatility** — volatility clustering + asymmetric response, dynamic position sizing
- **Empirical Mode Decomposition (EMD)** — pure numpy, decomposes non-stationary crypto signals into IMFs + residual
- **Hilbert-Huang Transform** — instantaneous frequency + amplitude from IMFs
- **Transfer Entropy** — directional information flow between assets (does BTC lead ALTCOIN?)
- **Extreme Value Theory (EVT)** — GPD tail fitting for black swan risk (VaR/CVaR beyond normal distribution)
- **Volume Profile** — Point of Control, Value Area High/Low, volume-at-price distribution
- **Order Flow Imbalance (OFI)** — signed order flow from bid/ask changes, stronger than simple OB imbalance
- **Topological Data Analysis (TDA)** — persistent homology for multi-scale market structure detection
- **Regime-Switching GARCH** — Markov switching volatility regimes

### New Deep Learning Models
| File | Model | Key Innovation |
|------|-------|----------------|
| `ml/models/tft_model.py` | Temporal Fusion Transformer | Variable selection networks, quantile outputs (10/50/90th percentile), explicit uncertainty |
| `ml/models/patchtst_model.py` | PatchTST | State-of-the-art 2023-2024, patch-based transformer, channel-independent processing |
| `ml/models/nbeats_model.py` | N-BEATS | Interpretable trend + seasonality decomposition, no inductive biases |
| `ml/models/gnn_model.py` | Graph Attention Network | Models inter-asset correlations, message passing between related cryptos |

### New RL Agents
| Agent | Innovation |
|-------|-----------|
| **SAC (Soft Actor-Critic)** | Entropy regularization, most stable for continuous actions |
| **TD3 (Twin Delayed DDPG)** | Twin critics eliminate Q-value overestimation |
| **CQL (Conservative Q-Learning)** | Offline RL — trains from historical trade data, no live environment needed |
| **HierarchicalRL** | High-level picks regime/strategy, low-level handles execution timing |

### Trainer Enhancements (`ml/trainer.py`)
- `build_triple_barrier_labels()` — proper training labels
- `build_meta_labels()` — meta-labeling layer
- `purged_kfold_cv()` — leak-proof cross validation
- `online_update()` — incremental model update per closed trade
- `train_regime_specific_models()` — separate specialist per regime
- `train_garch_volatility()` — GARCH for dynamic position sizing

### Ensemble Enhancements (`ml/models/ensemble.py`)
- `predict_with_uncertainty()` — MC Dropout uncertainty estimates
- `calibrate_confidence()` — isotonic calibration of confidence scores
- `get_regime_prediction()` — regime-specific model routing
- TFT, PatchTST, N-BEATS added to voting ensemble

### Feature Engineering Enhancements (`ml/features.py`)
- Fractional differencing of close price (d=0.4)
- GARCH volatility forecast as feature
- Order Flow Imbalance (OFI) from order book
- Volume Profile distances (to POC, VAH, VAL)
- Transfer entropy BTC→symbol (BTC leads most alts)

---

## Configuration Reference

### Key Settings (`config/config.yaml`)
```yaml
trading:
  max_concurrent_trades: 5
  min_concurrent_trades: 2       # Always maintain minimum
  max_capital_per_trade_pct: 50  # Dynamic: 100% / active slots
  min_confidence: 60.0
  max_leverage: 20               # AI unlocks +5x after 65% WR × 100 trades
  max_daily_loss_pct: 5.0        # Kill switch threshold

scanner:
  scan_interval_seconds: 120     # 2 minutes to stay under API limits
  top_n_symbols: 20
  min_volume_usdt_24h: 5000000

ml:
  incremental_retrain_interval_hours: 6
```

### Credentials (`config/credentials.yaml`)
```yaml
binance:
  api_key: "YOUR_KEY"
  api_secret: "YOUR_SECRET"
telegram:
  bot_token: "YOUR_TOKEN"
  chat_id: "YOUR_CHAT_ID"
```

---

## Running the Bot

```bash
# Paper trading (default)
python main.py

# Live trading
python main.py --live

# Force retrain on startup
python main.py --retrain

# Headless (no dashboard)
python main.py --no-dashboard

# Custom capital
python main.py --capital 500
```

Dashboard: **http://localhost:8050**

---

## File Count
- Python files: 71+
- New advanced feature files: 6 (labels, uncertainty, advanced_math, tft, patchtst, nbeats, gnn)
- Total lines of code: ~25,000+

---

---

## Session 3 — Profit Tailgating AI & Major Fixes

### AI Profit Tailgating System (NEW)
5-model ensemble for intelligent exit timing, replacing static trailing stop:

| File | Model | What it does |
|------|-------|-------------|
| `ml/models/exit_predictor.py` | **LSTM Exit Predictor** | BiLSTM on MFE/MAE/price sequences → predicts reversal probability in next 4 bars and optimal exit timing |
| `ml/models/exit_predictor.py` | **Quantile Regression Forest** | Predicts 10th/50th/90th percentile of future returns → q10 low means tighten stop now |
| `ml/models/optimal_stopping.py` | **Optimal Stopping (Bellman)** | Mathematical optimal exit boundary using dynamic programming on price drift/volatility |
| `ml/models/optimal_stopping.py` | **Ornstein-Uhlenbeck Exit** | For mean-reverting assets: optimal exit level + expected hitting time to TP |
| `ml/rl/rl_agents.py` | **SACExitAgent** | Continuous RL agent: action = (stop_tighten_pct, partial_profit, urgency), reward = MFE captured |
| `ml/models/exit_ensemble.py` | **ExitAIEnsemble** | Combines all 5 models with weighted voting → unified action: hold/tighten/exit + new stop level |

### Exit Engine AI Integration
- `ExitAIEnsemble` wired into `ExitEngine.on_price_update()` — AI can override static trailing stop
- Graceful fallback: if models untrained → pure rule-based exit (no breakage)
- Records all exit outcomes for continuous model improvement

### Trainer Exit Methods
- `build_exit_training_data()` — generates supervised exit labels from OHLCV
- `train_exit_models()` — full pipeline: labels → LSTM → Quantile → SAC
- `incremental_exit_update()` — online update from every closed trade
- `evaluate_exit_quality()` — scores MFE captured %, early/late exit rates

### Dashboard — AI Profit Tailgating Column
Replaced P&L% column with **🛡 AI Tailgate** showing:
- `▷ 1.2% MFE` — trailing not yet active, current MFE progress
- `🛡 $+12.45` — profit protected by trailing stop (locked USDT amount)
- `🔒 $+18.32` — maximum protection mode (at 75%+ of expected MFE)

### Critical Bug Fixes (Session 3)
- **WebSocket replaced**: `!miniTicker@arr` asyncio replaced with `websocket-client` threading — Windows compatible
- **REST price poller added**: Guaranteed price updates every 2s for open trades via `futures_mark_price`
- **Price display precision**: Auto-precision `_fmt_price()` — shows 8 decimal places for micro-priced tokens
- **Capital display**: Dashboard now reads `trader._capital` (live) instead of static state dict
- **Kill switch disabled for paper mode**: Bot trades until capital = $10 minimum, no daily loss limit
- **Checkpoint cleaned**: Only stores leverage unlock + model version (no capital tracking)
- **Stale DB trades**: Auto-closed on startup, database clean on every restart
- **Terminal freeze fixed**: Lockless `_symbol_trade_map` for price tick routing (was acquiring lock 550×/sec)
- **Scanner strategy**: Bot pauses evaluation (not scanning) when at max capacity

## Known Limitations & Future Work
- WebSocket CPU warning from unicorn library internal thread (harmless, library issue not bot issue)
- ML models start untrained — bot needs ~50+ closed trades to generate first training data
- MAML (learn2learn) incompatible with Python 3.11 — GARCH + meta-labeling covers the adaptive learning gap
- GNN training requires correlated asset history — activates after first full scan cycle
- TDA (topological data analysis) requires `ripser` package: `pip install ripser`
- CQL offline RL training requires pre-collected replay buffer (auto-builds from trade history)
