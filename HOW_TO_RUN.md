# HOW TO RUN — AI Crypto Trading Bot

## Prerequisites

- Python 3.10 or 3.11 (recommended)
- Windows 10/11, Ubuntu 20.04+, or macOS 12+
- At least 8 GB RAM (16 GB recommended for full ML stack)
- NVIDIA GPU optional but recommended for faster training (CUDA 11.8+)
- Binance account (for live trading) or any account (paper trading works without API keys)

---

## 1. Install Python Dependencies

```bash
# Create a virtual environment (strongly recommended)
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

> **Note:** The full install may take 10–20 minutes due to PyTorch, TA-Lib, and other heavy packages.

### TA-Lib (Windows only — requires separate binary)

TA-Lib does not install via pip on Windows directly. Download the prebuilt wheel:

1. Go to: https://github.com/mrjbq7/ta-lib#windows
2. Download the `.whl` file matching your Python version (e.g., `TA_Lib-0.4.28-cp311-cp311-win_amd64.whl`)
3. Install it: `pip install TA_Lib-0.4.28-cp311-cp311-win_amd64.whl`
4. Then re-run `pip install -r requirements.txt`

### Optional packages (enhanced features)

```bash
# Bayesian hyperparameter optimization (recommended)
pip install optuna

# LLM self-analysis (requires Anthropic API key)
pip install anthropic

# Distributed backtesting across multiple machines
pip install ray[default]
```

---

## 2. Configure API Keys

### Step 1: Copy the credentials template

```bash
copy config\credentials.yaml.example config\credentials.yaml
```

### Step 2: Edit `config/credentials.yaml`

```yaml
binance:
  api_key:    "YOUR_BINANCE_API_KEY_HERE"
  api_secret: "YOUR_BINANCE_API_SECRET_HERE"
  testnet:    false   # set true to use Binance Testnet for live trading

telegram:
  bot_token: "YOUR_TELEGRAM_BOT_TOKEN"   # from @BotFather on Telegram
  chat_id:   "YOUR_CHAT_ID"

# Optional — for LLM self-analysis (Claude reads bot's own performance)
anthropic:
  api_key: "YOUR_ANTHROPIC_API_KEY"   # from console.anthropic.com

# Optional — for enhanced social sentiment
sentiment:
  newsapi_key:            ""
  cryptopanic_key:        ""
  twitter_bearer_token:   ""
  reddit_client_id:       ""
  reddit_client_secret:   ""
```

---

## 3. Run the Bot

### Paper Trading (default — safe, no real money)

```bash
python main.py
```

Then open your browser at: **http://localhost:8050**

### Live Trading

> ⚠️ **WARNING:** Live trading uses real money. Start with small capital and monitor closely.

```bash
python main.py --live
```

### Force retrain on startup

```bash
python main.py --retrain
```

---

## 4. Dashboard Overview

Once running, open **http://localhost:8050**

| Panel | Description |
|-------|-------------|
| **Control Bar** | Start/Stop bot, capital, paper↔live, Retrain AI, Force Scan, Quick/Full Sweep |
| **KPI Cards** | Capital, daily P&L, open positions, win rate, portfolio heat |
| **Open Positions** | Live table of all open trades with real-time P&L |
| **Equity Curve** | Portfolio value over time |
| **P&L Distribution** | Histogram of win/loss sizes |
| **Strategy Performance** | Win rate per strategy |
| **Top Scanner Symbols** | Top-ranked symbols with ADX/regime scores |
| **AI Model Status** | Accuracy progress bars for each ML model |
| **Sentiment Panel** | Fear & Greed, news, social, macro scores |
| **Risk Panel** | Portfolio heat, daily loss, kill switch status |
| **🔬 A/B Shadow Mode** | Launch parameter experiments, see live A/B results |
| **🔁 Parameter Sweep** | Run distributed backtests, auto-apply best params |
| **Trade History** | All closed trades with filters |
| **System Log** | Live bot log tail |

---

## 5. The A/B Shadow Mode

The bot continuously tests whether different parameters perform better, **without risking real capital**.

**From the dashboard:**
1. Select experiment type (Higher Confidence / Entropy Gate / Regime Filter)
2. Set the B threshold (e.g., 65%)
3. Click **▶ Start A/B**
4. Watch live results update every 10 seconds
5. When B wins statistically (p < 0.05), the bot **auto-applies B's params** and seeds the next test

**The self-improvement loop:**
- Starts at 60% confidence → tests 65% → if wins, applies → tests 67.5% → ...
- Continuously pushes its own thresholds until it can't improve further
- All results saved for ML training

---

## 6. Parameter Sweep (Distributed Backtesting)

**From the dashboard:**
- **🔁 Quick Sweep** — 72 combinations on 3 symbols (~5 minutes)
- **🔁 Full Sweep** — 420 combinations on 3 symbols (~20 minutes)

Results auto-applied when complete. Uses Ray if installed, ThreadPoolExecutor otherwise.

**Install Ray for true distributed backtesting (optional):**
```bash
pip install ray[default]
```

---

## 7. Meta-AI Controller (Autonomous Overseer)

The Meta-AI starts automatically with the bot and runs 8 autonomous components:

| Component | What It Does | Runs Every |
|-----------|-------------|------------|
| **Autonomous Trading Controller (ATC)** | Learns WHEN to trust which signal combos via PPO | Continuous (trains on each trade close) |
| **Circuit Breaker** | 10 autonomous guardians (consecutive losses, drawdown, vol spikes) | 15 seconds |
| **System Health Monitor** | Checks model calibration, strategy decay, data quality | 60 seconds |
| **Bayesian Optimizer** | Intelligently searches 50-dim parameter space (better than grid search) | Every 6 hours |
| **MAML Fast Adaptation** | Adapts to new market regime in 5 trades instead of 50 | On drift detection |
| **Portfolio RL Agent** | Manages ALL open positions simultaneously (correlation-aware) | Every price tick |
| **Genetic Evolution** | Evolves new strategy rules automatically | Every 7 days |
| **LLM Analyst (Claude)** | Reads bot's own performance logs, suggests improvements | Every 24 hours |

**The ATC replaces confidence-threshold voting:**
- Old: 57 strategies vote → if weighted confidence > 60% → take trade
- New: ATC observes all 57 signals + market state + portfolio state → learned policy → (enter/skip, direction, size, SL, TP)
- Gets smarter with every trade

**Circuit Breaker interventions (autonomous, no human needed):**
- 3 consecutive losses → reduce leverage by 30%
- Drawdown > 8% → raise confidence threshold to 65%
- Model confidence drifts from actual win rate → recalibrate
- ATR spikes 3× → widen stop losses
- Low-liquidity hours → pause new entries
- Strategy win rate collapses → suspend that strategy

**LLM Analyst (requires Anthropic API key in credentials.yaml):**
- Every 24 hours: Claude reads trade history, strategy performance, error logs
- Generates 3-5 specific improvement proposals
- Config suggestions with confidence > 80%: auto-applied
- Code-level suggestions: appear in log for human review

---

## 8. New Features Added (v2.0)

### Signal Quality
- **Entropy Gate** — only trades when market is in a predictable (low-entropy) state
- **Lévy Jump Risk** — reduces position size when jump risk is elevated
- **Volatility Surface Trading** — IV/RV divergence signal for BTC/ETH via Deribit
- **Cross-Exchange Orderbook** — aggregates Binance + OKX + Bybit (spoofing detection)
- **Tick-Level CVD** — buy/sell imbalance from raw aggTrades (millisecond resolution)
- **Causal Inference** — Granger causality scores for strategy weight adjustment

### Infrastructure
- **Tick Database** — stores every aggTrade for top 10 symbols (48h retention, ~400MB/day)
- **Shadow A/B Testing** — continuous parameter optimization without risking capital
- **Distributed Backtesting** — 140+ parameter combinations in parallel
- **Causal Validation** — detects spurious vs genuinely causal strategy signals

---

## 9. Project Structure

```
binance_trading_bot/
├── main.py                    ← Entry point
├── config/
│   ├── config.yaml            ← All bot settings
│   └── credentials.yaml       ← API keys (never commit this)
├── core/                      ← Logger, config manager, event bus, checkpoints
├── database/                  ← SQLite via SQLAlchemy, all trade/ML records
├── data/
│   ├── binance_client.py      ← Binance REST API (10s timeout)
│   ├── websocket_manager.py   ← !miniTicker@arr real-time prices
│   ├── tick_database.py       ← aggTrade tick collection (SQLite WAL)
│   └── cross_exchange_orderbook.py ← Binance+OKX+Bybit aggregation
├── analysis/
│   ├── indicators.py          ← 60+ technical indicators
│   ├── signal_processor.py    ← Kalman, Wavelet, HMM, RQA
│   ├── vpin.py                ← VPIN + Hawkes order flow
│   ├── liquidation_cascade.py ← Cascade detection
│   ├── entropy_features.py    ← Permutation/sample entropy
│   ├── levy_processes.py      ← Jump-diffusion models
│   ├── rough_volatility.py    ← Rough Bergomi
│   └── options_signals.py     ← Deribit PCR/GEX/IV skew
├── ml/
│   ├── models/                ← LSTM, CNN-BiLSTM, XGBoost, Neural ODE, World Model
│   ├── rl/                    ← PPO, DQN, A2C agents
│   ├── features.py            ← 200+ features incl. tick microstructure
│   ├── concept_drift.py       ← ADWIN + DDM + KSWIN
│   ├── causal_inference.py    ← Granger + DoWhy
│   └── symbolic_regression.py ← Genetic programming formula discovery
├── strategies/
│   ├── selector.py            ← 60+ strategies + ATC + entropy/Lévy gates
│   ├── trend/                 ← 12 trend strategies
│   ├── volatility_surface.py  ← IV/RV divergence (Deribit)
│   ├── pairs_trading.py       ← Cointegration + Kalman spread
│   └── funding_arbitrage.py   ← Funding rate signals
├── meta_ai/
│   ├── controller.py          ← Master MetaAI coordinator
│   ├── atc.py                 ← Autonomous Trading Controller (PPO)
│   ├── circuit_breaker.py     ← 10 self-healing guardians
│   ├── health_monitor.py      ← 8-component health checks
│   ├── bayesian_optimizer.py  ← Optuna hyperparameter search
│   ├── maml.py                ← Meta-learning fast adaptation
│   ├── portfolio_rl.py        ← Portfolio-level RL agent
│   ├── genetic_evolution.py   ← Evolves new strategy rules
│   └── llm_analyst.py         ← Claude API self-analysis
├── backtesting/
│   ├── engine.py              ← Single backtest engine
│   └── parameter_sweep.py     ← Distributed grid/Bayesian sweep
├── trading/
│   ├── scanner.py             ← Symbol composite scorer
│   ├── risk_manager.py        ← Position sizing, Kelly, Lévy scale
│   ├── exit_engine.py         ← MFE/MAE adaptive trailing stops
│   ├── paper_trader.py        ← Paper trading engine
│   ├── live_trader.py         ← Live trading engine
│   ├── shadow_mode.py         ← A/B testing framework
│   └── shadow_auto_applier.py ← Autonomous parameter application
├── portfolio/
│   ├── optimizer.py           ← HRP, Black-Litterman, Risk Parity
│   └── advanced_risk.py       ← CVaR, stress testing, max DD constraint
├── dashboard/
│   ├── app.py                 ← Dash app factory
│   ├── layouts/main_layout.py ← Full UI including A/B + backtest panels
│   └── callbacks/             ← control, trade, shadow, backtest callbacks
└── storage/
    ├── trading_bot.db         ← All trades and ML records
    ├── models/                ← Saved model weights (ATC, MAML, PortfolioRL, etc.)
    ├── ticks/ticks.db         ← Tick-level aggTrade database
    ├── backtest_results/      ← Parameter sweep results
    ├── shadow_results/        ← A/B test reports
    ├── genetic_strategies/    ← Evolved strategy rules
    ├── llm_proposals/         ← LLM analyst suggestions
    └── logs/                  ← Rotating daily log files
```

---

## 10. First Run Checklist

- [ ] Python 3.10/3.11 installed
- [ ] Virtual environment activated
- [ ] `pip install -r requirements.txt` completed
- [ ] TA-Lib installed (Windows: use prebuilt wheel)
- [ ] `config/credentials.yaml` created with Binance API keys
- [ ] `python main.py` runs — dashboard opens at http://localhost:8050
- [ ] Set starting capital in the dashboard
- [ ] Click **▶ Start Bot**
- [ ] Bot begins scanning, first trade opens within 1-2 minutes
- [ ] (Optional) Add Anthropic API key in credentials.yaml for LLM analyst
- [ ] (Optional) `pip install optuna` for Bayesian optimizer
- [ ] (Optional) Click **🔁 Quick Sweep** after 24h of trading to optimise parameters

---

## 11. Switching from Paper to Live

1. Verify Binance API keys in `credentials.yaml` with Futures trading enabled
2. In the dashboard, change **Mode** from **Paper Trading** to **Live Trading**
3. Click **▶ Start Bot**

Or run directly: `python main.py --live`

---

## 12. Troubleshooting

| Problem | Solution |
|---------|----------|
| `ImportError: No module named 'talib'` | Install TA-Lib wheel manually (see Step 1) |
| `requests.exceptions.ConnectionError` | Check internet; Binance API accessible? |
| Dashboard not loading | Check port 8050 is free |
| `Invalid API key` | Double-check credentials.yaml |
| Bot opens no trades | Scanner needs ~60s warm-up; check entropy and confidence threshold |
| ATC not affecting trades | Normal — ATC trains on first 32 trade closes, then starts voting |
| Circuit breaker triggering | Check event log: `storage/circuit_breaker/events.json` |
| LLM analyst not running | Add `anthropic.api_key` to credentials.yaml |
| `ModuleNotFoundError: stable_baselines3` | `pip install stable-baselines3[extra]` |
| `ModuleNotFoundError: optuna` | `pip install optuna` (optional feature) |
| Memory error during ML training | Reduce `top_n_symbols` in config.yaml |

---

## 13. Security Notes

- **Never commit `credentials.yaml`** — it contains your API keys
- The `.gitignore` excludes it by default
- Use IP restriction on Binance API keys
- Never enable withdrawal permissions on the trading API key
- The LLM analyst sends performance data (not API keys) to Claude API

---

## 14. Data & Storage

All data is stored locally:

| Path | Content |
|------|---------|
| `storage/trading_bot.db` | SQLite — all trades, strategies, ML records |
| `storage/ticks/ticks.db` | Tick-level aggTrade database (48h rolling) |
| `storage/models/` | All saved model weights |
| `storage/models/atc/` | Autonomous Trading Controller weights |
| `storage/models/maml/` | MAML meta-weights |
| `storage/models/portfolio_rl/` | Portfolio RL agent weights |
| `storage/backtest_results/` | Parameter sweep results (JSON) |
| `storage/shadow_results/` | A/B test reports (JSON) |
| `storage/genetic_strategies/` | Evolved strategy DNA (JSON) |
| `storage/llm_proposals/` | LLM analyst proposals (JSON) |
| `storage/circuit_breaker/` | Circuit breaker event log |
| `storage/logs/daily/` | Rotating daily log files (30-day retention) |
