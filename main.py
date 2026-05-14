"""
Main entry point — wires all modules together and starts the trading bot.

Startup sequence:
  1. Load config + credentials
  2. Initialize database
  3. Load / create checkpoint
  4. Start sentiment analyzers (background)
  5. Start WebSocket manager (background)
  6. Initialize ML ensemble (load saved models)
  7. Train models if no saved state (first run)
  8. Start portfolio optimizer (background)
  9. Start symbol scanner (background)
  10. Start paper / live trader (based on config)
  11. Start Telegram bot (background)
  12. Launch Dash dashboard (blocking)

Run:
    python main.py                  # paper trading mode
    python main.py --live           # live trading mode
    python main.py --no-dashboard   # headless (no browser UI)
    python main.py --retrain        # force full retrain before starting
"""

import sys
import os
import time
import signal
import argparse
import threading
from pathlib import Path
from datetime import datetime, timezone

# ── Force UTF-8 stdout/stderr so Unicode log characters (→ ✓ etc.) don't
# crash on Windows terminals that default to cp1252.
for _stream in (sys.stdout, sys.stderr):
    if _stream and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Core imports ──────────────────────────────────────────────────────────────
from core.logger import get_logger
from core import config_manager as cfg
from core.checkpoint import load as load_cp, save as save_cp
from core.event_bus import publish, subscribe, Events

log = get_logger("main")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI Crypto Trading Bot")
    p.add_argument("--live",         action="store_true", help="Enable live trading")
    p.add_argument("--no-dashboard", action="store_true", help="Run headless (no dashboard)")
    p.add_argument("--retrain",      action="store_true", help="Force full model retrain on startup")
    p.add_argument("--capital",      type=float,          help="Override starting capital (USDT)")
    p.add_argument("--port",         type=int, default=8050, help="Dashboard port")
    p.add_argument("--host",         type=str, default="0.0.0.0", help="Dashboard host")
    return p.parse_args()


def main():
    args = parse_args()
    mode = "live" if args.live else cfg.get("bot.mode", "paper")

    log.info("=" * 60)
    log.info(f"  AI CRYPTO TRADING BOT — {mode.upper()} MODE")
    log.info(f"  Started: {datetime.now(timezone.utc).isoformat()}")
    log.info("=" * 60)

    # ── 1. Database init ───────────────────────────────────────────────────────
    log.info("Initializing database...")
    from database.db_manager import init_db
    init_db()

    # ── 1a. Module registry summary ────────────────────────────────────────────
    try:
        from core.module_registry import log_summary as _reg_summary
        from database.db_manager import get_closed_trades
        _trade_n = len(get_closed_trades(limit=99999) or [])
        _reg_summary(_trade_n)
    except Exception as _re:
        log.debug(f"[ModuleRegistry] summary failed: {_re}")

    # ── 1b. Tailgate calibrator — seed from full trade history ─────────────────
    try:
        from ml.models.tailgate_calibrator import get_tailgate_calibrator
        import threading as _thr_tg
        _thr_tg.Thread(
            target=get_tailgate_calibrator().bootstrap_from_db,
            daemon=True, name="tailgate-bootstrap",
        ).start()
        log.info("[Startup] Tailgate calibrator bootstrap started (background)")
    except Exception as _tge:
        log.debug(f"[Startup] tailgate bootstrap error: {_tge}")

    # ── 1c. Direction bias learner — pre-warm cache from DB ────────────────────
    try:
        from ml.direction_bias_learner import get_direction_bias
        import threading as _thr_db
        _thr_db.Thread(
            target=get_direction_bias().refresh,
            daemon=True, name="dirbias-prewarm",
        ).start()
        log.info("[Startup] Direction bias pre-warm started (background)")
    except Exception as _dbe:
        log.debug(f"[Startup] direction bias pre-warm error: {_dbe}")

    # ── 1d. Online direction learner — initialise river model ──────────────────
    try:
        from ml.online_direction_learner import get_direction_learner
        get_direction_learner()
        log.info("[Startup] Online direction learner initialised")
    except Exception as _odle:
        log.debug(f"[Startup] online direction learner init error: {_odle}")

    # ── 2. Checkpoint ──────────────────────────────────────────────────────────
    log.info("Loading checkpoint...")
    cp = load_cp()
    configured_capital = cfg.get("capital.paper_starting_capital", 1000.0)
    if mode == "live":
        capital = args.capital or cp.get("capital", {}).get("live_balance", configured_capital)
    else:
        # Restore running balance from last session so P&L continues uninterrupted.
        # Falls back to configured starting capital on first ever run (paper_balance is None).
        saved_paper = cp.get("capital", {}).get("paper_balance")
        capital = args.capital or saved_paper or configured_capital
    # Persist initial capital so total ROI can always be computed
    cp.setdefault("capital", {})
    if cp["capital"].get("paper_initial") is None and mode == "paper":
        cp["capital"]["paper_initial"] = capital
    save_cp(cp)
    log.info(f"Capital: ${capital:.2f} USDT")

    # ── 3. Sentiment analyzers ─────────────────────────────────────────────────
    log.info("Starting sentiment analyzers...")
    from sentiment.news_analyzer   import get_news_analyzer
    from sentiment.social_analyzer import get_social_analyzer
    from sentiment.onchain         import get_onchain_analyzer

    news_analyzer   = get_news_analyzer()
    social_analyzer = get_social_analyzer()
    onchain_analyzer = get_onchain_analyzer()

    news_analyzer.start()
    social_analyzer.start()
    onchain_analyzer.start()
    log.info("Sentiment analyzers started")

    # ── 4. WebSocket manager ───────────────────────────────────────────────────
    log.info("Initializing WebSocket manager...")
    import data.websocket_manager as ws_manager

    # ── 5. ML Ensemble ────────────────────────────────────────────────────────
    log.info("Initializing ML ensemble...")
    from ml.models.ensemble import MasterEnsemble
    from ml.rl.rl_agents    import RLEnsemble

    ensemble    = MasterEnsemble()
    rl_ensemble = RLEnsemble()

    # Try to load saved models
    model_loaded = False
    try:
        ensemble.load_all()
        # Model files exist, but check they are actually trained (not empty stubs).
        # If is_trained=False after load, files exist but model was never fitted —
        # treat as not loaded so _run_initial_training runs and breaks the deadlock.
        if ensemble.is_trained:
            log.info("Saved ML models loaded and verified trained — skipping initial training")
            model_loaded = True
        else:
            log.warning("Model files found but is_trained=False — will retrain from scratch")
    except Exception as e:
        log.warning(f"Could not load saved models: {e} — will train from scratch")

    # ── 6. Risk Manager ───────────────────────────────────────────────────────
    log.info("Initializing risk manager...")
    from trading.risk_manager import RiskManager
    risk_manager = RiskManager()
    risk_manager.set_capital(capital)

    # ── 7. Exit Engine ────────────────────────────────────────────────────────
    log.info("Initializing exit engine...")
    from trading.exit_engine import ExitEngine
    exit_engine = ExitEngine()

    # ── 8. Strategy Selector ──────────────────────────────────────────────────
    log.info("Initializing strategy selector (60+ strategies)...")
    from strategies.selector import StrategySelector, set_selector_instance
    selector = StrategySelector()
    set_selector_instance(selector)   # allow genetic_evolution to register new strategies

    # ── 9. Symbol Scanner ─────────────────────────────────────────────────────
    log.info("Starting symbol scanner...")
    from trading.scanner import SymbolScanner
    scanner = SymbolScanner()
    scanner.start()

    # ── 10. Portfolio Optimizer ───────────────────────────────────────────────
    log.info("Starting portfolio optimizer...")
    from portfolio.optimizer import PortfolioOptimizer
    optimizer = PortfolioOptimizer()
    optimizer.load_saved_allocations()
    optimizer.start()

    # ── 11. Trainer ───────────────────────────────────────────────────────────
    log.info("Initializing model trainer...")
    from ml.trainer import MasterTrainer
    trainer = MasterTrainer(ensemble=ensemble, rl_ensemble=rl_ensemble)

    # ── 11a-HMM. Train HMM regime detector at startup (background, 15s delay) ──
    _train_hmm_at_startup()

    # ── 11a. Concept Drift Monitor ────────────────────────────────────────────
    log.info("Starting concept drift monitor...")
    from ml.concept_drift import get_drift_monitor
    drift_monitor = get_drift_monitor(trainer=trainer)
    drift_monitor.start()
    log.info("Concept drift monitor started (ADWIN + DDM + KSWIN)")

    # ── 11b. Advanced On-Chain Analytics ────────────────────────────────────────
    log.info("Starting advanced on-chain analytics...")
    from analysis.onchain_advanced import get_advanced_onchain
    onchain_adv = get_advanced_onchain(
        coinglass_key=cfg.cred("coinglass.api_key", ""))
    onchain_adv.start()
    log.info("Advanced on-chain started (MVRV, NVT, Exchange Flow, Whale, SSR)")

    # ── 11c. Options Market Signals (Deribit — BTC + ETH) ────────────────────────
    log.info("Starting options market signals monitor...")
    from analysis.options_signals import get_options_monitor
    options_monitor = get_options_monitor()
    options_monitor.start()
    log.info("Options monitor started (BTC + ETH — PCR, IV, GEX, Skew, Max Pain)")

    # ── 11c. Advanced Risk Manager (CVaR + Stress Test + DD Constraint) ─────────
    log.info("Initializing advanced risk manager...")
    from portfolio.advanced_risk import get_advanced_risk_manager
    adv_risk = get_advanced_risk_manager()
    adv_risk.update(capital)   # initialize with starting capital
    log.info("Advanced risk manager ready (CVaR + stress testing + DD constraint)")

    # ── 11c. Pairs Trading Monitor ────────────────────────────────────────────
    log.info("Starting statistical pairs trading monitor...")
    from strategies.pairs_trading import get_pairs_monitor
    pairs_monitor = get_pairs_monitor()
    pairs_monitor.start()
    log.info("Pairs trading monitor started (13 known cointegrated pairs)")

    # ── 11c. Funding Rate Arbitrage Monitor ───────────────────────────────────
    log.info("Starting funding rate arbitrage monitor...")
    from strategies.funding_arbitrage import get_funding_monitor
    funding_monitor = get_funding_monitor()
    funding_monitor.start()
    log.info("Funding rate arbitrage monitor started")

    # ── 11c. Liquidation Cascade Detector ────────────────────────────────────
    log.info("Starting liquidation cascade detector...")
    from analysis.liquidation_cascade import get_cascade_detector
    cascade_detector = get_cascade_detector()
    # Start immediately with top symbols from scanner (or defaults if not ready yet)
    _cascade_symbols = [s.symbol for s in scanner.get_top_symbols(20)] or [
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"
    ]
    try:
        cascade_detector.start(_cascade_symbols)
        log.info(f"Liquidation cascade detector started ({len(_cascade_symbols)} symbols)")
    except TypeError:
        # Some implementations take no args — try both signatures
        try:
            cascade_detector.start()
            log.info("Liquidation cascade detector started")
        except Exception as _ce:
            log.warning(f"Cascade detector start failed: {_ce}")

    # ── 11c. World Model (Dreamer v3) ─────────────────────────────────────────
    log.info("Starting Dreamer v3 world model trainer...")
    from ml.models.world_model import get_dreamer_trainer
    dreamer = get_dreamer_trainer(obs_dim=50)
    dreamer.start()
    log.info("Dreamer v3 started — learning compressed market world model")

    if not model_loaded or args.retrain:
        log.info("Starting initial model training...")
        _run_initial_training(trainer, scanner)

    # ── Shadow mode auto-applier (A/B AI self-improvement) ───────────────────
    log.info("Starting shadow mode auto-applier...")
    from trading.shadow_auto_applier import get_auto_applier
    auto_applier = get_auto_applier()
    auto_applier.start()
    # Seed first experiment automatically: test 65% confidence vs default 60%
    from trading.shadow_mode import get_shadow_tracker, ShadowExperiment
    get_shadow_tracker().set_experiment(ShadowExperiment(
        name="auto_confidence_65",
        description="Auto: testing 65% confidence vs 60% baseline",
        min_confidence=65.0,
    ))
    log.info("Shadow mode started — auto-testing 65% confidence threshold")

    # ── Tick-level database ───────────────────────────────────────────────────
    log.info("Starting tick-level database (aggTrade collector)...")
    from data.tick_database import start_tick_collection
    start_tick_collection()
    log.info("Tick collection started — top 10 symbols, 48h retention, SQLite WAL")

    # ── Cross-exchange orderbook aggregator ──────────────────────────────────
    log.info("Starting cross-exchange orderbook aggregator (Binance+OKX+Bybit)...")
    from data.cross_exchange_orderbook import get_cross_exchange_aggregator
    cross_ex = get_cross_exchange_aggregator()
    cross_ex.start()
    log.info("Cross-exchange orderbook started (top 10 symbols, 10s refresh)")

    # ── 12. Telegram bot ──────────────────────────────────────────────────────
    log.info("Starting Telegram bot...")
    from notifications.telegram_bot import get_telegram_bot
    telegram = get_telegram_bot()
    telegram.start()

    # ── Meta-AI Controller (autonomous overseer) ──────────────────────────────
    log.info("Starting Meta-AI Controller...")
    from meta_ai.controller import get_meta_ai
    meta_ai = get_meta_ai()
    meta_ai.start()
    log.info("Meta-AI Controller ready — ATC + CircuitBreaker + HealthMonitor + "
             "BayesianOpt + MAML + PortfolioRL + GeneticEvo + LLMAnalyst")

    # ── Cognitive Immune System ───────────────────────────────────────────────
    log.info("Starting Cognitive Immune System...")
    from meta_ai.cognitive_immune_system import get_cognitive_immune
    cognitive_immune = get_cognitive_immune()
    cognitive_immune.start()
    log.info("Cognitive Immune System active (5 checks: cult/lock/alpha/drift/mutation)")

    # ── Drawdown-at-Risk (DaR) ────────────────────────────────────────────────
    log.info("Starting Drawdown-at-Risk monitor...")
    from meta_ai.drawdown_at_risk import get_dar
    dar_monitor = get_dar()
    dar_monitor.start()
    log.info("DrawdownAtRisk active (30-min cycle, 1000 Monte Carlo scenarios)")

    # ── 13. Trader init ───────────────────────────────────────────────────────
    paper_trader = None
    live_trader  = None

    from trading.paper_trader import PaperTrader
    paper_trader = PaperTrader(
        strategy_selector=selector,
        risk_manager=risk_manager,
        exit_engine=exit_engine,
        ensemble=ensemble,
        rl_ensemble=rl_ensemble,
        scanner=scanner,
    )

    # Always instantiate LiveTrader so mode can be hot-switched from paper→live
    # at runtime without a restart.  start() is only called when mode == "live"
    # or when the dashboard toggle fires MODE_CHANGED.  __init__ makes no API
    # calls, so this is safe even when Binance credentials are not yet set.
    try:
        from trading.live_trader import LiveTrader
        live_trader = LiveTrader(
            ensemble=ensemble,
            rl_ensemble=rl_ensemble,
            risk_manager=risk_manager,
            exit_engine=exit_engine,
            scanner=scanner,
            selector=selector,
        )
    except Exception as _lt_err:
        log.warning(f"LiveTrader could not be instantiated: {_lt_err} — live mode unavailable")
        live_trader = None

    active_trader = live_trader if mode == "live" else paper_trader

    # ── 14. Subscribe to mode change ──────────────────────────────────────────
    def on_mode_change(data: dict) -> None:
        nonlocal active_trader, mode
        new_mode = data.get("mode", mode)
        if new_mode == mode:
            return
        log.info(f"Mode switching: {mode} -> {new_mode}")
        if active_trader and getattr(active_trader, "_running", False):
            active_trader.stop()
            time.sleep(2)
        mode = new_mode
        if new_mode == "paper" and paper_trader:
            paper_trader.start()
            active_trader = paper_trader
        elif new_mode == "live" and live_trader:
            live_trader.start()
            active_trader = live_trader
        log.info(f"Mode switched to {new_mode}")

    subscribe(Events.MODE_CHANGED, on_mode_change)

    # ── 15. Kill-switch handler ────────────────────────────────────────────────
    def on_kill_switch(data: dict) -> None:
        log.critical(f"Kill switch: {data}")
        telegram.send_kill_switch(data)

    subscribe(Events.KILL_SWITCH, on_kill_switch)

    # ── 16. Periodic incremental retrain ─────────────────────────────────────
    retrain_interval_h = cfg.get("ml.incremental_retrain_interval_hours", 6)
    _start_incremental_retrain_loop(trainer, retrain_interval_h)

    # ── 16b. Market regime tracker ────────────────────────────────────────────
    # Publishes REGIME_CHANGED whenever the BTC HMM regime transitions. Several
    # subscribers (ai_civilization hooks, observers) listened for this event but
    # nothing was publishing it, so the regime view was permanently frozen.
    def _regime_tracker_loop():
        import time as _time
        try:
            from analysis.signal_processor import get_hmm
            from data.market_data import get_ohlcv as _get_ohlcv
        except Exception as _e:
            log.debug(f"Regime tracker: deps missing — {_e}")
            return
        last_regime = None
        while True:
            try:
                hmm = get_hmm()
                if hmm.is_trained:
                    df = _get_ohlcv("BTCUSDT", cfg.get("timeframes.primary", "15m"),
                                    limit=120)
                    if df is not None and len(df) >= 50:
                        regime, conf = hmm.predict(df)
                        if regime and regime != "unknown" and regime != last_regime:
                            from core.event_bus import publish as _publish
                            _publish(Events.REGIME_CHANGED, {
                                "previous": last_regime,
                                "current":  regime,
                                "confidence": float(conf),
                                "symbol":   "BTCUSDT",
                            })
                            log.info(
                                f"[regime] BTC {last_regime} → {regime} "
                                f"(conf={conf:.2f}) — REGIME_CHANGED published"
                            )
                            last_regime = regime
            except Exception as _e:
                log.debug(f"Regime tracker error: {_e}")
            _time.sleep(60)
    threading.Thread(target=_regime_tracker_loop, daemon=True,
                      name="regime_tracker").start()

    # ── 17. Graceful shutdown handler ─────────────────────────────────────────
    _install_signal_handlers(
        active_trader=active_trader,
        scanner=scanner,
        optimizer=optimizer,
        telegram=telegram,
        ws_manager=ws_manager,
    )

    # ── 18. Bot components dict for dashboard ─────────────────────────────────
    bot_components = {
        "trader":           active_trader,
        "paper_trader":     paper_trader,
        "live_trader":      live_trader,
        "scanner":          scanner,
        "risk_manager":     risk_manager,
        "ensemble":         ensemble,
        "trainer":          trainer,
        "news_analyzer":    news_analyzer,
        "social_analyzer":  social_analyzer,
        "onchain_analyzer": onchain_analyzer,
        "capital":          capital,
        "start_capital":    capital,
        "mode":             mode,
        "selector":         selector,
    }

    # ── 18b. AI Civilization boot ─────────────────────────────────────────────
    # Idempotent. Wires data bus, subscribes event handlers, seeds genomes /
    # society / memory, runs initial meta audit. Defaults to advisory-only on
    # live until user promotes via the Trust Graduation Gate buttons.
    try:
        from ai_civilization.hooks import civilization_boot
        _civ_status = civilization_boot(bot_components, bot_mode=mode)
        log.info(f"AI Civilization booted: {_civ_status.get('subscribed')}")
    except Exception as _civ_err:
        log.error(f"AI Civilization boot failed: {_civ_err} — bot continues without civ")

    # ── 19. Start bot ─────────────────────────────────────────────────────────
    if not args.no_dashboard:
        # Start trader in background (dashboard controls it too)
        # Auto-start if configured
        if cfg.get("bot.auto_start", True):
            log.info(f"Auto-starting {mode} trader...")
            active_trader.start()
            bot_components["running"] = True
            bot_components["trader"]  = active_trader  # ensure dashboard has live ref

        # Dashboard runs on main thread (blocking)
        log.info(f"Launching dashboard on http://localhost:{args.port}")
        from dashboard.app import run_dashboard
        run_dashboard(
            bot_components=bot_components,
            host=args.host,
            port=args.port,
            debug=cfg.get("dashboard.debug", False),
        )
    else:
        # Headless: start trader and block forever
        log.info(f"Starting {mode} trader (headless mode)...")
        active_trader.start()
        log.info("Bot running headless. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(60)
                _print_status(active_trader, risk_manager)
        except KeyboardInterrupt:
            log.info("KeyboardInterrupt — shutting down...")
            active_trader.stop()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _run_initial_training(trainer, scanner) -> None:
    """Wait for scanner to collect symbols, then train."""
    log.info("Waiting for scanner to collect symbols...")
    for _ in range(30):
        top = scanner.get_top_symbols(10)
        if top:
            break
        time.sleep(2)

    symbols = [s.symbol for s in scanner.get_top_symbols(10)]
    if not symbols:
        symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
                   "ADAUSDT", "AVAXUSDT", "DOGEUSDT", "LINKUSDT", "DOTUSDT"]

    log.info(f"Training on {len(symbols)} symbols: {symbols}")

    def _train():
        try:
            trainer.run_full_training(symbols)
        except Exception as e:
            log.error(f"Initial training error: {e}", exc_info=True)

    t = threading.Thread(target=_train, daemon=True, name="initial_training")
    t.start()

    # Wait up to 10 minutes for training to complete or proceed anyway
    t.join(timeout=600)
    if t.is_alive():
        log.warning("Training still running — bot will start with partial models")


def _start_incremental_retrain_loop(trainer, interval_hours: float) -> None:
    _MONTHLY_RETRAIN_DAYS = 30   # full walk-forward retrain every 30 days
    _MONTHLY_WINDOW_DAYS  = 30   # use 30-day rolling window for full retrain

    def _loop():
        # First run: fire after 10 minutes to let the system settle.
        # Skip if RAM > 80% to prevent OOM crashes on startup.
        time.sleep(600)
        try:
            import psutil as _psu
            ram_pct = _psu.virtual_memory().percent
            if ram_pct > 80:
                log.warning(f"Startup incremental update SKIPPED (RAM={ram_pct:.0f}% > 80%)")
            else:
                log.info("Startup incremental update (10-min delay)...")
                trainer.incremental_update()
                log.info("Startup incremental update complete")
        except Exception as e:
            log.error(f"Startup incremental error: {e}")

        last_full_retrain_ts = time.time()   # track when we last ran full retrain

        # Subsequent runs: every interval_hours
        while True:
            time.sleep(interval_hours * 3600)
            try:
                log.info("Starting incremental model update...")
                trainer.incremental_update()
                log.info("Incremental update complete")
            except Exception as e:
                log.error(f"Incremental retrain error: {e}")

            # Monthly full retrain with rolling 30-day window.
            # Prevents model from memorising stale patterns older than a month.
            days_since_full = (time.time() - last_full_retrain_ts) / 86_400
            if days_since_full >= _MONTHLY_RETRAIN_DAYS:
                try:
                    log.info(f"Monthly full retrain — rolling {_MONTHLY_WINDOW_DAYS}-day "
                             f"walk-forward window (last full: {days_since_full:.1f}d ago)")
                    from trading.scanner import SymbolScanner as _SS
                    _sym_list = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
                    # Pass window_days so build_dataset_from_ohlcv fetches only 30 days
                    trainer.run_full_training(
                        _sym_list,
                        window_days=_MONTHLY_WINDOW_DAYS,
                    )
                    last_full_retrain_ts = time.time()
                    log.info("Monthly full retrain complete")
                except Exception as e:
                    log.error(f"Monthly full retrain error: {e}")

    t = threading.Thread(target=_loop, daemon=True, name="retrain_loop")
    t.start()


def _train_hmm_at_startup() -> None:
    """Train HMM regime detector immediately on startup using BTCUSDT 1h data.
    Called in background so it doesn't block the dashboard launch."""
    def _do():
        try:
            import time as _time
            _time.sleep(15)  # let websocket + scanner settle first
            from analysis.signal_processor import get_hmm
            hmm = get_hmm()
            if hmm.is_trained:
                return
            from data.market_data import get_ohlcv as _get_ohlcv
            df = _get_ohlcv("BTCUSDT", "1h", limit=2000)
            if df is not None and len(df) > 100:
                hmm.fit(df)
                from core.logger import get_logger as _gl
                _gl("main").info(
                    "HMM regime detector trained on BTCUSDT 1h at startup — "
                    "regime column will now be populated for all future trades")
        except Exception as _e:
            pass
    import threading as _thr
    _thr.Thread(target=_do, daemon=True, name="hmm-startup").start()


def _print_status(trader, risk_manager) -> None:
    try:
        summary = trader.get_portfolio_summary()
        rs      = risk_manager.get_status()
        log.info(
            f"STATUS | Capital: ${summary.get('capital', 0):.2f} | "
            f"Open: {rs.get('open_positions', 0)} | "
            f"Heat: {rs.get('heat_pct', 0):.1f}% | "
            f"Daily PnL: ${rs.get('daily_pnl', 0):+.2f} | "
            f"Kill: {rs.get('kill_switch', False)}"
        )
    except Exception:
        pass


def _install_signal_handlers(active_trader, scanner, optimizer,
                               telegram, ws_manager) -> None:
    def _shutdown(signum, frame):
        log.info(f"Signal {signum} received — shutting down gracefully...")
        try:
            if active_trader and getattr(active_trader, "_running", False):
                active_trader.stop()
        except Exception:
            pass
        try:
            scanner.stop()
        except Exception:
            pass
        try:
            optimizer.stop()
        except Exception:
            pass
        try:
            telegram.stop()
        except Exception:
            pass
        try:
            ws_manager.stop()
        except Exception:
            pass
        try:
            from ai_civilization.hooks import civilization_shutdown
            civilization_shutdown()
        except Exception:
            pass
        log.info("Shutdown complete")
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)


if __name__ == "__main__":
    main()
