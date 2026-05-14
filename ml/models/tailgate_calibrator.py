"""
AdaptiveTailgateCalibrator — learns per-segment profit tailgating thresholds
from historical closed trade data.

Segment keys:
  3-part (global):  strategy|trade_type|experiment_idea
  4-part (symbol):  strategy|trade_type|experiment_idea|SYMBOL  (used when n >= 15)

Per-segment learns (all 7 design decisions locked in research session):
  1. activation_pct         = max(p75_mae_pct, p25_mfe_pct)  — above noise floor
  2. activation_usdt        = max(p75_mae_cap, p25_mfe_cap) * capital  — capital-normalised
  3. trail_dist_pct         = p50(mfe_at_close - pnl_at_close) from trailing_stop exits
  4. trail_long/short       = direction-split trail when n_dir >= 10
  5. capture_rate           = mean(pnl / peak_profit_usdt) — dashboard monitoring only
  6. symbol-specific key    used when symbol-level n >= 15, else falls back to global
  7. hard floor/ceiling guards on every output parameter

Cold-start blending:
  n < 5   → 100% hardcoded defaults (no regression on new segments)
  n = 5   → 0% learned blended in
  n = 20  → 100% learned (fully data-driven)
  5-20    → linear blend

Hardcoded defaults (fallback per trade_type):
  standard:    act_pct=2.0  act_usdt_factor=0.05  trail=1.2
  exploration: act_pct=0.5  act_usdt_factor=0.10  trail=0.4
  recovery:    act_pct=1.0  act_usdt_factor=0.05  trail=0.8
"""

import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.logger import get_logger

log = get_logger("tailgate_calibrator")

_SAVE_PATH = Path("storage/tailgate_calibration.json")

_DEFAULTS = {
    "standard":    {"act_pct": 2.0,  "act_usdt_factor": 0.05, "trail": 1.2},
    "exploration": {"act_pct": 0.5,  "act_usdt_factor": 0.10, "trail": 0.4},
    "recovery":    {"act_pct": 1.0,  "act_usdt_factor": 0.05, "trail": 0.8},
}

_MIN_BLEND_START      = 5    # below: 100% hardcoded
_MIN_BLEND_FULL       = 20   # at or above: 100% learned
_MIN_SYMBOL_TIER      = 15   # min trades for symbol-specific key to activate
_MIN_DIR_SPLIT        = 10   # min trades per direction for direction-split trail

# Floor / ceiling guards
_ACT_PCT_FLOOR         = 0.05
_ACT_PCT_CEIL          = 8.0
_ACT_USDT_FACTOR_FLOOR = 0.002   # e.g. $0.20 on a $100 trade
_ACT_USDT_FACTOR_CEIL  = 0.80    # e.g. $80 on a $100 trade
_TRAIL_FLOOR           = 0.05
_TRAIL_CEIL            = 2.5


# ── Helpers ───────────────────────────────────────────────────────────────────

def _key(strategy: str, trade_type: str, idea: str, symbol: str = "") -> str:
    s  = (strategy   or "unknown").strip()
    tt = (trade_type or "standard").strip()
    id_ = (idea      or "none").strip() or "none"
    if symbol:
        return f"{s}|{tt}|{id_}|{symbol.upper()}"
    return f"{s}|{tt}|{id_}"


def _pct(arr: List[float], q: float) -> float:
    if not arr:
        return 0.0
    return float(np.percentile(arr, q))


def _blend(learned: float, default: float, n: int) -> float:
    if n <= _MIN_BLEND_START:
        return default
    w = min(1.0, (n - _MIN_BLEND_START) / (_MIN_BLEND_FULL - _MIN_BLEND_START))
    return w * learned + (1.0 - w) * default


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ── Segment data container ────────────────────────────────────────────────────

class _SegData:
    """Rolling per-segment statistics (max 200 samples per list)."""

    __slots__ = (
        "n",
        "mfe_pct",          # unleveraged MFE % at trade close
        "mae_pct",          # unleveraged MAE % at trade close
        "mfe_cap",          # mfe as fraction of capital (mfe_pct/100)
        "mae_cap",          # mae as fraction of capital (mae_pct/100)
        "drawback",         # mfe_at_close_pct - pnl_at_close_pct (trailing_stop exits)
        "drawback_long",
        "drawback_short",
        "capture",          # pnl_usdt / peak_profit_usdt
        "n_long", "n_short",
    )
    _MAX = 200
    _MAX_DB = 100

    def __init__(self):
        self.n             = 0
        self.mfe_pct:       List[float] = []
        self.mae_pct:       List[float] = []
        self.mfe_cap:       List[float] = []
        self.mae_cap:       List[float] = []
        self.drawback:      List[float] = []
        self.drawback_long: List[float] = []
        self.drawback_short:List[float] = []
        self.capture:       List[float] = []
        self.n_long  = 0
        self.n_short = 0

    def _push(self, lst: List[float], v: float, cap: int) -> None:
        lst.append(v)
        if len(lst) > cap:
            lst.pop(0)

    def add(self, mfe_pct: float, mae_pct: float,
            capital_usdt: float, pnl_usdt: float, peak_profit_usdt: float,
            exit_reason: str, direction: int,
            mfe_at_exit_pct: float = 0.0,
            pnl_at_exit_pct: float = 0.0) -> None:
        self.n += 1
        cap = max(capital_usdt, 1.0)

        self._push(self.mfe_pct, mfe_pct, self._MAX)
        self._push(self.mae_pct, mae_pct, self._MAX)
        self._push(self.mfe_cap, mfe_pct / 100.0, self._MAX)
        self._push(self.mae_cap, mae_pct / 100.0, self._MAX)

        # Capture rate
        if peak_profit_usdt > 0 and pnl_usdt is not None:
            cr = pnl_usdt / peak_profit_usdt
            if -2.0 < cr < 3.0:
                self._push(self.capture, cr, self._MAX)

        # Drawback: only from trailing / optimal stop exits
        if exit_reason in ("trailing_stop", "optimal_stop"):
            db = (mfe_at_exit_pct or mfe_pct) - (pnl_at_exit_pct or 0.0)
            if 0.0 < db < 20.0:
                self._push(self.drawback, db, self._MAX_DB)
                if direction == 1:
                    self._push(self.drawback_long, db, self._MAX_DB)
                    self.n_long += 1
                elif direction == -1:
                    self._push(self.drawback_short, db, self._MAX_DB)
                    self.n_short += 1

    def to_dict(self) -> Dict:
        return {
            "n":              self.n,
            "mfe_pct":        self.mfe_pct,
            "mae_pct":        self.mae_pct,
            "mfe_cap":        self.mfe_cap,
            "mae_cap":        self.mae_cap,
            "drawback":       self.drawback,
            "drawback_long":  self.drawback_long,
            "drawback_short": self.drawback_short,
            "capture":        self.capture,
            "n_long":         self.n_long,
            "n_short":        self.n_short,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "_SegData":
        obj = cls()
        obj.n              = d.get("n", 0)
        obj.mfe_pct        = list(d.get("mfe_pct",        []))
        obj.mae_pct        = list(d.get("mae_pct",        []))
        obj.mfe_cap        = list(d.get("mfe_cap",        []))
        obj.mae_cap        = list(d.get("mae_cap",        []))
        obj.drawback       = list(d.get("drawback",       []))
        obj.drawback_long  = list(d.get("drawback_long",  []))
        obj.drawback_short = list(d.get("drawback_short", []))
        obj.capture        = list(d.get("capture",        []))
        obj.n_long         = d.get("n_long",  0)
        obj.n_short        = d.get("n_short", 0)
        return obj


# ── Main calibrator ───────────────────────────────────────────────────────────

class AdaptiveTailgateCalibrator:
    """
    Learns and serves per-segment profit tailgating thresholds.

    At bot startup call bootstrap_from_db() once to seed from all closed trades.
    At register_trade() call get_activation() for per-trade learned thresholds.
    At trade close   call record_closed_trade() to update the segment.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._segs: Dict[str, _SegData] = {}
        self._load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        try:
            if _SAVE_PATH.exists():
                with open(_SAVE_PATH) as f:
                    raw = json.load(f)
                for k, v in raw.items():
                    self._segs[k] = _SegData.from_dict(v)
                log.info(f"TailgateCalibrator: loaded {len(self._segs)} segments")
        except Exception as e:
            log.debug(f"TailgateCalibrator: load failed ({e}), starting fresh")

    def _save(self) -> None:
        try:
            _SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(_SAVE_PATH, "w") as f:
                json.dump({k: v.to_dict() for k, v in self._segs.items()}, f)
        except Exception as e:
            log.debug(f"TailgateCalibrator: save failed: {e}")

    # ── Bootstrap from DB ─────────────────────────────────────────────────────

    def bootstrap_from_db(self) -> None:
        """
        Seeds calibrator from all closed trades in DB.
        Safe to call at startup even if calibration file already exists —
        existing in-memory data is merged with DB records.
        """
        try:
            from database.db_manager import get_closed_trades
            trades = get_closed_trades(limit=5000)
            if not trades:
                return
            added = 0
            for t in trades:
                try:
                    strategy  = str(t.get("strategy")        or "unknown")
                    ttype     = str(t.get("trade_type")      or "standard")
                    idea      = str(t.get("experiment_idea") or "none")
                    symbol    = str(t.get("symbol")          or "")
                    mfe_pct   = float(t.get("mfe_ratio")       or 0.0)
                    mae_pct   = float(t.get("mae_ratio")       or 0.0)
                    capital   = float(t.get("capital_usdt")    or 1.0)
                    pnl       = float(t.get("pnl_usdt")        or 0.0)
                    peak      = float(t.get("peak_profit_usdt")or 0.0)
                    exit_r    = str(t.get("exit_reason")      or "")
                    direction = int(t.get("direction")         or 0)

                    if mfe_pct <= 0 and mae_pct <= 0:
                        continue

                    # For DB records we don't have mfe_at_exit separately;
                    # use mfe_pct as best approximation and derive pnl_at_exit
                    pnl_at_exit_pct = (pnl / max(capital, 1.0)) * 100.0

                    self._add(strategy, ttype, idea, symbol,
                              mfe_pct, mae_pct, capital, pnl, peak,
                              exit_r, direction,
                              mfe_at_exit_pct=mfe_pct,
                              pnl_at_exit_pct=pnl_at_exit_pct)
                    added += 1
                except Exception:
                    pass

            self._save()
            log.info(
                f"TailgateCalibrator: bootstrapped {added}/{len(trades)} trades "
                f"→ {len(self._segs)} segments"
            )
        except Exception as e:
            log.warning(f"TailgateCalibrator: bootstrap_from_db failed: {e}")

    # ── Internal add ─────────────────────────────────────────────────────────

    def _add(self, strategy: str, ttype: str, idea: str, symbol: str,
             mfe_pct: float, mae_pct: float, capital: float,
             pnl_usdt: float, peak_profit_usdt: float,
             exit_reason: str, direction: int,
             mfe_at_exit_pct: float = 0.0,
             pnl_at_exit_pct: float = 0.0) -> None:
        for k in (_key(strategy, ttype, idea),
                  _key(strategy, ttype, idea, symbol) if symbol else None):
            if k is None:
                continue
            if k not in self._segs:
                self._segs[k] = _SegData()
            self._segs[k].add(
                mfe_pct, mae_pct, capital, pnl_usdt, peak_profit_usdt,
                exit_reason, direction, mfe_at_exit_pct, pnl_at_exit_pct,
            )

    # ── Public record API ─────────────────────────────────────────────────────

    def record_closed_trade(self, strategy: str, trade_type: str, idea: str,
                             symbol: str,
                             mfe_pct: float, mae_pct: float,
                             capital_usdt: float, pnl_usdt: float,
                             peak_profit_usdt: float,
                             exit_reason: str, direction: int,
                             mfe_at_exit_pct: float = 0.0,
                             pnl_at_exit_pct: float = 0.0) -> None:
        with self._lock:
            self._add(strategy, trade_type, idea, symbol,
                      mfe_pct, mae_pct, capital_usdt, pnl_usdt, peak_profit_usdt,
                      exit_reason, direction, mfe_at_exit_pct, pnl_at_exit_pct)
            self._save()

    # ── Public query API ──────────────────────────────────────────────────────

    def get_activation(self, strategy: str, trade_type: str, idea: str,
                       symbol: str, capital_usdt: float,
                       direction: int = 0) -> Tuple[float, float, float]:
        """
        Returns (activation_pct, activation_usdt, trail_dist_pct).

        Tries symbol-specific 4-part key first (when n >= 15),
        falls back to global 3-part key, then to hardcoded defaults.
        """
        with self._lock:
            seg = None
            k4  = _key(strategy, trade_type, idea, symbol)
            k3  = _key(strategy, trade_type, idea)

            if symbol and k4 in self._segs and self._segs[k4].n >= _MIN_SYMBOL_TIER:
                seg = self._segs[k4]
                log.debug(
                    f"TailgateCalibrator [{k4}]: symbol tier active n={seg.n}"
                )
            elif k3 in self._segs:
                seg = self._segs[k3]

            return self._compute(seg, trade_type, capital_usdt, direction)

    def get_all_segment_stats(self) -> List[Dict]:
        """Dashboard: returns per-segment summary sorted by sample count desc."""
        with self._lock:
            out = []
            for k, seg in sorted(self._segs.items(), key=lambda x: -x[1].n):
                parts = k.split("|")
                n     = seg.n
                w     = min(1.0, max(0.0,
                    (n - _MIN_BLEND_START) /
                    max(1, _MIN_BLEND_FULL - _MIN_BLEND_START)))

                l_pct, l_cap, l_trail = self._learned(seg)
                cap_rate = (float(np.mean(seg.capture))
                            if seg.capture else None)

                out.append({
                    "key":          k,
                    "parts":        parts,
                    "n":            n,
                    "weight":       round(w, 2),
                    "act_pct":      round(l_pct,   3),
                    "act_cap_f":    round(l_cap,   4),
                    "trail_pct":    round(l_trail, 3),
                    "capture_rate": round(cap_rate, 2) if cap_rate is not None else None,
                })
            return out

    # ── Internal computation ──────────────────────────────────────────────────

    @staticmethod
    def _defaults(trade_type: str) -> Tuple[float, float, float]:
        d = _DEFAULTS.get(trade_type) or _DEFAULTS["standard"]
        return d["act_pct"], d["act_usdt_factor"], d["trail"]

    @staticmethod
    def _learned(seg: _SegData) -> Tuple[float, float, float]:
        """Raw learned values (no blending, no guards)."""
        mfe_p25 = _pct(seg.mfe_pct, 25)
        mae_p75 = _pct(seg.mae_pct, 75)
        act_pct = max(mfe_p25, mae_p75)

        mfe_cap_p25 = _pct(seg.mfe_cap, 25)
        mae_cap_p75 = _pct(seg.mae_cap, 75)
        act_cap     = max(mfe_cap_p25, mae_cap_p75)

        if len(seg.drawback) >= 5:
            trail = _pct(seg.drawback, 50)
        else:
            mfe_p75 = _pct(seg.mfe_pct, 75)
            trail   = max(0.1, (mfe_p75 - mfe_p25) * 0.25)

        return act_pct, act_cap, trail

    def _compute(self, seg: Optional[_SegData], trade_type: str,
                 capital_usdt: float, direction: int) -> Tuple[float, float, float]:
        d_pct, d_cap, d_trail = self._defaults(trade_type)
        cap = max(capital_usdt, 1.0)

        if seg is None or seg.n < _MIN_BLEND_START:
            return d_pct, _clip(d_cap * cap, 0.15, 80.0), d_trail

        n = seg.n
        l_pct, l_cap, l_trail = self._learned(seg)

        # Direction-split trail when enough data per direction
        if direction == 1 and seg.n_long >= _MIN_DIR_SPLIT and seg.drawback_long:
            l_trail = _pct(seg.drawback_long, 50)
        elif direction == -1 and seg.n_short >= _MIN_DIR_SPLIT and seg.drawback_short:
            l_trail = _pct(seg.drawback_short, 50)

        # Blend learned vs default
        act_pct   = _blend(l_pct,   d_pct,  n)
        act_cap   = _blend(l_cap,   d_cap,  n)
        trail     = _blend(l_trail, d_trail, n)

        # Floor / ceiling guards
        act_pct = _clip(act_pct, _ACT_PCT_FLOOR,         _ACT_PCT_CEIL)
        act_cap = _clip(act_cap, _ACT_USDT_FACTOR_FLOOR, _ACT_USDT_FACTOR_CEIL)
        trail   = _clip(trail,   _TRAIL_FLOOR,            _TRAIL_CEIL)

        # Hard USDT absolute floor/ceiling regardless of capital size
        act_usdt = _clip(act_cap * cap, 0.15, 80.0)

        return act_pct, act_usdt, trail


# ── Singleton accessor ────────────────────────────────────────────────────────

_instance: Optional[AdaptiveTailgateCalibrator] = None
_inst_lock = threading.Lock()


def get_tailgate_calibrator() -> AdaptiveTailgateCalibrator:
    global _instance
    if _instance is None:
        with _inst_lock:
            if _instance is None:
                _instance = AdaptiveTailgateCalibrator()
    return _instance
