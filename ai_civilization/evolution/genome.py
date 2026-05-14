"""
Genome — evolvable representation of a strategy.

The genome is metadata about a strategy: which genes (parameters and biases)
define its behavior, lineage, performance, and the 5 ranking dimensions
(trust, robustness, anti-fragility, regime compatibility, overfitting risk,
confidence calibration). The actual *executable* strategy logic remains in
the bot's strategies/ folder; the genome captures everything that should be
mutated, crossbred, or selected against.
"""
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional


# ── Species (top-level classification — sub-species emerge from mutation) ──
SPECIES_MOMENTUM         = "momentum"
SPECIES_TREND            = "trend"
SPECIES_MEAN_REVERSION   = "mean_reversion"
SPECIES_BREAKOUT         = "breakout"
SPECIES_PATTERN          = "pattern"
SPECIES_VOLUME           = "volume"
SPECIES_STATISTICAL_ARB  = "statistical_arb"
SPECIES_ORDERFLOW        = "orderflow"
SPECIES_SENTIMENT        = "sentiment"
SPECIES_UNKNOWN          = "unknown"


# ── Status values ──────────────────────────────────────────────────────────
STATUS_ACTIVE     = "active"      # in production, allowed to trade
STATUS_SANDBOX    = "sandbox"     # under simulation only (Step 7)
STATUS_PROMOTED   = "promoted"    # passed sandbox, joined active rotation
STATUS_GRAVEYARD  = "graveyard"   # failed; preserved for resurrection
STATUS_SUSPENDED  = "suspended"   # temporarily halted by Coroner or MetaFail


@dataclass
class GeneSet:
    """The evolvable genes. Plain dicts/lists so JSON round-trips cleanly."""
    entry:           dict  = field(default_factory=dict)   # signal weights, thresholds
    exit:            dict  = field(default_factory=dict)   # SL/TP/trail/hold params
    risk:            dict  = field(default_factory=dict)   # sizing, leverage cap
    market_filters:  list  = field(default_factory=list)   # regime/vol filters
    timing:          dict  = field(default_factory=dict)   # hour-bucket bias, day-of-week
    regime_prefs:    dict  = field(default_factory=dict)   # {regime: weight}


@dataclass
class Genome:
    genome_id:         str
    strategy_name:     str
    species:           str
    generation:        int            = 0
    parent_genome_id:  Optional[str]  = None
    crossbreed_parents: list          = field(default_factory=list)

    genes:             GeneSet        = field(default_factory=GeneSet)

    # Performance from procedural / closed-trade data
    n_trades:          int            = 0
    win_rate:          float          = 0.0
    avg_pnl_pct:       float          = 0.0
    max_drawdown_pct:  float          = 0.0
    sharpe:            float          = 0.0

    # The 5 ranking dimensions (Step 7 keeps these calibrated)
    trust_score:                  float = 0.5
    robustness_score:             float = 0.5
    anti_fragility_score:         float = 0.5
    overfitting_risk_score:       float = 0.5
    confidence_calibration_score: float = 0.5
    regime_compatibility:         dict  = field(default_factory=dict)  # {regime: score}

    status:            str            = STATUS_ACTIVE
    created_at:        str            = ""
    last_active:       str            = ""

    mutation_history:  list           = field(default_factory=list)
    failure_signature: dict           = field(default_factory=dict)
    tags:              list           = field(default_factory=list)

    @classmethod
    def new(
        cls,
        strategy_name: str,
        species: str,
        genes: Optional[GeneSet] = None,
        parent_genome_id: Optional[str] = None,
        generation: int = 0,
    ) -> "Genome":
        ts = datetime.now(timezone.utc).isoformat()
        gid = (
            f"GEN-{species}-{strategy_name}-"
            f"{int(datetime.now(timezone.utc).timestamp() * 1000)}-"
            f"{uuid.uuid4().hex[:6]}"
        )
        return cls(
            genome_id=gid,
            strategy_name=strategy_name,
            species=species,
            generation=generation,
            parent_genome_id=parent_genome_id,
            genes=genes or GeneSet(),
            created_at=ts,
            last_active=ts,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Genome":
        gd = d.get("genes", {}) or {}
        genes = GeneSet(
            entry=dict(gd.get("entry", {}) or {}),
            exit=dict(gd.get("exit", {}) or {}),
            risk=dict(gd.get("risk", {}) or {}),
            market_filters=list(gd.get("market_filters", []) or []),
            timing=dict(gd.get("timing", {}) or {}),
            regime_prefs=dict(gd.get("regime_prefs", {}) or {}),
        )
        return cls(
            genome_id          = d["genome_id"],
            strategy_name      = d["strategy_name"],
            species            = d.get("species", SPECIES_UNKNOWN),
            generation         = int(d.get("generation", 0)),
            parent_genome_id   = d.get("parent_genome_id"),
            crossbreed_parents = list(d.get("crossbreed_parents", []) or []),
            genes              = genes,
            n_trades           = int(d.get("n_trades", 0)),
            win_rate           = float(d.get("win_rate", 0.0)),
            avg_pnl_pct        = float(d.get("avg_pnl_pct", 0.0)),
            max_drawdown_pct   = float(d.get("max_drawdown_pct", 0.0)),
            sharpe             = float(d.get("sharpe", 0.0)),
            trust_score        = float(d.get("trust_score", 0.5)),
            robustness_score   = float(d.get("robustness_score", 0.5)),
            anti_fragility_score          = float(d.get("anti_fragility_score", 0.5)),
            overfitting_risk_score        = float(d.get("overfitting_risk_score", 0.5)),
            confidence_calibration_score  = float(d.get("confidence_calibration_score", 0.5)),
            regime_compatibility          = dict(d.get("regime_compatibility", {}) or {}),
            status             = d.get("status", STATUS_ACTIVE),
            created_at         = d.get("created_at", ""),
            last_active        = d.get("last_active", ""),
            mutation_history   = list(d.get("mutation_history", []) or []),
            failure_signature  = dict(d.get("failure_signature", {}) or {}),
            tags               = list(d.get("tags", []) or []),
        )
