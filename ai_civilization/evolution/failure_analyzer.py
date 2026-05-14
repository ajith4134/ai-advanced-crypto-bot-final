"""
FailurePatternAnalyzer — reads the last 20 failure signatures from the
genome graveyard and extracts common failure conditions to use as mutation
constraints.

Purpose: prevent the Mutation Engine from creating new genomes that share
the same conditions under which previous genomes died. If momentum genomes
consistently fail in high_volatility at hour 3 with positive funding, new
momentum mutations get a constraint: avoid those conditions.

Output: a dict of constraint hints passed to MutationEngine.mutate().
"""
from collections import Counter
from typing import Dict, List

from core.logger import get_logger

log = get_logger("civ.evolution.failure_analyzer")

# How many recent graveyard records to read
_SAMPLE_SIZE = 20
# A condition must appear in at least this fraction of failures to become a constraint
_THRESHOLD   = 0.40


class FailurePatternAnalyzer:

    def get_constraints(
        self,
        species:      str = "",
        regime:       str = "",
        hour:         int = -1,
        funding_state: str = "",   # "positive", "negative", "neutral"
    ) -> Dict:
        """
        Read the last _SAMPLE_SIZE failure signatures. Extract conditions that
        appear in >= _THRESHOLD fraction of failures. Return a constraints dict
        that MutationEngine can use to avoid the same failure patterns.

        Keys in returned dict:
          - avoid_regimes:  list of regime strings this species fails in
          - avoid_hours:    list of hour-of-day ints this species fails at
          - avoid_funding:  list of funding states this species fails with
          - failure_count:  how many signatures were read
        """
        try:
            from ai_civilization.evolution.graveyard import get_graveyard
            yard = get_graveyard()
            all_records: List[Dict] = yard.all()
            # Filter by species if provided, then take the most recent N
            if species:
                all_records = [r for r in all_records
                               if r.get("species", "") == species]
            records = all_records[-_SAMPLE_SIZE:]   # most recent first
        except Exception as e:
            log.debug(f"[FailureAnalyzer] graveyard read error: {e}")
            return {}

        if not records:
            return {}

        n = len(records)
        regime_ctr  = Counter()
        hour_ctr    = Counter()
        funding_ctr = Counter()

        for rec in records:
            ev = rec.get("evidence", {}) or {}
            r  = rec.get("regime_at_death") or ev.get("regime", "")
            h  = ev.get("hour_at_death", -1)
            f  = ev.get("funding_state", "")

            if r:
                regime_ctr[r] += 1
            if isinstance(h, int) and h >= 0:
                hour_ctr[h] += 1
            if f:
                funding_ctr[f] += 1

        avoid_regimes  = [r for r, c in regime_ctr.items()
                          if c / n >= _THRESHOLD]
        avoid_hours    = [h for h, c in hour_ctr.items()
                          if c / n >= _THRESHOLD]
        avoid_funding  = [f for f, c in funding_ctr.items()
                          if c / n >= _THRESHOLD]

        constraints = {
            "avoid_regimes":  avoid_regimes,
            "avoid_hours":    avoid_hours,
            "avoid_funding":  avoid_funding,
            "failure_count":  n,
        }

        if avoid_regimes or avoid_hours or avoid_funding:
            log.info(
                f"[FailureAnalyzer] species='{species}' → "
                f"avoid_regimes={avoid_regimes} "
                f"avoid_hours={avoid_hours} "
                f"avoid_funding={avoid_funding} "
                f"(from {n} signatures)"
            )
        return constraints


_singleton: FailurePatternAnalyzer = None


def get_failure_analyzer() -> FailurePatternAnalyzer:
    global _singleton
    if _singleton is None:
        _singleton = FailurePatternAnalyzer()
    return _singleton
