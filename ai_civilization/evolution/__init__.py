"""
Evolution — strategy genomes, lineage, species, graveyard.

Step 6 builds the *data* layer:
  - Genome dataclass: evolvable representation of every strategy
  - GenomeRegistry: persistent population (storage/ai_civilization/strategy_genomes.json)
  - Species classifier: groups genomes into momentum / trend / mean_reversion / etc
  - Graveyard: failed strategies preserved with failure signatures (resurrectable)
  - Seeder: converts your existing bot strategies into genome stubs

Step 7 builds *operations* on top: mutation, crossbreeding, sandbox testing,
ranking. Mutation is governed — only meta-councils + reflection trigger it.
"""
from ai_civilization.evolution.genome     import (
    Genome, GeneSet,
    SPECIES_MOMENTUM, SPECIES_TREND, SPECIES_MEAN_REVERSION,
    SPECIES_BREAKOUT, SPECIES_PATTERN, SPECIES_VOLUME,
    SPECIES_STATISTICAL_ARB, SPECIES_ORDERFLOW, SPECIES_SENTIMENT,
    SPECIES_UNKNOWN,
)
from ai_civilization.evolution.registry        import GenomeRegistry, get_genome_registry
from ai_civilization.evolution.species         import classify_species, all_species
from ai_civilization.evolution.graveyard       import Graveyard, get_graveyard
from ai_civilization.evolution.seed            import seed_genomes
from ai_civilization.evolution.mutation_engine import MutationEngine, get_mutation_engine
from ai_civilization.evolution.crossbreeder    import Crossbreeder, get_crossbreeder
from ai_civilization.evolution.sandbox         import SandboxWorld, SimResult, simulate_genome
from ai_civilization.evolution.ranking         import calibrate_all, rank_top
from ai_civilization.evolution.shadow_trader   import ShadowTrader, get_shadow_trader

__all__ = [
    "Genome", "GeneSet",
    "SPECIES_MOMENTUM", "SPECIES_TREND", "SPECIES_MEAN_REVERSION",
    "SPECIES_BREAKOUT", "SPECIES_PATTERN", "SPECIES_VOLUME",
    "SPECIES_STATISTICAL_ARB", "SPECIES_ORDERFLOW", "SPECIES_SENTIMENT",
    "SPECIES_UNKNOWN",
    "GenomeRegistry", "get_genome_registry",
    "classify_species", "all_species",
    "Graveyard", "get_graveyard",
    "seed_genomes",
    "MutationEngine",  "get_mutation_engine",
    "Crossbreeder",    "get_crossbreeder",
    "SandboxWorld",    "SimResult", "simulate_genome",
    "calibrate_all",   "rank_top",
    "ShadowTrader",    "get_shadow_trader",
]
