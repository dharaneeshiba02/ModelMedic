"""Smart Chooser package (TRAIN/VALIDATION context, reward, bandit, baselines, interface)."""

from modelmedic.chooser.bandit import BANDIT_SCHEMA_VERSION, SmartChooser
from modelmedic.chooser.baselines import (
    FixedPlaybookBaseline,
    FixedPlaybookV2Baseline,
    OracleBaseline,
    RandomBaseline,
    TryEverythingBaseline,
)
from modelmedic.chooser.context import (
    CONTEXT_FEATURE_NAMES,
    CONTEXT_FEATURE_VERSION,
    DEFAULT_REPAIR_ACTION_IDS,
    build_context_vector,
    get_context_feature_value,
)
from modelmedic.chooser.grid import GRID_SCHEMA_VERSION, build_outcome_grid
from modelmedic.chooser.interface import (
    LLM_PAYLOAD_ALLOWLIST_KEYS,
    LLM_PAYLOAD_SCHEMA_VERSION,
    MAX_LLM_PAYLOAD_BYTES,
    STOP_ACTION,
    STOP_ACTION_ID,
    ActionSpec,
    Chooser,
    LLMOnlySlot,
    bandit_propose_then_llm_rerank,
    build_action_catalog,
    context_to_llm_payload,
    filter_available_actions,
    llm_shortlist_then_bandit,
)
from modelmedic.chooser.offline_eval import (
    ALLOWED_TRAINING_COLUMNS,
    BestSingleActionBaseline,
    ContextFreeBanditChooser,
    SplitMode,
    evaluate_offline,
    load_chooser_training_table,
)
from modelmedic.chooser.reward import (
    compute_reward,
    compute_validation_harm_elsewhere,
    select_best_candidate,
)

__all__ = [
    "ALLOWED_TRAINING_COLUMNS",
    "ActionSpec",
    "BANDIT_SCHEMA_VERSION",
    "BestSingleActionBaseline",
    "CONTEXT_FEATURE_NAMES",
    "CONTEXT_FEATURE_VERSION",
    "Chooser",
    "ContextFreeBanditChooser",
    "DEFAULT_REPAIR_ACTION_IDS",
    "FixedPlaybookBaseline",
    "FixedPlaybookV2Baseline",
    "GRID_SCHEMA_VERSION",
    "LLMOnlySlot",
    "LLM_PAYLOAD_ALLOWLIST_KEYS",
    "LLM_PAYLOAD_SCHEMA_VERSION",
    "MAX_LLM_PAYLOAD_BYTES",
    "OracleBaseline",
    "RandomBaseline",
    "STOP_ACTION",
    "STOP_ACTION_ID",
    "SmartChooser",
    "SplitMode",
    "TryEverythingBaseline",
    "bandit_propose_then_llm_rerank",
    "build_action_catalog",
    "build_context_vector",
    "build_outcome_grid",
    "compute_reward",
    "compute_validation_harm_elsewhere",
    "select_best_candidate",
    "context_to_llm_payload",
    "evaluate_offline",
    "filter_available_actions",
    "get_context_feature_value",
    "llm_shortlist_then_bandit",
    "load_chooser_training_table",
]
