"""Pre-training rule identifiability checker, residual ledger, quotient certificates, and adapter tools."""
from .adapter_card import adapter_weight_hashes, render_adapter_card, sha256_file
from .certificate import (
    Certificate,
    Expected,
    admit,
    canonical_json_bytes,
    canonical_residuals,
    sha256_canonical,
)
from .ledger import (
    STATUS_CONFIRMED,
    STATUS_FAILED,
    STATUS_RESIDUAL,
    STATUS_STOPPED,
    evaluate_multi_seed,
    match_single_run,
)
from .precheck import check_matched_conditions, check_rule_identifiability, check_seed_power

__all__ = [
    "Certificate",
    "Expected",
    "STATUS_CONFIRMED",
    "STATUS_FAILED",
    "STATUS_RESIDUAL",
    "STATUS_STOPPED",
    "adapter_weight_hashes",
    "admit",
    "canonical_json_bytes",
    "canonical_residuals",
    "check_matched_conditions",
    "check_rule_identifiability",
    "check_seed_power",
    "evaluate_multi_seed",
    "match_single_run",
    "render_adapter_card",
    "sha256_canonical",
    "sha256_file",
]
