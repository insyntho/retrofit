"""Standard Antimony model serializer."""

import re
from collections.abc import Sequence


def sanitize_symbol(name: str) -> str:
    """Convert an arbitrary column header into a valid Antimony identifier."""
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", name.strip())
    if not cleaned:
        return "Y"
    if cleaned[0].isdigit():
        return f"S_{cleaned}"
    return cleaned


def format_antimony_model(
    model_name: str,
    species_inits: Sequence[tuple[str, float]],
    reactions: Sequence[str],
    params: Sequence[tuple[str, float]],
) -> str:
    """Format species, reactions, and fitted constants into a runnable Antimony block."""
    safe_name = sanitize_symbol(model_name)
    lines = [f"model {safe_name}()"]

    if species_inits:
        spec_str = ", ".join(f"{sanitize_symbol(s)} = {v:.4g}" for s, v in species_inits)
        lines.append(f"  species {spec_str};")

    for idx, rxn in enumerate(reactions, start=1):
        lines.append(f"  J{idx}: {rxn};")

    for p_name, p_val in params:
        lines.append(f"  {sanitize_symbol(p_name)} = {p_val:.4g};")

    lines.append("end")
    return "\n".join(lines)
