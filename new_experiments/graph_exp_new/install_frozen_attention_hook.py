# install_frozen_attention_hook.py
from pathlib import Path
import shutil


path = Path(__file__).resolve().with_name("model_hop_masked_light_v2.py")
src = path.read_text(encoding="utf-8")

marker = "# Optional frozen attention intervention, evaluation only."
if marker in src:
    print(f"Already installed: {path}")
    raise SystemExit(0)

start = src.index("class HopMaskedMHA(")
end = src.index("class MultiHopMaskedMHA(", start)
block = src[start:end]

anchor = "        if self.training and self.attn_drop.p > 0:"
if block.count(anchor) != 1:
    raise RuntimeError(
        "Could not locate the unique pre-dropout insertion point in "
        "HopMaskedMHA.forward. File was not modified."
    )

insertion = '''        # Optional frozen attention intervention, evaluation only.
        # attn: B,H,N,N after softmax and before either value contraction.
        intervention = getattr(self, "frozen_attn_intervention", None)
        if intervention is not None:
            if self.training:
                raise RuntimeError("Frozen attention intervention is eval-only")
            attn = intervention(attn, per_head_mask, node_mask)

'''

block = block.replace(anchor, insertion + anchor, 1)
updated = src[:start] + block + src[end:]
compile(updated, str(path), "exec")

backup = path.with_name(path.name + ".before_frozen_test")
if not backup.exists():
    shutil.copy2(path, backup)

path.write_text(updated, encoding="utf-8")
print(f"Patched: {path}")
print(f"Backup:  {backup}")

