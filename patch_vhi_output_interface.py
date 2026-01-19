from pathlib import Path
import re

p = Path(r"myogestic\gui\widgets\visual_interfaces\virtual_hand_interface\output_interface.py")
txt = p.read_text(encoding="utf-8")

# Make a backup
bak = p.with_suffix(p.suffix + ".bak")
bak.write_text(txt, encoding="utf-8")

# Replace the single-line mapping return with a safe unwrapping block
pattern = r"return\s+PREDICTION2INTERFACE_MAP\[prediction\]\.encode\(\"utf-8\"\)"
replacement = """# prediction can be int OR [int, probs] OR (int, probs, ...)
        if isinstance(prediction, (list, tuple)):
            prediction = prediction[0]
        try:
            import numpy as np
            if isinstance(prediction, np.ndarray):
                prediction = prediction.reshape(-1)[0]
        except Exception:
            pass

        prediction = int(prediction)
        return PREDICTION2INTERFACE_MAP[prediction].encode("utf-8")"""

new_txt, n = re.subn(pattern, replacement, txt, count=1)
if n != 1:
    raise RuntimeError(f"Patch failed: expected 1 replacement, got {n}. Check the file content.")

p.write_text(new_txt, encoding="utf-8")
print("Patched OK:", p)
