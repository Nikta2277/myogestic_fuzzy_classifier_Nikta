import re, sys
from pathlib import Path

repo = Path(sys.argv[1])
online = repo / "myogestic" / "gui" / "protocols" / "online.py"
text = online.read_text(encoding="utf-8")

changed = False

# (A) Replace dict-comprehension output system creation with safe loop
# Capture indentation from "self._output_systems__dict" line and re-indent the whole injected block.
patA = re.compile(
    r"(?P<indent>^[ \t]*)self\._output_systems__dict\s*=\s*\{\s*\n"
    r"(?P=indent)[ \t]*k:\s*v\(self\._main_window,\s*self\._model_interface\.model\.is_classifier\)\s*for\s*k,\s*v\s*in\s*current_output_map\.items\(\)\s*\n"
    r"(?P=indent)[ \t]*\}\s*$",
    re.M
)

m = patA.search(text)
if m and "Output systems created:" not in text:
    indent = m.group("indent")
    block = [
        "self._output_systems__dict = {}",
        "",
        "for k, cls in current_output_map.items():",
        "    try:",
        "        self._output_systems__dict[k] = cls(self._main_window, self._model_interface.model.is_classifier)",
        "    except Exception as e:",
        "        self._main_window.logger.print(",
        "            f\"Failed to create output system '{k}': {e}\",",
        "            LoggerLevel.ERROR,",
        "        )",
        "",
        "self._main_window.logger.print(",
        "    f\"Output systems created: {list(self._output_systems__dict.keys())}\",",
        "    LoggerLevel.INFO,",
        ")",
    ]
    repl = "\n".join(indent + line if line else "" for line in block)
    text = patA.sub(repl, text, count=1)
    changed = True

# (B) Remove your earlier 'lazy init' block that calls _update_output_systems() (if present)
patB = re.compile(
    r"(?s)\n[ \t]*#\s*Ensure output systems exist\s*\(lazy init\)\s*\n"
    r"[ \t]*if\s+len\(self\._output_systems__dict\)\s*==\s*0:\s*\n"
    r"[ \t]*try:\s*\n"
    r"[ \t]*self\._update_output_systems\(\)\s*\n"
    r"[ \t]*except\s+Exception:\s*\n"
    r"[ \t]*pass\s*\n"
)
if patB.search(text):
    text = patB.sub("\n", text)
    changed = True

if changed:
    online.write_text(text, encoding="utf-8")
    print("Patched OK:", online)
else:
    print("No changes applied (pattern not found or already patched).", online)
