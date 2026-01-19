from myogestic.utils.config import CONFIG_REGISTRY

# try common attribute names (depends on your CONFIG_REGISTRY implementation)
candidates = ["output_systems_map", "output_systems", "output_system_map", "output_systems_functions_map"]
for name in candidates:
    if hasattr(CONFIG_REGISTRY, name):
        obj = getattr(CONFIG_REGISTRY, name)
        try:
            keys = list(obj.keys())
        except Exception:
            keys = None
        print(name, "exists. keys:", keys)
        break
else:
    print("No known output-system attribute found on CONFIG_REGISTRY.")

print("Visual interfaces (if present):",
      list(getattr(CONFIG_REGISTRY, "visual_interfaces_map", {}).keys()) if hasattr(CONFIG_REGISTRY,"visual_interfaces_map") else "N/A")
