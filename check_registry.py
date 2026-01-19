from myogestic.utils.config import CONFIG_REGISTRY
print("Has Fuzzy Base Classifier:", "Fuzzy Base Classifier" in CONFIG_REGISTRY.models_functions_map)
print("Models:", list(CONFIG_REGISTRY.models_functions_map.keys())[:20])
