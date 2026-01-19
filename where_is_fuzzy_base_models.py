from myogestic.utils.config import CONFIG_REGISTRY

fn = CONFIG_REGISTRY.models_functions_map["Fuzzy Base Classifier"]
print("functions module:", fn)
try:
    import inspect
    import myogestic.models.fuzzy_base_models as m 
    print("fuzzy_base_models file:", m.__file__) 
except Exception as e:
    print("Could not print file via import:", e)
