"""Config loading and merging utilities."""
import os
import yaml


def load_yaml(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}


def merge_configs(*configs) -> dict:
    """Merge dicts left-to-right (later values override earlier)."""
    merged = {}
    for cfg in configs:
        if cfg:
            merged.update(cfg)
    return merged


def save_yaml(cfg: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)


# bce uses only tuned/base.yaml; oracle and swad read tuned/<method>.yaml if it exists (the paper's runs had none).
_NO_METHOD_TUNED = {'bce'}
_OPTIONAL_METHOD_TUNED = {'oracle', 'swad'}


def _tuned_name(method: str) -> str:
    """Name of the tuned yaml a method reads: ablations and study variants share the file of their parent method."""
    if method == 'a6_no_bank':                 # LD-MixStyle without the style bank
        return 'ld_mixstyle'
    if 'efdmix_gc' in method:                  # LD-EFDMix-GC ablations / attention-quality study
        return 'ld_efdmix_gc'
    return method


def load_config(base_config_path: str,
                method_config_path: str = None,
                tuned_dir: str = None,
                method: str = None,
                extra_overrides: dict = None) -> dict:
    """
    Load and merge configs in priority order (lowest → highest):

        1. base_config.yaml          (shared defaults)
        2. method_config_path        (method defaults from configs/baselines/ etc.)
        3. tuned/base.yaml           (tuned shared HPs: learning rates, weight decay)
        4. tuned/<method>.yaml       (tuned method-specific HPs)
        5. extra_overrides           (CLI overrides, --extra_config files)

    Levels 1-3 and 5 are optional. Level 4 is required for every method except bce (never read), oracle and swad.
    """
    cfg = load_yaml(base_config_path)

    if method_config_path and os.path.isfile(method_config_path):
        cfg = merge_configs(cfg, load_yaml(method_config_path))

    if tuned_dir:
        base_tuned = os.path.join(tuned_dir, 'base.yaml')
        if os.path.isfile(base_tuned):
            cfg = merge_configs(cfg, load_yaml(base_tuned))
            print(f"[HPO] Loaded {base_tuned}")

        if method and method not in _NO_METHOD_TUNED:
            method_tuned = os.path.join(tuned_dir, f'{_tuned_name(method)}.yaml')
            if os.path.isfile(method_tuned):
                cfg = merge_configs(cfg, load_yaml(method_tuned))
                print(f"[HPO] Loaded {method_tuned}")
            elif method not in _OPTIONAL_METHOD_TUNED:
                raise FileNotFoundError(f"No tuned config for method '{method}': expected {method_tuned} "
                                        f"(run tune.py for it, or train with --no_hpo)")

    if extra_overrides:
        cfg = merge_configs(cfg, extra_overrides)

    return cfg
