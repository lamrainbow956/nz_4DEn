from pathlib import Path

import yaml
from yaml.constructor import ConstructorError


WORKTREE_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
SOURCE_CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"

TARGET_CONFIGS = [
    (
        "config_fourdenvar_grid3_small_osse_2023_08_physbase_s300.yml",
        "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s300.yml",
        "cara_fourdenvar_grid3_small_osse_2023_08_physbase_s300",
        300.0,
    ),
    (
        "config_fourdenvar_grid3_small_osse_2023_08_physbase_s500.yml",
        "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s500.yml",
        "cara_fourdenvar_grid3_small_osse_2023_08_physbase_s500",
        500.0,
    ),
    (
        "config_fourdenvar_grid3_small_osse_2023_08_empirical_s1000.yml",
        "config_fourdenvar_grid3_small_osse_2023_08_tunedB_corr_s1000.yml",
        "cara_fourdenvar_grid3_small_osse_2023_08_empirical_s1000",
        1000.0,
    ),
]


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key ({key})",
                key_node.start_mark,
            )
        value = loader.construct_object(value_node, deep=deep)
        mapping[key] = value
    return mapping


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    construct_unique_mapping,
)


def load_yaml_strict(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.load(handle, Loader=UniqueKeyLoader)


def expected_config(template: dict, name: str, b_spatial_corr_len: float) -> dict:
    expected = dict(template)
    expected["name"] = name
    expected["B_spatial_corr_len"] = b_spatial_corr_len
    return expected


def test_physical_b_baseline_configs_match_tunedb_family():
    for target_filename, source_filename, expected_name, expected_corr_len in TARGET_CONFIGS:
        target_path = WORKTREE_CONFIG_DIR / target_filename
        source_path = SOURCE_CONFIG_DIR / source_filename

        assert target_path.exists(), f"Missing config file: {target_path}"
        assert source_path.exists(), f"Missing source template: {source_path}"

        target_config = load_yaml_strict(target_path)
        source_template = load_yaml(source_path)

        assert target_config == expected_config(source_template, expected_name, expected_corr_len)
        assert target_config["B_scale_static"] == 3.0e-08
        assert target_config["B_scale_flow"] == 1.5e-08
