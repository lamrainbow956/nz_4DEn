from pathlib import Path
import sys


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from run_inversion import build_fourdenvar_combined_output_path


def test_fourdenvar_combined_output_path_uses_short_filename():
    run_dir = Path("E:/CARBON-NZ/results") / (
        "cara_fourdenvar_grid3_small_osse_2023_08_tunedb_corr_physB_s050_"
        "bscale_x200_adaptive_f20_c8_b4_center60_priorcov_redesigned_osse_2023_08"
    )
    output_path = Path(build_fourdenvar_combined_output_path(run_dir))

    assert output_path.parent == run_dir
    assert output_path.name == "combined.nc"
    assert len(str(output_path.with_name("combined_distributed.nc"))) < 260
