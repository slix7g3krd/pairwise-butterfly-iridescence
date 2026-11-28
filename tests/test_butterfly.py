import pytest
import graphics.butterfly as mod

CASES = [
    ("btf_scale_frame", (1,)),
    ("btf_film_thickness", (1,)),
    ("btf_deform_normal", (1,)),
    ("btf_scale_lod", (1,)),
    ("btf_pigment_split", (1,)),
    ("btf_atlas_generation", (1,)),
    ("btf_wing_graph", (1,)),
    ("load_butterfly", (1,)),
    ("build_butterfly", (1,)),
    ("shade_butterfly", (1,)),
    ("validate_butterfly", (1,)),
    ("metrics_butterfly", (1,)),
    ("audit_butterfly", (1,)),
    ("fallback_butterfly", (1,)),
    ("determinism_butterfly", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
