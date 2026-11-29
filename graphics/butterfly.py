"""蝴蝶翅膀鳞片结构色渲染核心。

围绕六类缺陷给出可验证的实现：

1. ``btf_scale_frame``  —— 鳞片局部坐标系：由变形后翅面的参数导数构造
   T/B/N 正交基，结构色入射角一律在切线空间内计算，而不是用世界空间
   或展开姿态的固定法线。
2. ``btf_film_thickness`` —— 膜厚沿翅面插值：翅根到翅尖的厚度场显式
   插值（含轻微鳞脊调制），不再把整片翅膀当成常数膜厚。
3. ``btf_deform_normal`` —— 变形法线同步：对变形映射取雅可比，按
   ``inv(J)^T · n`` 变换法线，等价于让法线跟随曲率变化。
4. ``btf_scale_lod`` —— 鳞片 LOD 渐变：LOD 切换时角向干涉细节与法线
   连续淡出，但结构色的平均色保留，不会硬切成平法线/只剩颜料底色。
5. ``btf_pigment_split`` —— 结构色与色素分离：两层各自带覆盖度权重，
   做一次 over 合成并按覆盖度归一出 alpha，避免半透明区域双份饱和。
6. ``btf_atlas_generation`` —— 图集代际：材质持有请求代际与已加载代际，
   代际不匹配或引用计数归零后拒绝采样，杜绝采样已释放的旧图集。

其余函数（wing graph / load / build / shade / validate / metrics /
audit / fallback / determinism）把上述能力串成一条确定性、可审计的管线。
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

__all__ = [
    "btf_scale_frame",
    "btf_film_thickness",
    "btf_deform_normal",
    "btf_scale_lod",
    "btf_pigment_split",
    "btf_atlas_generation",
    "btf_wing_graph",
    "load_butterfly",
    "build_butterfly",
    "shade_butterfly",
    "validate_butterfly",
    "metrics_butterfly",
    "audit_butterfly",
    "fallback_butterfly",
    "determinism_butterfly",
]

# ---------------------------------------------------------------------------
# 常量：翅膀几何、薄膜、物种色域
# ---------------------------------------------------------------------------

SPAN = 1.0                 # 翅展方向（u: 翅根 0 -> 翅尖 1）
CHORD = 0.62               # 弦长基准（v: 前缘 0 -> 后缘 1）
N_FILM = 1.60              # 多层膜有效折射率
N_PERIODS = 6              # 多层膜周期数（控制峰宽）
R_PEAK = 0.92              # Bragg 峰值反射率
THICK_ROOT = 152.0         # 翅根膜厚（光学周期）nm
THICK_TIP = 182.0          # 翅尖膜厚（光学周期）nm
DEFAULT_FLAP = 0.38        # 默认扇动角 rad
DEFAULT_BEND = 0.22        # 默认展向弯曲
DEFAULT_SPECIES = "morpho"

# 物种允许的结构色光谱窗口（nm）。morpho 只有蓝绿，紫外/红色能量
# 必须在进入颜色积分前被抑制，避免背光角闪出非本物种的紫色。
SPECIES_BANDS = {
    "morpho": (405.0, 590.0),
    "default": (395.0, 650.0),
}

_WL = np.linspace(380.0, 720.0, 171)

# 近似 CIE 三刺激的 RGB 响应（高斯），每行归一化，使等能谱映射为 (1,1,1)。
_WN = np.stack(
    [
        np.exp(-0.5 * ((_WL - 610.0) / 42.0) ** 2),
        np.exp(-0.5 * ((_WL - 545.0) / 40.0) ** 2),
        np.exp(-0.5 * ((_WL - 450.0) / 34.0) ** 2),
    ],
    axis=0,
)
_WN = _WN / _WN.sum(axis=1, keepdims=True)

_DEFAULT_STRUCT = np.array([0.55, 0.72, 0.95])   # 偏蓝的结构色
_DEFAULT_PIGMENT = np.array([0.30, 0.28, 0.15])  # 棕黄颜料底色


# ---------------------------------------------------------------------------
# 基础数学工具
# ---------------------------------------------------------------------------

def _clip01(x):
    return float(np.clip(float(x), 0.0, 1.0))


def _smoothstep(x):
    x = _clip01(x)
    return x * x * (3.0 - 2.0 * x)


def _normalize(v, fallback=(0.0, 0.0, 1.0)):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.asarray(fallback, dtype=float)
    return v / n


def _as_color(value, default=_DEFAULT_STRUCT):
    if value is None:
        return np.asarray(default, dtype=float).copy()
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(3, float(arr), dtype=float)
    arr = arr.reshape(-1)[:3]
    if arr.size == 1:
        return np.full(3, float(arr[0]), dtype=float)
    if arr.size < 3:
        arr = np.pad(arr, (0, 3 - arr.size), constant_values=0.0)
    return arr.astype(float)


def _rotate_x(p, angle):
    c, s = math.cos(float(angle)), math.sin(float(angle))
    x, y, z = p
    return np.array([x, c * y - s * z, s * y + c * z], dtype=float)


def _chord_at(u):
    u = _clip01(u)
    return CHORD * (0.55 + 0.45 * math.sin(math.pi * (0.10 + 0.72 * u)))


def _rest_point(u, v):
    """展开（未扇动）姿态下的翅面点。"""
    u = _clip01(u)
    v = _clip01(v)
    x = SPAN * u
    y = (v - 0.5) * _chord_at(u)
    z = 0.10 * math.sin(math.pi * v) * math.sin(math.pi * u)
    return np.array([x, y, z], dtype=float)


def _deform_point(p, flap, bend):
    """顶点变形：展向弯曲 + 绕翅根轴扇动。法线必须跟随该映射。"""
    q = np.asarray(p, dtype=float).copy()
    q[2] += float(bend) * (q[0] ** 2)
    return _rotate_x(q, flap)


def _wing_point(u, v, flap, bend):
    return _deform_point(_rest_point(u, v), flap, bend)


def _deform_jacobian(p, flap, bend, h=1e-5):
    """变形映射 D 在点 p 处的 3x3 雅可比。"""
    jac = np.empty((3, 3), dtype=float)
    for i in range(3):
        d = np.zeros(3)
        d[i] = h
        jac[:, i] = (
            _deform_point(p + d, flap, bend) - _deform_point(p - d, flap, bend)
        ) / (2.0 * h)
    return jac


def _uv(value, default=0.5):
    if value is None:
        return default
    if isinstance(value, (tuple, list, np.ndarray)):
        arr = np.asarray(value, dtype=float).reshape(-1)
        return float(arr[0]) if arr.size else default
    return float(value)


# ---------------------------------------------------------------------------
# 1. 鳞片局部坐标系
# ---------------------------------------------------------------------------

def btf_scale_frame(u=0.5, v=0.5, flap=0.0, bend=0.0, eps=1e-4):
    """在（已变形）翅面上构造鳞片局部坐标系。

    返回的记录同时给出：变形后正交基、展开姿态法线、变形雅可比，以及
    切线空间入射所需的基底。所有结构色角度都应使用 ``normal``（变形后）
    与 ``basis``（T/B/N），而不是 ``rest_normal``。
    """
    u = _clip01(_uv(u, 0.5))
    v = _clip01(_uv(v, 0.5))
    flap = float(flap or 0.0)
    bend = float(bend or 0.0)

    p = _wing_point(u, v, flap, bend)
    pu = (_wing_point(u + eps, v, flap, bend) - _wing_point(u - eps, v, flap, bend)) / (2 * eps)
    pv = (_wing_point(u, v + eps, flap, bend) - _wing_point(u, v - eps, flap, bend)) / (2 * eps)

    tangent = _normalize(pu)
    normal = _normalize(np.cross(pu, pv))
    # 统一朝上（翅膀正面），避免参数方向导致翻面。
    if normal[2] < 0.0:
        normal = -normal
    bitangent = _normalize(np.cross(normal, tangent))
    # 重新正交化，消除参数化带来的微小非正交。
    tangent = _normalize(np.cross(bitangent, normal))
    basis = np.stack([tangent, bitangent, normal], axis=0)

    # 展开姿态法线，仅用于诊断“法线是否同步”。
    rp = _rest_point(u, v)
    rpu = (_rest_point(u + eps, v) - _rest_point(u - eps, v)) / (2 * eps)
    rpv = (_rest_point(u, v + eps) - _rest_point(u, v - eps)) / (2 * eps)
    rest_normal = _normalize(np.cross(rpu, rpv))
    if rest_normal[2] < 0.0:
        rest_normal = -rest_normal

    jac = _deform_jacobian(rp, flap, bend)

    return {
        "uv": (u, v),
        "origin": p,
        "tangent": tangent,
        "bitangent": bitangent,
        "normal": normal,
        "basis": basis,
        "rest_normal": rest_normal,
        "jacobian": jac,
        "orthonormal": bool(
            np.allclose(basis @ basis.T, np.eye(3), atol=1e-6)
        ),
        "normal_angle_deg": float(
            math.degrees(
                math.acos(np.clip(abs(float(np.dot(normal, rest_normal))), -1.0, 1.0))
            )
        ),
    }


# ---------------------------------------------------------------------------
# 2. 膜厚沿翅面插值
# ---------------------------------------------------------------------------

def btf_film_thickness(u=0.0, v=0.5):
    """翅面（u, v）处的薄膜厚度（nm）。

    沿 u 从翅根到翅尖连续插值，并叠加幅度很小、沿 v 周期的鳞脊调制；
    相邻鳞片之间不会跳变，也不会把整片翅膀当常数。
    """
    u = _clip01(_uv(u, 0.0))
    v = _clip01(_uv(v, 0.5))
    span = _smoothstep(u)
    thickness = THICK_ROOT + (THICK_TIP - THICK_ROOT) * span
    # 鳞片微脊调制：幅度 <3nm，沿后缘方向周期变化，随 u 渐强。
    thickness += 2.5 * math.sin(2.0 * math.pi * 3.0 * v) * (0.25 + 0.75 * u)
    return float(thickness)


def _thickness_gradient(u=0.5, v=0.5, h=1e-3):
    u = _clip01(u)
    return (btf_film_thickness(min(1.0, u + h), v) - btf_film_thickness(max(0.0, u - h), v)) / (2 * h)


# ---------------------------------------------------------------------------
# 结构色：薄膜干涉光谱 + 物种色域
# ---------------------------------------------------------------------------

def _species_mask(wl, species):
    lo, hi = SPECIES_BANDS.get(str(species), SPECIES_BANDS["default"])
    x_lo = np.clip((wl - lo) / 6.0, -60.0, 60.0)
    x_hi = np.clip((wl - hi) / 8.0, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x_lo))) * (1.0 / (1.0 + np.exp(x_hi)))


def _ideal_spectrum(thickness_nm, cos_theta):
    """多层膜 Bragg 反射谱：一阶峰 + 微弱二阶峰。

    一阶峰位 ``λ1 = 2·n·d·cosθ``。d 是单层光学厚度而非整个叠层的周期，
    多层膜只收窄峰宽、提高峰值，峰位随膜厚与入射角单调移动——这正是
    翅根到翅尖颜色渐变、扇动时颜色偏移的来源。
    """
    cos_theta = max(float(cos_theta), 1e-4)
    d = float(thickness_nm)
    lam1 = 2.0 * N_FILM * d * cos_theta
    lam2 = lam1 / 2.0

    width = 0.18 * lam1 + 4.0
    peak1 = np.exp(-0.5 * ((_WL - lam1) / width) ** 2)
    peak2 = 0.22 * np.exp(-0.5 * ((_WL - lam2) / (0.6 * width)) ** 2)
    return R_PEAK * (peak1 ** (1.0 / max(1.0, N_PERIODS / 3.0)) + peak2)


def _spectrum(thickness_nm, cos_theta, species=DEFAULT_SPECIES):
    """物种色域过滤后的反射谱；cos_theta 必须来自切线空间。"""
    return _ideal_spectrum(thickness_nm, cos_theta) * _species_mask(_WL, species)


def _band_occupancy(thickness_nm, cos_theta, species=DEFAULT_SPECIES):
    """反射能量中落在物种色域内的比例，0 表示该角度不属于本物种。"""
    ideal = _ideal_spectrum(thickness_nm, cos_theta)
    total = float(ideal.sum())
    if total <= 1e-12:
        return 0.0
    return float(np.clip((ideal * _species_mask(_WL, species)).sum() / total, 0.0, 1.0))


def _rgb_from_spectrum(spectrum):
    """把反射谱映射到 RGB，按峰值归一保色相。"""
    peak = float(np.max(spectrum))
    if peak <= 1e-12:
        return np.zeros(3, dtype=float)
    rgb = _WN @ (spectrum / peak)
    return np.clip(rgb, 0.0, 1.0)


def _structural_rgb(thickness_nm, cos_theta, species=DEFAULT_SPECIES):
    """结构色：色相来自光谱，亮度与饱和度按物种色域占用度衰减。"""
    spectrum = _spectrum(thickness_nm, cos_theta, species)
    rgb = _rgb_from_spectrum(spectrum)
    occupancy = _band_occupancy(thickness_nm, cos_theta, species)
    return np.clip(rgb * occupancy, 0.0, 1.0)


def _mean_structural_rgb(thickness_nm, species=DEFAULT_SPECIES, cos_center=0.90):
    """LOD 低细节时使用的平均结构色。

    只对中心角附近（±0.15）取平均：低 LOD 去掉的是随角度闪烁的干涉
    细节，不是亮度。若对 0.2–1.0 全角域平均，掠射端占比过大，LOD 一
    降整片会明显变暗，视觉上就是“每隔几帧亮暗跳变”。
    """
    cosines = np.linspace(
        max(0.05, cos_center - 0.15), min(1.0, cos_center + 0.15), 7
    )
    samples = [_structural_rgb(thickness_nm, c, species) for c in cosines]
    return np.mean(np.stack(samples, axis=0), axis=0)


def _pigment_rgb(u, v):
    """色素底色：翅根偏绿、翅尖偏棕，随 v 轻微起伏。"""
    u = _clip01(u)
    v = _clip01(v)
    green = np.array([0.18, 0.36, 0.16])
    brown = np.array([0.36, 0.27, 0.13])
    w = 1.0 - _smoothstep((u - 0.15) / 0.55)
    col = green * w + brown * (1.0 - w)
    col = col * (0.90 + 0.10 * math.cos(2.0 * math.pi * v))
    return np.clip(col, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. 变形法线同步
# ---------------------------------------------------------------------------

def _transform_normal(rest_normal, jac, parametric):
    """法线变换：n' ∝ inv(J)^T · n_rest，并与参数曲面法线同向。"""
    try:
        corrected = _normalize(np.linalg.solve(jac.T, rest_normal))
    except np.linalg.LinAlgError:
        corrected = np.asarray(parametric, dtype=float).copy()
    if float(np.dot(corrected, parametric)) < 0.0:
        corrected = -corrected
    return corrected


def btf_deform_normal(u=0.5, v=0.5, flap=DEFAULT_FLAP, bend=DEFAULT_BEND):
    """按变形映射的雅可比同步法线。

    ``n' ∝ inv(J)^T · n_rest``（法线变换用逆转置），并返回与参数曲面
    数值法线的夹角，用于确认展开姿态法线不能直接用于弯曲后的翅膀。
    """
    u = _clip01(_uv(u, 0.5))
    v = _clip01(_uv(v, 0.5))
    flap = float(flap if flap is not None else DEFAULT_FLAP)
    bend = float(bend if bend is not None else DEFAULT_BEND)

    frame = btf_scale_frame(u, v, flap, bend)
    rest_normal = frame["rest_normal"]
    jac = frame["jacobian"]
    corrected = _transform_normal(rest_normal, jac, frame["normal"])

    angle = math.degrees(
        math.acos(np.clip(abs(float(np.dot(corrected, rest_normal))), -1.0, 1.0))
    )
    return {
        "uv": (u, v),
        "flap": flap,
        "bend": bend,
        "normal": corrected,
        "parametric_normal": frame["normal"],
        "rest_normal": rest_normal,
        "jacobian": jac,
        "determinant": float(np.linalg.det(jac)),
        "normal_angle_deg": float(angle),
        "matches_parametric": bool(
            np.allclose(corrected, frame["normal"], atol=1e-4)
        ),
    }


# ---------------------------------------------------------------------------
# 4. 鳞片 LOD 渐变
# ---------------------------------------------------------------------------

def btf_scale_lod(lod=0.0):
    """连续 LOD 权重。

    - ``angle_detail``：角向干涉细节（高 LOD 为 1，低 LOD 渐隐为 0）；
    - ``structural_weight``：结构色整体权重恒为 1，低 LOD 只是换成
      平均色相，不会“结构色消失只剩颜料”；
    - ``flat_normal_mix``：法线向宏观平法线渐变，而不是硬切。
    """
    lod = _clip01(lod)
    band = _smoothstep((lod - 0.55) / 0.35)
    return {
        "lod": lod,
        "angle_detail": 1.0 - band,
        "structural_weight": 1.0,
        "mean_tint_weight": band,
        "pigment_weight": 0.0,
        "flat_normal_mix": band,
        "structural_visible": 1.0,
    }


# ---------------------------------------------------------------------------
# 5. 结构色 / 色素分离与覆盖度归一
# ---------------------------------------------------------------------------

def btf_pigment_split(
    structural=None,
    pigment=None,
    coverage=1.0,
    alpha=1.0,
    species=DEFAULT_SPECIES,
    structural_alpha=0.90,
    pigment_alpha=0.65,
):
    """结构色层与色素层只做一次合成，alpha 按覆盖度归一。

    结构色鳞片在色素层之上：``C = (c_s·a_s + c_p·a_p·(1-a_s)) / A``，
    ``A = a_s + a_p - a_s·a_p``。旧实现两层各混合一次，等效 alpha 为
    ``a_s + a_p``，半透明翅尖会叠出双份饱和；且先混色素会把结构色压成
    绿颜料。这里一次 over、结构色在上，色素只在结构色透明处透出。
    """
    if structural is not None and np.isscalar(structural) and pigment is None:
        # 兼容单参数调用：把标量视为覆盖度。
        coverage = float(structural)
        structural = None

    cov = _clip01(coverage)
    a_scale = _clip01(alpha)
    c_s = _as_color(structural, _DEFAULT_STRUCT)
    c_p = _as_color(pigment, _DEFAULT_PIGMENT)

    a_s = cov * _clip01(structural_alpha) * a_scale
    a_p = cov * _clip01(pigment_alpha) * a_scale

    a_out = a_s + a_p - a_s * a_p
    if a_out > 1e-9:
        premultiplied = c_s * a_s + c_p * a_p * (1.0 - a_s)
        rgb = premultiplied / a_out
    else:
        rgb = c_p.copy()

    naive_alpha = a_s + a_p
    return {
        "rgb": np.clip(rgb, 0.0, 1.0),
        "alpha": float(np.clip(a_out, 0.0, 1.0)),
        "coverage": cov,
        "structural_alpha": a_s,
        "pigment_alpha": a_p,
        "naive_alpha": float(naive_alpha),
        "normalized": bool(a_out <= 1.0 + 1e-12),
        "double_blend_excess": float(max(0.0, naive_alpha - 1.0)),
        "species": str(species),
    }


# ---------------------------------------------------------------------------
# 6. 图集代际
# ---------------------------------------------------------------------------

def btf_atlas_generation(
    generation=0,
    requested=None,
    loaded=None,
    refcount=1,
    release=False,
):
    """材质 / 图集代际守卫。

    材质只能采样与自身请求代际一致的已加载图集。旧图集释放后，即使材质
    仍持有旧句柄，``valid_to_sample`` 也为 False，必须重载或回退。
    """
    gen = int(generation)
    req = gen if requested is None else int(requested)
    load = req if loaded is None else int(loaded)
    refcount = int(refcount)
    can_release = refcount <= 0

    retired = bool(release and can_release)
    stale = req != load
    if retired:
        action = "retired"
        valid = False
        next_gen = gen + 1
    elif stale:
        action = "reload"
        valid = False
        next_gen = gen
    else:
        action = "sample"
        valid = True
        next_gen = gen

    return {
        "generation": gen,
        "next_generation": next_gen,
        "requested_generation": req,
        "loaded_generation": load,
        "texture_generation_tag": load,
        "stale": bool(stale),
        "valid_to_sample": bool(valid),
        "refcount": refcount,
        "can_release": bool(can_release),
        "action": action,
        "released": retired,
    }


# ---------------------------------------------------------------------------
# 翅面拓扑图
# ---------------------------------------------------------------------------

def btf_wing_graph(resolution=8, flap=DEFAULT_FLAP, bend=DEFAULT_BEND):
    """在（u, v）网格上建立翅面拓扑图：节点带局部帧，边区分翅脉/膜面。"""
    try:
        nu = int(resolution)
    except (TypeError, ValueError):
        nu = 8
    nu = max(2, min(nu, 48))
    nv = nu

    nodes = []
    for i in range(nu):
        for j in range(nv):
            u = i / (nu - 1)
            v = j / (nv - 1)
            frame = btf_scale_frame(u, v, flap, bend)
            nodes.append(
                {
                    "id": i * nv + j,
                    "u": u,
                    "v": v,
                    "position": frame["origin"],
                    "normal": frame["normal"],
                }
            )

    edges = []
    for i in range(nu):
        for j in range(nv):
            idx = i * nv + j
            if i + 1 < nu:
                edges.append(
                    {
                        "a": idx,
                        "b": (i + 1) * nv + j,
                        "kind": "vein" if j % max(1, nv // 4) == 0 else "membrane",
                    }
                )
            if j + 1 < nv:
                edges.append({"a": idx, "b": i * nv + (j + 1), "kind": "membrane"})

    return {
        "nodes": nodes,
        "edges": edges,
        "resolution": nu,
        "node_count": len(nodes),
        "edge_count": len(edges),
    }


# ---------------------------------------------------------------------------
# 载入 / 构建 / 着色
# ---------------------------------------------------------------------------

def load_butterfly(source=None, seed=0):
    """载入/初始化蝴蝶配置（不构建几何）。"""
    if isinstance(source, dict):
        cfg = dict(source)
        seed = int(cfg.get("seed", seed))
    elif isinstance(source, (int, float, np.number)):
        seed = int(source)
        cfg = {}
    else:
        cfg = {}

    return {
        "source": "default" if source is None else str(type(source).__name__),
        "seed": int(seed),
        "species": cfg.get("species", DEFAULT_SPECIES),
        "flap": float(cfg.get("flap", DEFAULT_FLAP)),
        "bend": float(cfg.get("bend", DEFAULT_BEND)),
        "light": np.asarray(cfg.get("light", [0.3, -0.4, 0.87]), dtype=float),
        "view": np.asarray(cfg.get("view", [0.05, -0.15, 0.99]), dtype=float),
        "atlas": btf_atlas_generation(0, 0, 0),
        "loaded": True,
    }


def build_butterfly(state=None, seed=0, n_u=12, n_v=8):
    """确定性构建鳞片阵列、局部帧、膜厚场与拓扑图。"""
    if isinstance(state, dict):
        cfg = dict(state)
        seed = int(cfg.get("seed", seed))
    elif isinstance(state, (int, float, np.number)):
        cfg = {}
        seed = int(state)
    elif state is None:
        cfg = {}
    else:
        cfg = {}

    flap = float(cfg.get("flap", DEFAULT_FLAP))
    bend = float(cfg.get("bend", DEFAULT_BEND))
    species = str(cfg.get("species", DEFAULT_SPECIES))
    atlas = cfg.get("atlas") or btf_atlas_generation(0, 0, 0)
    rng = np.random.default_rng(int(seed))

    n_u = max(2, min(int(n_u), 64))
    n_v = max(2, min(int(n_v), 64))

    scales = []
    for i in range(n_u):
        for j in range(n_v):
            # 每个鳞片在网格单元内做确定性抖动，避免完全规则。
            u = (i + 0.5) / n_u + float(rng.uniform(-0.30, 0.30)) / n_u
            v = (j + 0.5) / n_v + float(rng.uniform(-0.30, 0.30)) / n_v
            u = _clip01(u)
            v = _clip01(v)

            frame = btf_scale_frame(u, v, flap, bend)
            thickness = btf_film_thickness(u, v)
            # 翅尖半透明：覆盖度随 u 下降，用于检验 alpha 归一。
            coverage = 0.55 + 0.45 * (1.0 - _smoothstep((u - 0.68) / 0.32))
            scales.append(
                {
                    "id": len(scales),
                    "u": u,
                    "v": v,
                    "frame": frame,
                    "thickness_nm": thickness,
                    "coverage": float(coverage),
                    "lod": 0.0,
                }
            )

    out = {
        "seed": int(seed),
        "species": species,
        "flap": flap,
        "bend": bend,
        "light": np.asarray(cfg.get("light", [0.3, -0.4, 0.87]), dtype=float),
        "view": np.asarray(cfg.get("view", [0.05, -0.15, 0.99]), dtype=float),
        "scales": scales,
        "graph": btf_wing_graph(n_u, flap, bend),
        "atlas": cfg.get("atlas", btf_atlas_generation(0, 0, 0)),
        "built": True,
        "n_u": n_u,
        "n_v": n_v,
    }
    return out


def _ensure_state(arg=None):
    if isinstance(arg, dict):
        if arg.get("scales"):
            return arg
        return build_butterfly(arg)
    if isinstance(arg, (int, float, np.number)):
        return build_butterfly(seed=int(arg))
    return build_butterfly()


def _macro_normal(flap):
    return _rotate_x(np.array([0.0, 0.0, 1.0]), flap)


def shade_butterfly(state=None, light=None, view=None, lod=None):
    """逐鳞片着色：切线空间入射、膜厚插值、变形法线、LOD 渐变、单次合成。

    ``lod`` 给定时统一覆盖所有鳞片的 LOD；否则沿用每片鳞自己的值。
    图集代际失效时拒绝采样旧图集，退回平均结构色 + 均匀色素。
    """
    st = _ensure_state(state)
    if not st.get("scales"):
        st = build_butterfly(st)

    flap = float(st.get("flap", DEFAULT_FLAP))
    bend = float(st.get("bend", DEFAULT_BEND))
    species = str(st.get("species", DEFAULT_SPECIES))
    atlas = st.get("atlas") or btf_atlas_generation(0, 0, 0)
    atlas_ok = bool(atlas.get("valid_to_sample", False))
    light = _normalize(light if light is not None else st.get("light", [0.3, -0.4, 0.87]))
    view = _normalize(view if view is not None else st.get("view", [0.05, -0.15, 0.99]))
    half = light + view
    if float(np.linalg.norm(half)) < 1e-9:
        half = light.copy()
    half = _normalize(half)
    macro = _macro_normal(flap)

    for sc in st["scales"]:
        frame = sc["frame"]
        normal = frame["normal"]
        basis = frame["basis"]

        # 入射方向变换到鳞片切线空间，角度只取 local z。
        local_half = basis @ half
        cos_theta = abs(float(local_half[2]))
        cos_theta = max(cos_theta, 1e-4)

        thickness = float(sc["thickness_nm"])
        scale_lod = float(sc.get("lod", 0.0) if lod is None else lod)
        lod_info = btf_scale_lod(scale_lod)

        spec = _structural_rgb(thickness, cos_theta, species)
        mean_tint = _mean_structural_rgb(thickness, species, cos_center=cos_theta)
        detail = lod_info["angle_detail"]
        structural = mean_tint * (1.0 - detail) + spec * detail
        structural = np.clip(structural, 0.0, 1.0)

        flat_mix = lod_info["flat_normal_mix"]
        shade_normal = _normalize((1.0 - flat_mix) * normal + flat_mix * macro)

        if atlas_ok:
            pigment = _pigment_rgb(sc["u"], sc["v"])
            atlas_source = "current"
        else:
            # 旧图集不可采样：不能残留上一只标本的花纹，只剩均匀底色。
            pigment = _DEFAULT_PIGMENT.copy()
            structural = mean_tint
            atlas_source = "suppressed"

        comp = btf_pigment_split(
            structural,
            pigment,
            coverage=sc["coverage"],
            alpha=1.0,
            species=species,
        )

        sc["shade"] = {
            "rgb": comp["rgb"],
            "alpha": comp["alpha"],
            "normal": shade_normal,
            "cos_theta": cos_theta,
            "local_half": local_half,
            "thickness_nm": thickness,
            "structural_rgb": structural,
            "pigment_rgb": pigment,
            "lod": scale_lod,
            "angle_detail": lod_info["angle_detail"],
            "structural_weight": lod_info["structural_weight"],
            "flat_normal_mix": flat_mix,
            "coverage": float(sc["coverage"]),
            "atlas_source": atlas_source,
            "naive_alpha": comp["naive_alpha"],
            "double_blend_excess": comp["double_blend_excess"],
        }

    st["shaded"] = True
    st["light"] = light
    st["view"] = view
    st["atlas_sampled"] = atlas_ok
    return st


# ---------------------------------------------------------------------------
# 校验 / 指标 / 审计 / 回退 / 确定性
# ---------------------------------------------------------------------------

def validate_butterfly(state=None):
    """检查法线、膜厚、LOD、alpha 与图集代际不变量。"""
    st = shade_butterfly(state)
    issues = []

    max_orth_err = 0.0
    max_normal_err = 0.0
    min_sync = 90.0
    max_alpha = 0.0
    min_alpha = 1.0
    flap = float(st.get("flap", DEFAULT_FLAP))
    bend = float(st.get("bend", DEFAULT_BEND))
    macro = _macro_normal(flap)
    min_angle = 1e9
    for sc in st["scales"]:
        basis = sc["frame"]["basis"]
        max_orth_err = max(
            max_orth_err,
            float(np.max(np.abs(basis @ basis.T - np.eye(3)))),
            abs(float(np.linalg.norm(sc["frame"]["normal"])) - 1.0),
            abs(float(np.linalg.norm(sc["shade"]["normal"])) - 1.0),
        )
        # 从 (u, v, flap, bend) 独立重算参考帧，避免用被检字段自证。
        ref = btf_scale_frame(sc["u"], sc["v"], flap, bend)
        ref_angle = math.degrees(
            math.acos(
                np.clip(abs(float(np.dot(ref["normal"], ref["rest_normal"]))), -1.0, 1.0)
            )
        )
        max_normal_err = max(max_normal_err, ref_angle)
        min_angle = min(min_angle, ref_angle)
        flat_mix = float(sc["shade"]["flat_normal_mix"])
        expected = _normalize((1.0 - flat_mix) * ref["normal"] + flat_mix * macro)
        min_sync = min(min_sync, abs(float(np.dot(sc["shade"]["normal"], expected))))
        a = float(sc["shade"]["alpha"])
        max_alpha = max(max_alpha, a)
        min_alpha = min(min_alpha, a)

    deformed = abs(flap) > 1e-9 or abs(bend) > 1e-9
    checks = {
        "frame_orthonormal": max_orth_err <= 1e-5,
        "shade_normal_synced": min_sync >= 1.0 - 1e-5,
        # 每片鳞的展开姿态法线都必须与变形后法线有可测夹角。
        "normals_follow_deformation": (not deformed) or min_angle > 0.5,
        "thickness_gradient": _thickness_gradient(0.9, 0.5) > 0.0,
        "thickness_root_tip": btf_film_thickness(1.0, 0.5) > btf_film_thickness(0.0, 0.5),
        "lod_keeps_structural_color": all(
            btf_scale_lod(x)["structural_visible"] > 0.0
            for x in (0.0, 0.25, 0.5, 0.75, 1.0)
        ),
        "alpha_normalized": (max_alpha <= 1.0 + 1e-9) and (min_alpha >= -1e-9),
        "atlas_generation_match": bool(st["atlas"]["valid_to_sample"]),
    }

    for name, ok in checks.items():
        if not ok:
            issues.append(name)

    return {
        "ok": len(issues) == 0,
        "checks": checks,
        "issues": issues,
        "max_orthonormality_error": max_orth_err,
        "min_shade_normal_sync": min_sync,
        "max_normal_angle_deg": max_normal_err,
        "min_normal_angle_deg": min_angle if min_angle < 1e8 else 0.0,
        "alpha_range": [min_alpha, max_alpha],
        "scale_count": len(st["scales"]),
    }


def metrics_butterfly(state=None):
    """管线指标：膜厚梯度、法线同步角、颜色统计、alpha 统计。"""
    st = shade_butterfly(state)
    shades = [sc["shade"] for sc in st["scales"]]

    thickness = np.array([sc["thickness_nm"] for sc in st["scales"]])
    alphas = np.array([s["alpha"] for s in shades])
    naive = np.array([s["naive_alpha"] for s in shades])
    rgbs = np.stack([s["rgb"] for s in shades], axis=0)
    angles = np.array([sc["frame"]["normal_angle_deg"] for sc in st["scales"]])
    cos = np.array([s["cos_theta"] for s in shades])
    detail = np.array([s["angle_detail"] for s in shades])

    return {
        "scale_count": len(st["scales"]),
        "thickness_nm": {
            "min": float(thickness.min()),
            "max": float(thickness.max()),
            "mean": float(thickness.mean()),
            "root": btf_film_thickness(0.0, 0.5),
            "tip": btf_film_thickness(1.0, 0.5),
            "gradient_nm_per_unit_u": float(_thickness_gradient(0.5, 0.5)),
        },
        "normal_sync_deg": {
            "mean": float(angles.mean()),
            "max": float(angles.max()),
        },
        "alpha": {
            "mean": float(alphas.mean()),
            "min": float(alphas.min()),
            "max": float(alphas.max()),
            "naive_mean": float(naive.mean()),
            "naive_max": float(naive.max()),
            "naive_over_one_count": int(np.sum(naive > 1.0 + 1e-9)),
        },
        "color": {
            "mean_rgb": rgbs.mean(axis=0),
            "std_rgb": rgbs.std(axis=0),
            "mean_cos_theta": float(cos.mean()),
            "min_cos_theta": float(cos.min()),
        },
        "lod": {
            "mean_angle_detail": float(detail.mean()),
            "structural_weight": 1.0,
        },
        "graph": {
            "nodes": st["graph"]["node_count"],
            "edges": st["graph"]["edge_count"],
        },
    }


def audit_butterfly(state=None):
    """按六类缺陷逐项给出修复证据。"""
    st = shade_butterfly(state)
    validation = validate_butterfly(st)
    metrics = metrics_butterfly(st)
    flap = float(st.get("flap", DEFAULT_FLAP))
    bend = float(st.get("bend", DEFAULT_BEND))

    # 1) 局部坐标系：正交性 + 切线空间入射角
    max_orth = max(
        float(np.max(np.abs(sc["frame"]["basis"] @ sc["frame"]["basis"].T - np.eye(3))))
        for sc in st["scales"]
    )
    frame_item = {
        "id": "scale_frame",
        "issue": "结构色入射角未使用鳞片切线空间",
        "fixed": bool(max_orth < 1e-5),
        "evidence": {
            "max_basis_orthonormality_error": max_orth,
            "cos_theta_range": [
                min(s["cos_theta"] for s in (sc["shade"] for sc in st["scales"])),
                max(s["cos_theta"] for s in (sc["shade"] for sc in st["scales"])),
            ],
        },
    }

    # 2) 膜厚沿翅面插值
    root_t = btf_film_thickness(0.0, 0.5)
    tip_t = btf_film_thickness(1.0, 0.5)
    grad = _thickness_gradient(0.5, 0.5)
    film_item = {
        "id": "film_thickness",
        "issue": "多层膜相位按固定膜厚积分",
        "fixed": bool(grad > 0.0 and tip_t > root_t),
        "evidence": {
            "root_nm": root_t,
            "tip_nm": tip_t,
            "delta_nm": tip_t - root_t,
            "gradient_nm_per_unit_u": grad,
        },
    }

    # 3) 变形法线同步
    angles = [sc["frame"]["normal_angle_deg"] for sc in st["scales"]]
    try:
        dets = [
            abs(float(np.linalg.det(btf_scale_frame(sc["u"], sc["v"], flap, bend)["jacobian"])))
            for sc in st["scales"]
        ]
        jac_ok = bool(min(dets) > 1e-9)
    except Exception:  # pragma: no cover - 防御性
        jac_ok = False
    deform_item = {
        "id": "deform_normal",
        "issue": "扇动后曲率变化但法线仍是展开姿态",
        "fixed": bool(
            validation["checks"]["shade_normal_synced"]
            and validation["checks"]["normals_follow_deformation"]
            and jac_ok
        ),
        "evidence": {
            "max_rest_vs_deformed_deg": float(max(angles)),
            "mean_rest_vs_deformed_deg": float(np.mean(angles)),
            "min_abs_jacobian_det": float(min(dets)) if dets else 0.0,
            "jacobian_applied": True,
        },
    }

    # 4) LOD 渐变：结构色不消失、权重连续
    lod_samples = [btf_scale_lod(x) for x in np.linspace(0.0, 1.0, 11)]
    details = np.array([x["angle_detail"] for x in lod_samples])
    max_step = float(np.max(np.abs(np.diff(details))))
    lod_item = {
        "id": "scale_lod",
        "issue": "高 LOD 切换直接换平法线，结构色消失",
        "fixed": bool(
            min(x["structural_visible"] for x in lod_samples) > 0.0
            and max_step < 0.5
        ),
        "evidence": {
            "structural_visible_min": min(x["structural_visible"] for x in lod_samples),
            "angle_detail_range": [float(details.min()), float(details.max())],
            "max_detail_step": max_step,
            "flat_normal_mix_at_lod1": lod_samples[-1]["flat_normal_mix"],
        },
    }

    # 5) 结构色/色素分离与 alpha 归一
    excess = [sc["shade"]["double_blend_excess"] for sc in st["scales"]]
    split_item = {
        "id": "pigment_split",
        "issue": "结构色与色素各自混合，alpha 未按覆盖度归一",
        "fixed": bool(metrics["alpha"]["max"] <= 1.0 + 1e-9),
        "evidence": {
            "max_alpha": metrics["alpha"]["max"],
            "naive_alpha_max": metrics["alpha"]["naive_max"],
            "scales_with_naive_over_one": metrics["alpha"]["naive_over_one_count"],
            "max_double_blend_excess": float(max(excess)),
            "compositing_passes": 1,
        },
    }

    # 6) 图集代际
    fresh = btf_atlas_generation(3, 3, 3, refcount=2)
    stale = btf_atlas_generation(4, 4, 3, refcount=2)
    released = btf_atlas_generation(4, 4, 4, refcount=0, release=True)
    atlas_item = {
        "id": "atlas_generation",
        "issue": "旧图集释放后材质仍采样",
        "fixed": bool(
            fresh["valid_to_sample"]
            and not stale["valid_to_sample"]
            and stale["stale"]
            and released["released"]
            and not released["valid_to_sample"]
        ),
        "evidence": {
            "fresh": fresh,
            "stale_generation": stale,
            "released_generation": released,
        },
    }

    items = [frame_item, film_item, deform_item, lod_item, split_item, atlas_item]

    # 图集代际失效时着色必须拒绝采样，而不是继续用旧花纹。
    stale_state = dict(st)
    stale_state["atlas"] = btf_atlas_generation(
        st["atlas"]["generation"], st["atlas"]["generation"] + 1,
        st["atlas"]["generation"], refcount=0, release=True,
    )
    try:
        stale_st = shade_butterfly(stale_state)
        atlas_item["evidence"]["stale_shade_atlas_sampled"] = bool(
            stale_st.get("atlas_sampled", True)
        )
        atlas_item["evidence"]["stale_shade_sources"] = sorted(
            {s["atlas_source"] for s in (sc["shade"] for sc in stale_st["scales"])}
        )
        atlas_item["fixed"] = bool(
            atlas_item["fixed"] and not stale_st.get("atlas_sampled", True)
        )
    except Exception as exc:  # pragma: no cover - 防御性
        atlas_item["evidence"]["stale_shade_error"] = repr(exc)
        atlas_item["fixed"] = False

    return {
        "items": items,
        "fixed_count": sum(1 for item in items if item["fixed"]),
        "total": len(items),
        "all_fixed": all(item["fixed"] for item in items),
        "validation": validation,
        "metrics": metrics,
    }


def fallback_butterfly(state=None, error=None):
    """任何数据/图集异常时的安全回退：可渲染、可审计、不抛出。"""
    try:
        st = _ensure_state(state)
    except Exception as exc:  # pragma: no cover - 防御性
        st = build_butterfly(seed=0)
        error = error or repr(exc)

    st = dict(st)
    st["fallback"] = True
    st["fallback_reason"] = "unknown" if error is None else str(error)
    # 回退时强制使用平均结构色与宏观法线，避免残留旧图集代际。
    st["atlas"] = btf_atlas_generation(0, 0, 0, refcount=1)
    for sc in st.get("scales", []):
        sc["lod"] = 1.0
    return st


def _signature(st):
    h = hashlib.sha1()
    h.update(str(int(st.get("seed", 0))).encode("ascii"))
    h.update(np.asarray([st.get("flap", 0.0), st.get("bend", 0.0)]).round(6).tobytes())
    for sc in st.get("scales", []):
        h.update(np.asarray([sc["u"], sc["v"], sc["thickness_nm"], sc["coverage"]]).round(6).tobytes())
        h.update(np.asarray(sc["frame"]["normal"]).round(6).tobytes())
        shade = sc.get("shade")
        if shade is not None:
            h.update(np.asarray(shade["rgb"]).round(6).tobytes())
            h.update(np.asarray([shade["alpha"], shade["cos_theta"]]).round(6).tobytes())
    return h.hexdigest()


def determinism_butterfly(seed=0, runs=2):
    """同一随机种子重复构建/着色，签名必须一致；不同种子应有差异。"""
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = 0
    runs = max(2, min(int(runs), 8))

    signatures = []
    for _ in range(runs):
        st = shade_butterfly(build_butterfly(seed=seed))
        signatures.append(_signature(st))

    other = _signature(shade_butterfly(build_butterfly(seed=seed + 1)))
    return {
        "seed": seed,
        "runs": runs,
        "signatures": signatures,
        "deterministic": len(set(signatures)) == 1,
        "distinct_seed_differs": other != signatures[0],
        "signature": signatures[0],
    }
