//! UAF 剧本配置段（`uaf_config.toml`）：训练员、RACE 搜索（Mean / APEX / D-ARC 双模式切换）、
//! 事件搜索、技能池凹函数、动态价值权重与按卡组构成匹配的 `[decks.<name>]` 覆写表
//!
//! 复用引擎 `OverlayConfig` / `parse_with_overlay`：默认层字段齐全、未知键严格报错；
//! 覆盖层同构、字段全 `Option`，缺席段沿用默认层。

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use anyhow::{Context, Result, anyhow, ensure};
use serde::Deserialize;
use umaai::config::{OverlayConfig, parse_with_overlay};
use umasim::game::SupportCard;
use umasim::search::objective::RiskConfig;

/// 剧本配置文件名
pub const UAF_CONFIG_FILE: &str = "uaf_config.toml";

/// 搜索分配方案（UAF 锁定 `race` 为生产默认）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchSchemeKind {
    /// CRN 配对显著性淘汰（生产默认）
    Race,
}

/// 搜索风险目标模式（天然互斥：纯均值锚点 / APEX 指数效用 / 引擎 D-ARC IF-Paired J-Race）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    /// 纯算术均值 Race（零偏移基准锚点）
    Mean,
    /// APEX 指数效用排序
    Apex,
    /// 引擎 D-ARC（IF-Paired J-Race + LuckTracker 顺风右尾控制）
    Darc,
}

impl fmt::Display for SearchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mean => f.write_str("mean"),
            Self::Apex => f.write_str("apex"),
            Self::Darc => f.write_str("darc"),
        }
    }
}

impl FromStr for SearchMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(Self::Mean),
            "apex" => Ok(Self::Apex),
            "darc" => Ok(Self::Darc),
            other => Err(anyhow!("未知搜索模式: {other:?}（可选: mean, apex, darc）")),
        }
    }
}

/// 训练员配置段
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainerConfig {
    /// 是否加载 `data/distilled_apex.toml` 动作残差蒸馏头
    pub use_distilled: bool,
}

/// APEX 指数效用超参段（由 `[search] mode = "apex"` 启用）
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApexConfig {
    /// 温度参数 T（必须 > 0）
    pub temperature: f64,
    /// 参考基准分 R_ref（按 UAF 终局分分布标定）
    pub ref_score: f64,
    /// Kish 有效样本比例（ESS / N）告警下限（0.0..=1.0）
    pub min_ess_ratio: f64,
}

/// 引擎 D-ARC 风险目标超参段（由 `[search] mode = "darc"` 启用，字段与 `umasim::search::objective::RiskConfig` 一一对应）
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DarcConfig {
    /// 右尾条件期望分位带宽 α ∈ (0, 1]
    pub alpha: f64,
    /// 风险预算上限 λ_max ∈ [0, 1]
    pub lambda_max: f64,
    /// Logistic 调度斜率 k > 0
    pub k: f64,
    /// Logistic 中心阈值 z0
    pub z0: f64,
    /// 硬死区运气 Z 下界（z ≤ z_cut 时 λ ≡ 0）
    pub z_cut: f64,
    /// 硬死区风险预算下界（λ_raw < λ_ε 时 λ ≡ 0）
    pub lambda_eps: f64,
    /// 相对中位数护栏容差系数 c_δ ≥ 0
    pub delta_ratio: f64,
    /// 无法取得 σ_rem 时的绝对保底容差 δ_floor ≥ 0
    pub delta_floor: f64,
    /// 中位数护栏软罚系数 μ ≥ 0（0 = 零罚快路径，走 IF-Paired J-Race）
    pub mu: f64,
    /// 早盘保护回合数（turn < min_turn 时门控压零 λ）
    pub min_turn: i32,
}

impl DarcConfig {
    /// 转换为引擎 `RiskConfig`
    #[must_use]
    pub fn to_risk_config(&self) -> RiskConfig {
        RiskConfig {
            alpha: self.alpha,
            lambda_max: self.lambda_max,
            k: self.k,
            z0: self.z0,
            z_cut: self.z_cut,
            lambda_eps: self.lambda_eps,
            delta_ratio: self.delta_ratio,
            delta_floor: self.delta_floor,
            mu: self.mu,
            min_turn: self.min_turn,
        }
    }
}

impl Default for DarcConfig {
    fn default() -> Self {
        let r = RiskConfig::default();
        Self {
            alpha: r.alpha,
            lambda_max: r.lambda_max,
            k: r.k,
            z0: r.z0,
            z_cut: r.z_cut,
            lambda_eps: r.lambda_eps,
            delta_ratio: r.delta_ratio,
            delta_floor: r.delta_floor,
            mu: r.mu,
            min_turn: r.min_turn,
        }
    }
}

/// 搜索配置段
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchScopeConfig {
    /// 分配方案
    pub scheme: SearchSchemeKind,
    /// 风险目标模式（`mean` / `apex` / `darc`）
    pub mode: SearchMode,
    /// 是否对多选项玩家事件（`player_select && choices.len() > 1`）启用搜索
    pub event: bool,
    /// 单候选最大 rollout 预算
    pub search_n: usize,
    /// 合法动作数超过此阈值时启用两阶段 CRN 粗筛
    pub coarse_threshold: usize,
    /// 两阶段粗筛前的策略先验预剪上限（0 = 关闭预剪，全量进入粗筛；必保送 `policy_argmax`）
    pub coarse_prefilter: usize,
    /// 两阶段粗筛每候选样本数
    pub coarse_n: usize,
    /// 两阶段粗筛保留进入精筛的候选上限
    pub coarse_keep: usize,
    /// 中选动作独立无偏重评样本数（0 = 关闭）
    pub unbiased_eval_n: usize,
    /// APEX 效用超参
    pub apex: ApexConfig,
    /// D-ARC 风险控制超参
    pub darc: DarcConfig,
}

/// 技能池两段凹函数估值配置段
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillEvalConfig {
    /// 是否启用技能池两段凹函数估值（关闭时回退线性 `uma.calc_score()`）
    pub enabled: bool,
    /// 缺失 `cardSkillPool.json` 时的技能池总技能数先验回退
    pub pool_skill_count: f64,
    /// 缺失 `cardSkillPool.json` 时的技能池未打折基础总消耗先验回退（PT）
    pub pool_base_cost: f64,
    /// 继承新增技能数先验
    pub inherit_skill_count: f64,
    /// 每次继承期望新增白因子折扣等级（两次继承合计 ×2，与 `inherit_skill_count` 分子分母对齐）
    pub inherit_hint_per_wave: f64,
    /// 第三年继承后固定尾部新增技能数估计
    pub post_inherit_fixed_tail: f64,
    /// 缺失卡技能数去重系数
    pub fallback_card_dedup_ratio: f64,
    /// 未知技能默认未打折基础消耗（PT）
    pub fallback_base_cost: f64,
    /// 拐点占有效容量上限的比例 `C_knee / C_max`
    pub knee_ratio: f64,
    /// 低 PT 有效区基础斜率
    pub k_hi: f64,
    /// 高 PT 递减区基础斜率
    pub k_lo: f64,
    /// 超过 `C_max` 后的溢出护栏斜率
    pub tail_slope: f64,
    /// 有效区 PT 偏好倍率（绝不放大溢出区）
    pub pt_favor_rate: f64,
}

/// 手写启发式动态价值权重缩放配置段（支持按卡组覆写与自动化扫参）
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueWeightsConfig {
    /// 五维属性价值倍率
    pub status_scale: f64,
    /// 技能点边际价值倍率
    pub pt_scale: f64,
    /// 竞技等级成长基础倍率
    pub level_scale: f64,
    /// 运动会胜线缺口追赶倍率
    pub competition_urgency_scale: f64,
    /// 50 级 Buff 跨档推进倍率
    pub buff_tier_scale: f64,
    /// 羁绊 / 凉花 / 理事长 / 记者社交价值倍率
    pub social_scale: f64,
    /// 红点 Hint 价值倍率
    pub hint_scale: f64,
    /// 体力消耗成本倍率
    pub vital_cost_scale: f64,
    /// 训练失败惩罚倍率
    pub fail_penalty_scale: f64,
    /// 相谈机会成本倍率
    pub xiangtan_cost_scale: f64,
    /// 凉花出行全 15 项等级红利倍率
    pub ryoka_outgoing_scale: f64,
}

/// 价值权重增量覆盖（供 `[decks.<name>].value` 与工作目录覆盖层复用）
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueWeightsConfigOverlay {
    /// 五维属性价值倍率覆盖
    pub status_scale: Option<f64>,
    /// 技能点边际价值倍率覆盖
    pub pt_scale: Option<f64>,
    /// 竞技等级成长基础倍率覆盖
    pub level_scale: Option<f64>,
    /// 运动会胜线缺口追赶倍率覆盖
    pub competition_urgency_scale: Option<f64>,
    /// 50 级 Buff 跨档推进倍率覆盖
    pub buff_tier_scale: Option<f64>,
    /// 社交价值倍率覆盖
    pub social_scale: Option<f64>,
    /// 红点 Hint 价值倍率覆盖
    pub hint_scale: Option<f64>,
    /// 体力消耗成本倍率覆盖
    pub vital_cost_scale: Option<f64>,
    /// 训练失败惩罚倍率覆盖
    pub fail_penalty_scale: Option<f64>,
    /// 相谈机会成本倍率覆盖
    pub xiangtan_cost_scale: Option<f64>,
    /// 凉花出行红利倍率覆盖
    pub ryoka_outgoing_scale: Option<f64>,
}

impl ValueWeightsConfigOverlay {
    /// 将非空字段覆写到目标 [`ValueWeightsConfig`]
    pub fn apply_to(&self, target: &mut ValueWeightsConfig) {
        if let Some(v) = self.status_scale {
            target.status_scale = v;
        }
        if let Some(v) = self.pt_scale {
            target.pt_scale = v;
        }
        if let Some(v) = self.level_scale {
            target.level_scale = v;
        }
        if let Some(v) = self.competition_urgency_scale {
            target.competition_urgency_scale = v;
        }
        if let Some(v) = self.buff_tier_scale {
            target.buff_tier_scale = v;
        }
        if let Some(v) = self.social_scale {
            target.social_scale = v;
        }
        if let Some(v) = self.hint_scale {
            target.hint_scale = v;
        }
        if let Some(v) = self.vital_cost_scale {
            target.vital_cost_scale = v;
        }
        if let Some(v) = self.fail_penalty_scale {
            target.fail_penalty_scale = v;
        }
        if let Some(v) = self.xiangtan_cost_scale {
            target.xiangtan_cost_scale = v;
        }
        if let Some(v) = self.ryoka_outgoing_scale {
            target.ryoka_outgoing_scale = v;
        }
    }

    /// 合并另一份覆盖层（后者非空字段覆盖前者）
    pub fn merge_from(&mut self, other: &Self) {
        if other.status_scale.is_some() {
            self.status_scale = other.status_scale;
        }
        if other.pt_scale.is_some() {
            self.pt_scale = other.pt_scale;
        }
        if other.level_scale.is_some() {
            self.level_scale = other.level_scale;
        }
        if other.competition_urgency_scale.is_some() {
            self.competition_urgency_scale = other.competition_urgency_scale;
        }
        if other.buff_tier_scale.is_some() {
            self.buff_tier_scale = other.buff_tier_scale;
        }
        if other.social_scale.is_some() {
            self.social_scale = other.social_scale;
        }
        if other.hint_scale.is_some() {
            self.hint_scale = other.hint_scale;
        }
        if other.vital_cost_scale.is_some() {
            self.vital_cost_scale = other.vital_cost_scale;
        }
        if other.fail_penalty_scale.is_some() {
            self.fail_penalty_scale = other.fail_penalty_scale;
        }
        if other.xiangtan_cost_scale.is_some() {
            self.xiangtan_cost_scale = other.xiangtan_cost_scale;
        }
        if other.ryoka_outgoing_scale.is_some() {
            self.ryoka_outgoing_scale = other.ryoka_outgoing_scale;
        }
    }

    /// 校验全部已填字段为有限非负数
    pub fn validate(&self, prefix: &str) -> Result<()> {
        for (name, val) in [
            ("status_scale", self.status_scale),
            ("pt_scale", self.pt_scale),
            ("level_scale", self.level_scale),
            ("competition_urgency_scale", self.competition_urgency_scale),
            ("buff_tier_scale", self.buff_tier_scale),
            ("social_scale", self.social_scale),
            ("hint_scale", self.hint_scale),
            ("vital_cost_scale", self.vital_cost_scale),
            ("fail_penalty_scale", self.fail_penalty_scale),
            ("xiangtan_cost_scale", self.xiangtan_cost_scale),
            ("ryoka_outgoing_scale", self.ryoka_outgoing_scale),
        ] {
            if let Some(v) = val {
                ensure!(
                    v.is_finite() && v >= 0.0,
                    "{prefix}.{name} 必须为有限非负数（当前 {v}）"
                );
            }
        }
        Ok(())
    }
}

/// 分卡组权重预设项（对齐 `umaai-matsuri` `[decks.<name>]`）
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeckProfileConfig {
    /// 5 维配卡构成 `[速, 耐, 力, 根, 智]`（不含友人卡）；`default` 档可填 `[0, 0, 0, 0, 0]`
    pub comp: [usize; 5],
    /// 相对全局 `[value]` 的卡组专属权重增量覆盖
    #[serde(default)]
    pub value: ValueWeightsConfigOverlay,
}

/// UAF 剧本总配置
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UafConfig {
    /// 训练员配置
    pub trainer: TrainerConfig,
    /// 搜索配置
    pub search: SearchScopeConfig,
    /// 技能池凹函数估值配置
    pub skill_eval: SkillEvalConfig,
    /// 全局默认启发式动态价值权重配置
    pub value: ValueWeightsConfig,
    /// 按 5 维配卡构成匹配的分卡组权重覆盖表（缺省为空表，命中失败自动回落 `default` → 全局 `[value]`）
    #[serde(default)]
    pub decks: BTreeMap<String, DeckProfileConfig>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainerConfigOverlay {
    use_distilled: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApexConfigOverlay {
    temperature: Option<f64>,
    ref_score: Option<f64>,
    min_ess_ratio: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DarcConfigOverlay {
    alpha: Option<f64>,
    lambda_max: Option<f64>,
    k: Option<f64>,
    z0: Option<f64>,
    z_cut: Option<f64>,
    lambda_eps: Option<f64>,
    delta_ratio: Option<f64>,
    delta_floor: Option<f64>,
    mu: Option<f64>,
    min_turn: Option<i32>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchScopeConfigOverlay {
    scheme: Option<SearchSchemeKind>,
    mode: Option<SearchMode>,
    event: Option<bool>,
    search_n: Option<usize>,
    coarse_threshold: Option<usize>,
    coarse_prefilter: Option<usize>,
    coarse_n: Option<usize>,
    coarse_keep: Option<usize>,
    unbiased_eval_n: Option<usize>,
    apex: Option<ApexConfigOverlay>,
    darc: Option<DarcConfigOverlay>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillEvalConfigOverlay {
    enabled: Option<bool>,
    pool_skill_count: Option<f64>,
    pool_base_cost: Option<f64>,
    inherit_skill_count: Option<f64>,
    inherit_hint_per_wave: Option<f64>,
    post_inherit_fixed_tail: Option<f64>,
    fallback_card_dedup_ratio: Option<f64>,
    fallback_base_cost: Option<f64>,
    knee_ratio: Option<f64>,
    k_hi: Option<f64>,
    k_lo: Option<f64>,
    tail_slope: Option<f64>,
    pt_favor_rate: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeckProfileConfigOverlay {
    comp: Option<[usize; 5]>,
    value: Option<ValueWeightsConfigOverlay>,
}

/// 覆盖层：与默认层同构、字段全 `Option`
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UafConfigOverlay {
    trainer: Option<TrainerConfigOverlay>,
    search: Option<SearchScopeConfigOverlay>,
    skill_eval: Option<SkillEvalConfigOverlay>,
    value: Option<ValueWeightsConfigOverlay>,
    decks: Option<BTreeMap<String, DeckProfileConfigOverlay>>,
}

impl OverlayConfig for UafConfig {
    type Overlay = UafConfigOverlay;

    fn apply_overlay(&mut self, overlay: Self::Overlay) {
        if let Some(t) = overlay.trainer
            && let Some(use_distilled) = t.use_distilled
        {
            self.trainer.use_distilled = use_distilled;
        }
        if let Some(s) = overlay.search {
            if let Some(scheme) = s.scheme {
                self.search.scheme = scheme;
            }
            if let Some(mode) = s.mode {
                self.search.mode = mode;
            }
            if let Some(event) = s.event {
                self.search.event = event;
            }
            if let Some(n) = s.search_n {
                self.search.search_n = n;
            }
            if let Some(th) = s.coarse_threshold {
                self.search.coarse_threshold = th;
            }
            if let Some(pf) = s.coarse_prefilter {
                self.search.coarse_prefilter = pf;
            }
            if let Some(cn) = s.coarse_n {
                self.search.coarse_n = cn;
            }
            if let Some(ck) = s.coarse_keep {
                self.search.coarse_keep = ck;
            }
            if let Some(ue) = s.unbiased_eval_n {
                self.search.unbiased_eval_n = ue;
            }
            if let Some(a) = s.apex {
                if let Some(temp) = a.temperature {
                    self.search.apex.temperature = temp;
                }
                if let Some(ref_score) = a.ref_score {
                    self.search.apex.ref_score = ref_score;
                }
                if let Some(min_ess) = a.min_ess_ratio {
                    self.search.apex.min_ess_ratio = min_ess;
                }
            }
            if let Some(d) = s.darc {
                if let Some(v) = d.alpha {
                    self.search.darc.alpha = v;
                }
                if let Some(v) = d.lambda_max {
                    self.search.darc.lambda_max = v;
                }
                if let Some(v) = d.k {
                    self.search.darc.k = v;
                }
                if let Some(v) = d.z0 {
                    self.search.darc.z0 = v;
                }
                if let Some(v) = d.z_cut {
                    self.search.darc.z_cut = v;
                }
                if let Some(v) = d.lambda_eps {
                    self.search.darc.lambda_eps = v;
                }
                if let Some(v) = d.delta_ratio {
                    self.search.darc.delta_ratio = v;
                }
                if let Some(v) = d.delta_floor {
                    self.search.darc.delta_floor = v;
                }
                if let Some(v) = d.mu {
                    self.search.darc.mu = v;
                }
                if let Some(v) = d.min_turn {
                    self.search.darc.min_turn = v;
                }
            }
        }
        if let Some(se) = overlay.skill_eval {
            if let Some(v) = se.enabled {
                self.skill_eval.enabled = v;
            }
            if let Some(v) = se.pool_skill_count {
                self.skill_eval.pool_skill_count = v;
            }
            if let Some(v) = se.pool_base_cost {
                self.skill_eval.pool_base_cost = v;
            }
            if let Some(v) = se.inherit_skill_count {
                self.skill_eval.inherit_skill_count = v;
            }
            if let Some(v) = se.inherit_hint_per_wave {
                self.skill_eval.inherit_hint_per_wave = v;
            }
            if let Some(v) = se.post_inherit_fixed_tail {
                self.skill_eval.post_inherit_fixed_tail = v;
            }
            if let Some(v) = se.fallback_card_dedup_ratio {
                self.skill_eval.fallback_card_dedup_ratio = v;
            }
            if let Some(v) = se.fallback_base_cost {
                self.skill_eval.fallback_base_cost = v;
            }
            if let Some(v) = se.knee_ratio {
                self.skill_eval.knee_ratio = v;
            }
            if let Some(v) = se.k_hi {
                self.skill_eval.k_hi = v;
            }
            if let Some(v) = se.k_lo {
                self.skill_eval.k_lo = v;
            }
            if let Some(v) = se.tail_slope {
                self.skill_eval.tail_slope = v;
            }
            if let Some(v) = se.pt_favor_rate {
                self.skill_eval.pt_favor_rate = v;
            }
        }
        if let Some(w) = overlay.value {
            w.apply_to(&mut self.value);
        }
        if let Some(decks_ov) = overlay.decks {
            for (name, ov) in decks_ov {
                if let Some(existing) = self.decks.get_mut(&name) {
                    if let Some(comp) = ov.comp {
                        existing.comp = comp;
                    }
                    if let Some(ref v) = ov.value {
                        existing.value.merge_from(v);
                    }
                } else {
                    self.decks.insert(
                        name,
                        DeckProfileConfig {
                            comp: ov.comp.unwrap_or([0; 5]),
                            value: ov.value.unwrap_or_default(),
                        },
                    );
                }
            }
        }
    }

    fn validate(&self) -> Result<()> {
        UafConfig::validate(self)
    }
}

impl UafConfig {
    /// 解析 TOML 文本（默认层 + 可选覆盖层）
    pub fn parse(base_toml: &str, overlay_toml: Option<&str>) -> Result<Self> {
        parse_with_overlay(base_toml, overlay_toml)
    }

    /// 载入：默认层文件 + 显式指定的覆盖层文件
    pub fn load(base: impl AsRef<Path>, overlay: Option<&Path>) -> Result<Self> {
        let base = base.as_ref();
        let base_text = std::fs::read_to_string(base)
            .with_context(|| format!("读取剧本配置失败: {}", base.display()))?;
        let overlay_text = match overlay {
            Some(path) => Some(
                std::fs::read_to_string(path)
                    .with_context(|| format!("读取剧本覆盖配置失败: {}", path.display()))?,
            ),
            None => None,
        };
        Self::parse(&base_text, overlay_text.as_deref())
            .with_context(|| format!("剧本配置来源: {}", base.display()))
    }

    /// 载入：默认层 + 约定覆盖层（`<dir>/uaf_config.toml`，存在才合并）
    pub fn load_with_overlay_file(
        base_dir: impl AsRef<Path>,
        dir: impl AsRef<Path>,
    ) -> Result<Self> {
        let overlay = dir.as_ref().join(UAF_CONFIG_FILE);
        let overlay = overlay.exists().then_some(overlay);
        Self::load(base_dir.as_ref().join(UAF_CONFIG_FILE), overlay.as_deref())
    }

    /// 统计卡组中 5 类训练卡（`card_type` 0..5）的张数 `[速, 耐, 力, 根, 智]`（友人/团队卡不计入）
    #[must_use]
    pub fn deck_composition(deck: &[SupportCard]) -> [usize; 5] {
        let mut comp = [0usize; 5];
        for card in deck {
            if let Ok(idx) = usize::try_from(card.card_type)
                && idx < 5
            {
                comp[idx] += 1;
            }
        }
        comp
    }

    /// 按 5 维配卡构成解析最终生效的 [`ValueWeightsConfig`]
    ///
    /// 叠加顺序：全局 `[value]` → `[decks.default].value`（若存在）→ 首个 `comp` 精确匹配的非 `default` 档。
    #[must_use]
    pub fn resolve_value_weights(&self, comp: [usize; 5]) -> ValueWeightsConfig {
        let mut weights = self.value.clone();
        if let Some(def) = self.decks.get("default") {
            def.value.apply_to(&mut weights);
        }
        for (name, profile) in &self.decks {
            if name != "default" && profile.comp == comp {
                profile.value.apply_to(&mut weights);
                break;
            }
        }
        weights
    }

    /// 按卡组对象解析出已落位 `[decks.<name>]` 权重的配置副本
    #[must_use]
    pub fn for_deck_cards(&self, deck: &[SupportCard]) -> Self {
        self.for_deck_comp(Self::deck_composition(deck))
    }

    /// 按 5 维配卡构成解析出已落位 `[decks.<name>]` 权重的配置副本
    #[must_use]
    pub fn for_deck_comp(&self, comp: [usize; 5]) -> Self {
        let mut cfg = self.clone();
        cfg.value = self.resolve_value_weights(comp);
        cfg
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.search.coarse_n > 0, "search.coarse_n 必须 > 0");
        ensure!(self.search.coarse_keep >= 2, "search.coarse_keep 必须 >= 2");
        ensure!(
            self.search.apex.temperature.is_finite() && self.search.apex.temperature > 0.0,
            "search.apex.temperature 必须为有限正数"
        );
        ensure!(
            self.search.apex.ref_score.is_finite(),
            "search.apex.ref_score 必须为有限数"
        );
        ensure!(
            self.search.apex.min_ess_ratio.is_finite()
                && self.search.apex.min_ess_ratio > 0.0
                && self.search.apex.min_ess_ratio <= 1.0,
            "search.apex.min_ess_ratio 必须在 (0, 1] 内"
        );
        self.search
            .darc
            .to_risk_config()
            .validate(crate::MAX_TURN + 1)
            .context("search.darc 参数非法")?;
        let se = &self.skill_eval;
        ensure!(
            se.pool_skill_count.is_finite() && se.pool_skill_count > 0.0,
            "skill_eval.pool_skill_count 必须 > 0"
        );
        ensure!(
            se.pool_base_cost.is_finite() && se.pool_base_cost > 0.0,
            "skill_eval.pool_base_cost 必须 > 0"
        );
        ensure!(
            se.inherit_hint_per_wave.is_finite() && se.inherit_hint_per_wave >= 0.0,
            "skill_eval.inherit_hint_per_wave 必须为有限非负数"
        );
        ensure!(
            se.knee_ratio.is_finite() && se.knee_ratio > 0.0 && se.knee_ratio < 1.0,
            "skill_eval.knee_ratio 必须在 (0, 1) 内"
        );
        ensure!(
            se.k_hi.is_finite() && se.k_hi >= 0.0 && se.k_lo.is_finite() && se.k_lo >= 0.0,
            "skill_eval.k_hi/k_lo 必须非负"
        );
        ensure!(
            se.tail_slope.is_finite()
                && se.tail_slope >= 0.0
                && se.pt_favor_rate.is_finite()
                && se.pt_favor_rate > 0.0,
            "skill_eval.tail_slope 必须非负且 pt_favor_rate > 0"
        );
        let w = &self.value;
        for (name, val) in [
            ("status_scale", w.status_scale),
            ("pt_scale", w.pt_scale),
            ("level_scale", w.level_scale),
            ("competition_urgency_scale", w.competition_urgency_scale),
            ("buff_tier_scale", w.buff_tier_scale),
            ("social_scale", w.social_scale),
            ("hint_scale", w.hint_scale),
            ("vital_cost_scale", w.vital_cost_scale),
            ("fail_penalty_scale", w.fail_penalty_scale),
            ("xiangtan_cost_scale", w.xiangtan_cost_scale),
            ("ryoka_outgoing_scale", w.ryoka_outgoing_scale),
        ] {
            ensure!(
                val.is_finite() && val >= 0.0,
                "value.{name} 必须为有限非负数"
            );
        }
        for (name, profile) in &self.decks {
            profile.value.validate(&format!("decks.{name}.value"))?;
        }
        Ok(())
    }
}

impl Default for SkillEvalConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            pool_skill_count: 75.0,
            pool_base_cost: 12500.0,
            inherit_skill_count: 15.0,
            inherit_hint_per_wave: 12.0,
            post_inherit_fixed_tail: 7.0,
            fallback_card_dedup_ratio: 0.85,
            fallback_base_cost: 165.0,
            knee_ratio: 0.33,
            k_hi: 1.77,
            k_lo: 1.28,
            tail_slope: 0.10,
            pt_favor_rate: 1.0,
        }
    }
}

impl Default for ValueWeightsConfig {
    fn default() -> Self {
        Self {
            status_scale: 0.32,
            pt_scale: 0.50,
            level_scale: 1.00,
            competition_urgency_scale: 0.44,
            buff_tier_scale: 0.35,
            social_scale: 1.04,
            hint_scale: 1.00,
            vital_cost_scale: 1.20,
            fail_penalty_scale: 1.92,
            xiangtan_cost_scale: 1.70,
            ryoka_outgoing_scale: 0.20,
        }
    }
}

impl Default for UafConfig {
    fn default() -> Self {
        Self {
            trainer: TrainerConfig {
                use_distilled: true,
            },
            search: SearchScopeConfig {
                scheme: SearchSchemeKind::Race,
                mode: SearchMode::Darc,
                event: true,
                search_n: 8192,
                coarse_threshold: 10,
                coarse_prefilter: 24,
                coarse_n: 32,
                coarse_keep: 10,
                unbiased_eval_n: 0,
                apex: ApexConfig {
                    temperature: 3500.0,
                    ref_score: 40500.0,
                    min_ess_ratio: 0.15,
                },
                darc: DarcConfig::default(),
            },
            skill_eval: SkillEvalConfig::default(),
            value: ValueWeightsConfig::default(),
            decks: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing;

    #[test]
    fn load_repo_config_ok() -> Result<()> {
        let cfg = UafConfig::load(testing::data_dir().join(UAF_CONFIG_FILE), None)?;
        assert_eq!(cfg.search.scheme, SearchSchemeKind::Race);
        assert!(cfg.search.event);
        assert!(cfg.decks.contains_key("default"));
        assert!(cfg.decks.contains_key("21101"));
        assert!(cfg.decks.contains_key("21011"));
        assert!(cfg.decks.contains_key("21110"));
        assert!(cfg.decks.contains_key("20111"));
        Ok(())
    }

    #[test]
    fn overlay_overrides_mode_darc_apex_skill_eval_and_decks() -> Result<()> {
        let base = std::fs::read_to_string(testing::data_dir().join(UAF_CONFIG_FILE))?;
        let overlay = r#"
[search]
mode = "darc"
event = false
search_n = 1024
[search.apex]
temperature = 3000.0
[search.darc]
lambda_max = 0.40
min_turn = 14
[skill_eval]
pt_favor_rate = 1.15
[value]
level_scale = 1.25
[decks.21110.value]
status_scale = 0.65
"#;
        let cfg = UafConfig::parse(&base, Some(overlay))?;
        assert_eq!(cfg.search.mode, SearchMode::Darc);
        assert!(!cfg.search.event);
        assert_eq!(cfg.search.search_n, 1024);
        assert_eq!(cfg.search.apex.temperature, 3000.0);
        assert_eq!(cfg.search.darc.lambda_max, 0.40);
        assert_eq!(cfg.search.darc.min_turn, 14);
        assert_eq!(cfg.skill_eval.pt_favor_rate, 1.15);
        assert_eq!(cfg.value.level_scale, 1.25);
        let w_21110 = cfg.resolve_value_weights([2, 1, 1, 1, 0]);
        assert_eq!(w_21110.status_scale, 0.65);
        Ok(())
    }

    #[test]
    fn unknown_key_and_legacy_apex_enabled_rejected() {
        let base =
            std::fs::read_to_string(testing::data_dir().join(UAF_CONFIG_FILE)).expect("读取配置");
        assert!(UafConfig::parse(&base, Some("[search]\nunknown = 1\n")).is_err());
        assert!(UafConfig::parse(&base, Some("[search.apex]\nenabled = true\n")).is_err());
    }
}
