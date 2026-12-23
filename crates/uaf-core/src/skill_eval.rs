//! UAF 终局 PT 与技能池两段凹函数估值模块
//!
//! UAF 存在黄 Buff 全员红点（高频 Hint）与五届运动会大量 PT 奖励，后期极易出现技能池饱和或 PT 边际收益递减。
//! 本模块将纯技能点 `skill_pt`、技能池容量（`pool_base_cost` / `pool_skill_count`）、总折扣等级（`total_hints`）
//! 与切状态（小切 / 切者）折算为两段凹函数估值 `(effective_score, overflow_score)`：
//! - `P <= C_knee`：高斜率段 `k_hi * mult`
//! - `C_knee < P <= C_max`：递减斜率段 `k_lo * mult`
//! - `P > C_max`：溢出护栏段 `tail_slope`（不吃 `pt_favor_rate` 放大，防止高估溢出 PT）

use anyhow::Result;
use umaai_core::UmaFlags;
use umasim::game::{Game, Uma};

use crate::config::SkillEvalConfig;
use crate::game::UafGame;

/// 读取马娘状态里的「切」折扣率：切者 `0.10`、小切 `0.04`、无 `0.0`（切者优先于小切）
#[must_use]
pub fn qie_discount_of(flags: &UmaFlags) -> f64 {
    if flags.qiezhe {
        0.10
    } else if flags.xiaoqie {
        0.04
    } else {
        0.0
    }
}

/// 计算当前折扣乘子 `mult`、饱和上限 `c_max` 与拐点 `c_knee`
#[inline]
fn pool_curve_params(
    n_end: f64,
    total_base_cost: f64,
    total_hints: f64,
    qie_discount: f64,
    cfg: &SkillEvalConfig,
) -> (f64, f64, f64) {
    let n = n_end.max(1.0);
    let h_bar = (total_hints / n).clamp(0.0, 5.0);
    let q = qie_discount.clamp(0.0, 0.50);
    let f0 = 1.0 / (1.0 - q);
    let f5 = 1.0 / (0.60 - q);
    let mult = f0 + (f5 - f0) * (h_bar / 5.0);
    let c_max = (total_base_cost / mult).max(0.0);
    let c_knee = cfg.knee_ratio * c_max;
    (mult, c_max, c_knee)
}

/// 计算纯技能点两段凹函数估值分量 `(effective_score, overflow_score)`
#[must_use]
pub fn eval_skill_score_parts(
    pure_pt: f64,
    n_end: f64,
    total_base_cost: f64,
    total_hints: f64,
    qie_discount: f64,
    cfg: &SkillEvalConfig,
) -> (f64, f64) {
    let p = pure_pt.max(0.0);
    let (mult, c_max, c_knee) = pool_curve_params(n_end, total_base_cost, total_hints, qie_discount, cfg);
    let m1 = cfg.k_hi * mult;
    let m2 = cfg.k_lo * mult;
    if p <= c_knee {
        (p * m1, 0.0)
    } else if p <= c_max {
        (c_knee * m1 + (p - c_knee) * m2, 0.0)
    } else {
        (c_knee * m1 + (c_max - c_knee) * m2, (p - c_max) * cfg.tail_slope)
    }
}

/// 当前局面的技能点边际价值（供手写启发式 `value.rs` 使用，随累计 PT 与 Hint 逼近饱和平滑递减）
#[must_use]
pub fn marginal_pt_weight(uma: &Uma, cfg: &SkillEvalConfig) -> f64 {
    if !cfg.enabled {
        return if uma.flags.qiezhe { 2.2 } else { 2.0 };
    }
    let q = qie_discount_of(&uma.flags);
    let (mult, c_max, c_knee) = pool_curve_params(
        cfg.pool_skill_count,
        cfg.pool_base_cost,
        f64::from(uma.total_hints.max(0)),
        q,
        cfg,
    );
    let p = f64::from(uma.skill_pt.max(0));
    if p <= c_knee {
        cfg.k_hi * mult * cfg.pt_favor_rate
    } else if p <= c_max {
        cfg.k_lo * mult * cfg.pt_favor_rate
    } else {
        cfg.tail_slope
    }
}

/// 计算终局综合评分：`skill_eval.enabled == true` 时用两段凹函数替换 `uma.score_parts().pt` 线性项
pub fn terminal_score(game: &UafGame, cfg: &SkillEvalConfig) -> Result<f64> {
    let parts = game.uma().score_parts()?;
    if !cfg.enabled {
        return Ok(f64::from(parts.total()));
    }
    let five_sum: i32 = parts.five_status.iter().sum();
    let pure_pt = f64::from(game.uma().skill_pt.max(0));
    let q = qie_discount_of(&game.uma().flags);
    let (eff, ov) = eval_skill_score_parts(
        pure_pt,
        cfg.pool_skill_count,
        cfg.pool_base_cost,
        f64::from(game.uma().total_hints.max(0)),
        q,
        cfg,
    );
    Ok(f64::from(five_sum + parts.skill) + eff * cfg.pt_favor_rate + ov)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qie_discount_priority_and_values() {
        assert_eq!(qie_discount_of(&UmaFlags::default()), 0.0);
        assert_eq!(
            qie_discount_of(&UmaFlags {
                xiaoqie: true,
                ..Default::default()
            }),
            0.04
        );
        assert_eq!(
            qie_discount_of(&UmaFlags {
                qiezhe: true,
                xiaoqie: true,
                ..Default::default()
            }),
            0.10
        );
    }

    #[test]
    fn concave_curve_bends_down_and_guards_overflow() {
        let cfg = SkillEvalConfig {
            pt_favor_rate: 3.0,
            ..SkillEvalConfig::default()
        };
        let (eff_lo, ov_lo) = eval_skill_score_parts(2_000.0, 75.0, 12_500.0, 150.0, 0.0, &cfg);
        let (eff_mid, ov_mid) = eval_skill_score_parts(8_000.0, 75.0, 12_500.0, 150.0, 0.0, &cfg);
        let (eff_hi, ov_hi) = eval_skill_score_parts(15_000.0, 75.0, 12_500.0, 150.0, 0.0, &cfg);
        let (eff_hi2, ov_hi2) = eval_skill_score_parts(16_000.0, 75.0, 12_500.0, 150.0, 0.0, &cfg);

        assert_eq!(ov_lo, 0.0);
        assert_eq!(ov_mid, 0.0);
        assert!(eff_mid > eff_lo);
        assert_eq!(eff_hi, eff_hi2, "超过 C_max 后有效区得分饱和");
        let ov_slope = ((eff_hi2 * cfg.pt_favor_rate + ov_hi2) - (eff_hi * cfg.pt_favor_rate + ov_hi)) / 1000.0;
        assert!(
            (ov_slope - cfg.tail_slope).abs() < 1e-9,
            "溢出区边际斜率不应被 pt_favor_rate 放大"
        );
    }
}
