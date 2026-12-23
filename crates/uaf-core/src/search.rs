//! UAF 搜索层：`RACE + APEX` 与峰值回合两阶段 CRN 粗筛
//!
//! 职责拆分为：
//! - [`game`]：`FlatSearchGame` 契约实现（`RolloutTrainer = UafTrainer`）；
//! - [`apex`]：APEX 指数效用确定性等价（CE）与 CRN 配对显著性统计量；
//! - [`trainer`]：整局搜索驱动训练员 [`SearchTrainer`]。

pub mod apex;
pub mod game;
pub mod trainer;

use anyhow::{Result, anyhow, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;
use umasim::game::Game;
use umasim::search::{FlatSearchGame, SearchConfig, race_z_threshold};

use crate::UafConfig;
use crate::game::{Action, UafGame};
use crate::skill_eval;
use crate::trainer::UafTrainer;

pub use trainer::SearchTrainer;

/// 几何倍增 RACE 首个检验里程碑（与引擎 `RACE_INIT_N` 对齐）
const RACE_INIT_N: usize = 64;
/// 峰值回合粗筛的 Delta 法乐观上界系数（`CE + COARSE_UCB_Z * SE_delta(CE)`）
const COARSE_UCB_Z: f64 = 1.0;

/// UAF `RACE + APEX` 根节点搜索输出
#[derive(Debug, Clone, PartialEq)]
pub struct SearchOutput {
    /// 中选动作
    pub best_action: Action,
    /// 中选动作在 `list_actions` 中的下标
    pub best_idx: usize,
    /// 全部合法动作列表
    pub actions: Vec<Action>,
    /// 各候选最终 rollout 样本数
    pub candidate_n: Vec<usize>,
    /// 各候选算术平均终局分
    pub candidate_means: Vec<f64>,
    /// 各候选 APEX 确定性等价分（`apex.enabled == false` 时等于 `candidate_means`）
    pub candidate_ce: Vec<f64>,
    /// 本回合是否触发了峰值回合两阶段粗筛
    pub coarse_filtered: bool,
    /// 粗筛后进入精筛的候选数量
    pub coarse_survivors: usize,
    /// 本次搜索总 rollout 次数
    pub total_rollouts: usize,
    /// 中选动作的 rollout 终局分样本标准差（供在线 `LuckTracker` 使用）
    pub best_stdev: f64,
    /// 中选动作的 Kish 有效样本量（ESS）
    pub best_ess: f64,
    /// 中选动作的 Kish 有效样本比例（ESS / N）
    pub best_ess_ratio: f64,
    /// 是否触发 APEX ESS 退化告警（`best_ess_ratio < min_ess_ratio`）
    pub ess_warning: bool,
}

/// 兼容旧接口的最小搜索结果
#[derive(Debug, Clone, PartialEq)]
pub struct SearchExample {
    /// 中选动作
    pub best_action: Action,
    /// 中选动作在 `list_actions` 里的下标
    pub best_idx: usize,
    /// 各候选的 rollout 样本数
    pub candidate_n: Vec<usize>,
    /// 各候选的算术平均分
    pub candidate_means: Vec<f64>,
}

/// 派生第 `sample_idx` 次 CRN 共享 rollout 种子（同一次搜索内所有候选共用同一批种子）
#[inline]
const fn crn_seed(base_seed: u64, sample_idx: usize) -> u64 {
    let x = base_seed.wrapping_add((sample_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// 单次整局 Rollout：分叉根节点、执行首步候选动作并推进至 78 回合终局，返回终局评分
pub fn rollout_once(
    root: &UafGame,
    action: Action,
    rollout_seed: u64,
    trainer: &UafTrainer,
) -> Result<f64> {
    let mut branch = root.fork_for_rollout(rollout_seed);
    let mut decision = StdRng::seed_from_u64(rollout_seed ^ 0x517C_C1B7_2722_0A95);
    branch.apply_root_action(&action, &mut decision)?;
    while branch.next() {
        branch.run_stage(trainer, &mut decision)?;
    }
    skill_eval::terminal_score(&branch, &trainer.config().skill_eval)
}

/// 在给定局面上运行 `RACE + APEX`（使用默认纯手写启发式作 Rollout 策略）
pub fn search_root(game: &UafGame, config: &UafConfig, seed: u64) -> Result<SearchOutput> {
    let trainer = UafTrainer::new(config.clone());
    search_root_with_trainer(game, config, &trainer, seed)
}

/// 在给定局面上运行 `RACE + APEX`（使用调用方提供的 `trainer` 执行策略保送与全部 Rollout）
pub fn search_root_with_trainer(
    game: &UafGame,
    config: &UafConfig,
    trainer: &UafTrainer,
    seed: u64,
) -> Result<SearchOutput> {
    let mut root = game.clone();
    root.set_rule_master(seed);
    let actions = root.list_actions()?;
    ensure!(!actions.is_empty(), "当前局面没有合法动作可供搜索");

    let policy_argmax = trainer.best_action_index(&root, &actions)?;

    if actions.len() == 1 || config.search.search_n == 0 {
        let scores = trainer.score_actions(&root, &actions);
        return Ok(SearchOutput {
            best_action: actions[policy_argmax],
            best_idx: policy_argmax,
            actions,
            candidate_n: vec![0; scores.len()],
            candidate_means: scores.clone(),
            candidate_ce: scores,
            coarse_filtered: false,
            coarse_survivors: 1,
            total_rollouts: 0,
            best_stdev: 0.0,
            best_ess: 0.0,
            best_ess_ratio: 1.0,
            ess_warning: false,
        });
    }

    let num_actions = actions.len();
    let max_n = config.search.search_n;
    let apex_cfg = &config.search.apex;

    let mut raw_scores: Vec<Vec<f64>> = vec![Vec::new(); num_actions];
    let mut utilities: Vec<Vec<f64>> = vec![Vec::new(); num_actions];
    let mut active: Vec<usize> = (0..num_actions).collect();
    let mut sample_cursor: usize = 0;
    let mut total_rollouts: usize = 0;
    let mut coarse_filtered = false;

    // 阶段 1：峰值回合（合法动作数 > coarse_threshold）先跑 CRN 粗筛并强制保送 policy_argmax
    if num_actions > config.search.coarse_threshold && max_n > config.search.coarse_n {
        coarse_filtered = true;
        let coarse_n = config.search.coarse_n.min(max_n);
        let jobs: Vec<(usize, u64)> = active
            .iter()
            .flat_map(|&idx| (0..coarse_n).map(move |k| (idx, crn_seed(seed, k))))
            .collect();
        let results: Result<Vec<(usize, f64)>> = jobs
            .into_par_iter()
            .map(|(idx, rseed)| {
                let s = rollout_once(&root, actions[idx], rseed, trainer)?;
                Ok((idx, s))
            })
            .collect();
        for (idx, s) in results? {
            raw_scores[idx].push(s);
            utilities[idx].push(apex::utility(s, apex_cfg));
            total_rollouts += 1;
        }
        sample_cursor = coarse_n;

        // 按粗筛乐观上界（CE + COARSE_UCB_Z * SE）降序保留前 coarse_keep，并强制保送 policy_argmax
        let mut ranked: Vec<(usize, f64)> = active
            .iter()
            .map(|&idx| (idx, apex::ce_ucb(&raw_scores[idx], apex_cfg, COARSE_UCB_Z)))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let keep = config.search.coarse_keep.clamp(2, num_actions);
        let mut survivors: Vec<usize> = ranked.into_iter().take(keep).map(|(idx, _)| idx).collect();
        if !survivors.contains(&policy_argmax) {
            if let Some(last) = survivors.last_mut() {
                *last = policy_argmax;
            } else {
                survivors.push(policy_argmax);
            }
        }
        survivors.sort_unstable();
        active = survivors;
    }

    let coarse_survivors = active.len();

    // 阶段 2：几何倍增 CRN RACE + APEX 精筛（64→128→256→...→max_n，对齐引擎 `race_z_threshold` 避免高频 peeking 膨胀）
    while sample_cursor < max_n && active.len() > 1 {
        let next_milestone = if sample_cursor < RACE_INIT_N {
            RACE_INIT_N
        } else {
            sample_cursor.saturating_mul(2)
        };
        let batch_end = next_milestone.min(max_n);
        let jobs: Vec<(usize, u64)> = active
            .iter()
            .flat_map(|&idx| (sample_cursor..batch_end).map(move |k| (idx, crn_seed(seed, k))))
            .collect();
        let results: Result<Vec<(usize, f64)>> = jobs
            .into_par_iter()
            .map(|(idx, rseed)| {
                let s = rollout_once(&root, actions[idx], rseed, trainer)?;
                Ok((idx, s))
            })
            .collect();
        for (idx, s) in results? {
            raw_scores[idx].push(s);
            utilities[idx].push(apex::utility(s, apex_cfg));
            total_rollouts += 1;
        }
        sample_cursor = batch_end;

        if sample_cursor >= RACE_INIT_N && active.len() > 1 {
            let z_thresh = race_z_threshold(sample_cursor);
            let leader = *active
                .iter()
                .max_by(|&&a, &&b| {
                    apex::certainty_equivalent(&raw_scores[a], apex_cfg)
                        .total_cmp(&apex::certainty_equivalent(&raw_scores[b], apex_cfg))
                })
                .ok_or_else(|| anyhow!("RACE 活跃候选为空"))?;
            let leader_u = &utilities[leader];
            active.retain(|&idx| {
                if idx == leader {
                    return true;
                }
                match apex::paired_z_stat(leader_u, &utilities[idx]) {
                    Some(z) => z <= z_thresh,
                    None => true,
                }
            });
        }
    }

    // 汇总各候选统计并按最终 APEX CE 选优（优先在存活候选集内选优）
    let candidate_n: Vec<usize> = raw_scores.iter().map(Vec::len).collect();
    let candidate_means: Vec<f64> = raw_scores
        .iter()
        .map(|xs| {
            if xs.is_empty() {
                f64::NEG_INFINITY
            } else {
                xs.iter().sum::<f64>() / xs.len() as f64
            }
        })
        .collect();
    let candidate_ce: Vec<f64> = raw_scores
        .iter()
        .map(|xs| apex::certainty_equivalent(xs, apex_cfg))
        .collect();

    let best_idx = *active
        .iter()
        .max_by(|&&a, &&b| candidate_ce[a].total_cmp(&candidate_ce[b]))
        .ok_or_else(|| anyhow!("搜索结束后无存活候选"))?;

    let best_scores = &raw_scores[best_idx];
    let best_stdev = if best_scores.len() > 1 {
        let m = candidate_means[best_idx];
        let var = best_scores.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / (best_scores.len() - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    let best_ess = apex::kish_ess(best_scores, apex_cfg);
    let best_ess_ratio = apex::ess_ratio(best_scores, apex_cfg);
    let ess_warning = apex_cfg.enabled && !best_scores.is_empty() && best_ess_ratio < apex_cfg.min_ess_ratio;

    Ok(SearchOutput {
        best_action: actions[best_idx],
        best_idx,
        actions,
        candidate_n,
        candidate_means,
        candidate_ce,
        coarse_filtered,
        coarse_survivors,
        total_rollouts,
        best_stdev,
        best_ess,
        best_ess_ratio,
        ess_warning,
    })
}

/// 兼容接口：以引擎 `SearchConfig` 预算调用 `search_root`（纯手写 Rollout）
pub fn search_example(game: &UafGame, config: SearchConfig, seed: u64) -> Result<SearchExample> {
    let mut uaf_cfg = UafConfig::default();
    uaf_cfg.search.search_n = config.search_n;
    let trainer = UafTrainer::new(uaf_cfg.clone());
    search_example_with_trainer(game, config, &trainer, seed)
}

/// 兼容接口：以引擎 `SearchConfig` 预算与指定训练员调用 `search_root_with_trainer`
pub fn search_example_with_trainer(
    game: &UafGame,
    config: SearchConfig,
    trainer: &UafTrainer,
    seed: u64,
) -> Result<SearchExample> {
    let mut uaf_cfg = trainer.config().clone();
    uaf_cfg.search.search_n = config.search_n;
    let out = search_root_with_trainer(game, &uaf_cfg, trainer, seed)?;
    Ok(SearchExample {
        best_action: out.best_action,
        best_idx: out.best_idx,
        candidate_n: out.candidate_n,
        candidate_means: out.candidate_means,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use umaai::Config;

    use super::*;
    use crate::heads::distilled_head::{
        DISTILLED_CAND_DIM, DISTILLED_GROUPS, DISTILLED_HIDDEN_DIM, DISTILLED_STATE_DIM, DISTILLED_VERSION,
        DistilledPolicy,
    };
    use crate::testing;
    use crate::{UafData, build_game};

    fn dummy_nonzero_distilled() -> Arc<DistilledPolicy> {
        let zeros_state = format!("[{}]", ["0.0"; DISTILLED_STATE_DIM].join(", "));
        let zeros_cand = format!("[{}]", ["0.0"; DISTILLED_CAND_DIM].join(", "));
        let w_state = vec![zeros_state; DISTILLED_HIDDEN_DIM].join(",\n");
        let w_cand = vec![zeros_cand; DISTILLED_HIDDEN_DIM].join(",\n");
        let mut group_rows = Vec::with_capacity(DISTILLED_GROUPS);
        for g in 0..DISTILLED_GROUPS {
            let mut row = [0.0_f32; DISTILLED_HIDDEN_DIM];
            row[0] = (g as f32 + 1.0) * 10.0;
            group_rows.push(format!(
                "[{}]",
                row.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(", ")
            ));
        }
        let group_bias = group_rows.join(",\n");
        let b1 = ["0.0"; DISTILLED_HIDDEN_DIM].join(", ");
        let mut w2 = ["0.0"; DISTILLED_HIDDEN_DIM];
        w2[0] = "5.0";
        let toml = format!(
            "version = {DISTILLED_VERSION}\nhidden = {DISTILLED_HIDDEN_DIM}\nw_state = [{w_state}]\nw_cand = [{w_cand}]\ngroup_bias = [{group_bias}]\nb1 = [{b1}]\nw2 = [{}]\nb2 = 12.5\n",
            w2.join(", ")
        );
        Arc::new(DistilledPolicy::parse_toml(&toml).expect("合成测试蒸馏权重应合法"))
    }

    #[test]
    fn race_apex_search_returns_aligned_stats_and_triggers_coarse_filter() -> Result<()> {
        let Some(dir) = testing::static_data_dir() else {
            return Ok(());
        };
        umaai_core::Data::init(&dir)?;
        let cfg = Config::load_from_data_root(&dir, None)?;
        let data = Arc::new(UafData::load(testing::data_dir())?);
        let mut game = build_game(&cfg, data)?;
        game.set_rule_master(7);
        game.run_stage(&UafTrainer::default(), &mut StdRng::seed_from_u64(7))?;
        game.next();

        let mut uaf_cfg = UafConfig::default();
        uaf_cfg.search.search_n = 16;
        uaf_cfg.search.coarse_threshold = 4;
        uaf_cfg.search.coarse_n = 4;
        uaf_cfg.search.coarse_keep = 4;

        let out = search_root(&game, &uaf_cfg, 7)?;
        assert_eq!(out.candidate_n.len(), out.actions.len());
        assert_eq!(out.candidate_ce.len(), out.actions.len());
        assert!(out.best_idx < out.actions.len());
        assert!(out.total_rollouts > 0);
        if out.actions.len() > 4 {
            assert!(out.coarse_filtered);
            assert!(out.coarse_survivors <= 4);
        }
        Ok(())
    }

    #[test]
    fn search_root_with_trainer_applies_distilled_policy() -> Result<()> {
        let Some(dir) = testing::static_data_dir() else {
            return Ok(());
        };
        umaai_core::Data::init(&dir)?;
        let cfg = Config::load_from_data_root(&dir, None)?;
        let data = Arc::new(UafData::load(testing::data_dir())?);
        let mut game = build_game(&cfg, data)?;
        game.set_rule_master(7);
        game.run_stage(&UafTrainer::default(), &mut StdRng::seed_from_u64(7))?;
        game.next();

        let mut uaf_cfg = UafConfig::default();
        uaf_cfg.search.search_n = 0;
        let base_trainer = UafTrainer::new(uaf_cfg.clone());
        let dist_trainer = UafTrainer::with_distilled(uaf_cfg.clone(), Some(dummy_nonzero_distilled()));
        assert!(dist_trainer.has_distilled());

        let base_out = search_root_with_trainer(&game, &uaf_cfg, &base_trainer, 7)?;
        let dist_out = search_root_with_trainer(&game, &uaf_cfg, &dist_trainer, 7)?;
        assert_ne!(base_out.candidate_ce, dist_out.candidate_ce, "蒸馏残差头应对搜索输出生效");
        Ok(())
    }
}
