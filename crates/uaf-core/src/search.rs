//! UAF 搜索层：复用引擎 [`FlatSearch`]，支持 `Mean / APEX / D-ARC (IF-Paired J-Race)` 显式模式切换与多选事件搜索
//!
//! 职责拆分为：
//! - [`game`]：`FlatSearchGame` 契约实现（`RolloutTrainer = UafTrainer`）；
//! - [`apex`]：APEX 指数效用确定性等价（CE）、Delta 法标准误、Kish ESS 与 CRN 配对检验；
//! - [`trainer`]：整局搜索驱动训练员 [`SearchTrainer`]（内置局隔离 `LuckTracker` 与事件搜索接入）。
//!
//! 采样、CRN 种子、倍增 Race 淘汰、D-ARC IF-Paired J-Race、有序 rollout 记录（[`OrderedRollouts`]）
//! 与探针统计全部委托给引擎 [`FlatSearch`]，避免手写循环与引擎口径分叉。

pub mod apex;
pub mod game;
pub mod trainer;

use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;
use umaai_core::gamedata::EventData;
use umasim::game::Game;
use umasim::luck::{DecisionInput, DecisionSurface, LuckTracker};
use umasim::search::objective::{RiskContext, RiskGate};
use umasim::search::{
    FlatSearch, FlatSearchGame, OrderedRollouts, RolloutOutcome, SearchConfig, SearchProbe,
    SearchScheme, race_paired_diff,
};

use crate::UafConfig;
use crate::config::{ApexConfig, SearchMode};
use crate::game::{Action, Stage, UafGame};
use crate::trainer::UafTrainer;
use crate::value::next_competition_info;

pub use trainer::SearchTrainer;

umasim::define_terminal_record!(
    /// 单次 UAF rollout 终局观测（与风险效用解耦，供原始均分与标准差统计）
    UafTerminal,
    /// 逐候选终局观测汇总
    UafTerminalStats {
        terminal_score => { key: "terminal_score", label: "终局评估分", unit: "score" },
    }
);

/// 一次搜索的 rollout 健康度（由引擎 `SearchProbe` 汇总）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RolloutHealth {
    /// 计划 rollout 总数
    pub planned: usize,
    /// 成功 rollout 总数
    pub succeeded: usize,
    /// 失败（`Err`）rollout 总数
    pub failed: usize,
}

impl RolloutHealth {
    /// 是否完全干净（无失败 rollout）
    #[must_use]
    pub const fn is_clean(self) -> bool {
        self.failed == 0
    }
}

/// UAF 根节点训练搜索输出（支持 `Mean / APEX / D-ARC` 三模式统一结构）
#[derive(Debug, Clone)]
pub struct SearchOutput {
    /// 本次生效搜索模式
    pub search_mode: SearchMode,
    /// 中选动作
    pub best_action: Action,
    /// 中选动作在 `list_actions` 中的下标
    pub best_idx: usize,
    /// 策略先验（手写 + 蒸馏）打分最高的动作下标
    pub policy_argmax: usize,
    /// 全部合法动作列表
    pub actions: Vec<Action>,
    /// 各候选最终 rollout 样本数
    pub candidate_n: Vec<usize>,
    /// 各候选算术平均终局分
    pub candidate_means: Vec<f64>,
    /// 各候选 APEX 确定性等价分（无论模式均按 `config.search.apex` 计算，便于跨模式对照）
    pub candidate_ce: Vec<f64>,
    /// 各候选相对 `best_idx` 的 CRN 配对差分标准误（与终局分同量纲；`best_idx` 自身或无 ≥2 配对时为 `None`）
    pub paired_se: Vec<Option<f64>>,
    /// 本回合是否触发了峰值回合两阶段粗筛
    pub coarse_filtered: bool,
    /// 粗筛后进入精筛的候选数量
    pub coarse_survivors: usize,
    /// 进入精筛阶段的候选动作下标列表（未粗筛时为全候选 `0..actions.len()`）
    pub fine_indices: Vec<usize>,
    /// 本次搜索总 rollout 次数（粗筛 + 精筛）
    pub total_rollouts: usize,
    /// 中选动作的 rollout 终局分样本标准差（供在线/离线 `LuckTracker` 使用）
    pub best_stdev: f64,
    /// 中选动作的 Kish 有效样本量（ESS）
    pub best_ess: f64,
    /// 中选动作的 Kish 有效样本比例（ESS / N）
    pub best_ess_ratio: f64,
    /// 是否触发 APEX ESS 退化告警（仅 `SearchMode::Apex` 且 `best_ess_ratio < min_ess_ratio`）
    pub ess_warning: bool,
    /// D-ARC 本次生效风险预算 λ（仅 `SearchMode::Darc` 为 `Some`）
    pub darc_lambda: Option<f64>,
    /// D-ARC 安全门控是否阻断（任一门控触发时为 `true`）
    pub darc_gate_blocked: bool,
    /// 引擎探针汇总的 rollout 健康度
    pub health: RolloutHealth,
    /// 按 CRN 序号对齐的精筛阶段原始分（全候选空间下标对齐）
    pub ordered_rollouts: Option<OrderedRollouts>,
    /// 对中选动作做独立无偏重评后的目标分（`Apex` 时为 CE，否则为算术均值；`unbiased_eval_n == 0` 时为 `None`）
    pub chosen_unbiased_score: Option<f64>,
    /// 对中选动作做独立无偏重评后的算术均值（`unbiased_eval_n == 0` 时为 `None`）
    pub chosen_unbiased_mean: Option<f64>,
}

/// 多选事件搜索输出
#[derive(Debug, Clone)]
pub struct EventSearchOutput {
    /// 本次生效搜索模式
    pub search_mode: SearchMode,
    /// 中选选项下标
    pub best_idx: usize,
    /// 手写启发式基策选出的选项下标
    pub hand_idx: usize,
    /// 各选项最终 rollout 样本数
    pub candidate_n: Vec<usize>,
    /// 各选项算术平均终局分
    pub candidate_means: Vec<f64>,
    /// 各选项 APEX 确定性等价分
    pub candidate_ce: Vec<f64>,
    /// 中选选项的终局分样本标准差
    pub best_stdev: f64,
    /// 本次事件搜索总 rollout 次数
    pub total_rollouts: usize,
    /// D-ARC 本次生效风险预算 λ（仅 `SearchMode::Darc` 为 `Some`）
    pub darc_lambda: Option<f64>,
    /// D-ARC 安全门控是否阻断
    pub darc_gate_blocked: bool,
    /// 引擎探针汇总的 rollout 健康度
    pub health: RolloutHealth,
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

/// 构造 UAF 专属引擎 [`RiskGate`]
///
/// - `early_turn`：`turn < min_turn`；
/// - `ill`：`game.is_ill()`；
/// - `obligation_pending`：UAF 无自选义务赛，恒 `false`；
/// - `scenario_blocked`：距下届运动会 `<= 4` 回合且 3 色 × 5 项存在任一竞技等级未达本届胜线。
#[must_use]
pub fn build_uaf_risk_gate(game: &UafGame, min_turn: i32) -> RiskGate {
    let scenario_blocked = if let Some((_, turns_left, req)) = next_competition_info(game)
        && turns_left <= 4
    {
        game.uaf
            .training_level
            .iter()
            .flat_map(|row| row.iter())
            .any(|&lv| lv < req)
    } else {
        false
    };
    RiskGate {
        early_turn: game.turn() < min_turn,
        obligation_pending: false,
        scenario_blocked,
        ill: game.is_ill(),
    }
}

/// 将搜索原始分数映回终局分（`SearchMode::Apex` 时逆变换指数效用，其余模式恒等）
#[inline]
fn score_from_engine(score: f64, mode: SearchMode, apex_cfg: &ApexConfig) -> f64 {
    match mode {
        SearchMode::Apex => {
            if score > 0.0 && score.is_finite() {
                apex_cfg.ref_score + apex_cfg.temperature * score.ln()
            } else {
                f64::NEG_INFINITY
            }
        }
        SearchMode::Mean | SearchMode::Darc => score,
    }
}

/// 构造引擎 `SearchConfig`（关闭排名加权 `radical_factor_max = 0`，避免与 APEX / D-ARC 叠加）
fn make_engine_search_config(
    scheme: SearchScheme,
    search_n: usize,
    record_ordered: bool,
) -> SearchConfig {
    SearchConfig {
        scheme,
        search_n,
        max_depth: 0,
        radical_factor_max: 0.0,
        use_ucb: false,
        record_ordered_rollouts: record_ordered,
        ..SearchConfig::default()
    }
}

/// 借首轮统计冻结当前回合 D-ARC 的 `(z_luck, sigma_rem)`（不修改外部 `LuckTracker` 状态）
fn freeze_darc_luck(
    luck_tracker: Option<&LuckTracker>,
    turn: i32,
    surface: DecisionSurface,
    hand_mean: f64,
    best_mean: f64,
    rollout_stdev: f64,
) -> (Option<f64>, Option<f64>) {
    let Some(tracker) = luck_tracker else {
        return (None, None);
    };
    if !hand_mean.is_finite() || !best_mean.is_finite() {
        return (tracker.z_luck(), tracker.sigma_rem());
    }
    let mut preview = tracker.clone();
    let input = DecisionInput {
        turn,
        surface,
        hand_official_score: hand_mean,
        best_official_score: best_mean,
        rollout_stdev: rollout_stdev.max(1.0),
        career_failed_rate: 0.0,
        hard_quit_triggered: false,
    };
    let _ = preview.observe_decision(input);
    (preview.z_luck(), preview.sigma_rem())
}

/// 单次整局训练 Rollout：分叉根节点、执行首步候选动作并推进至 78 回合终局，返回终局评分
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
    trainer.terminal_score(&branch)
}

/// 单次整局事件 Rollout：分叉根节点、应用指定事件选项并推进至 78 回合终局，返回终局评分
pub fn rollout_event_once(
    root: &UafGame,
    event: &EventData,
    person_override: Option<usize>,
    choice: usize,
    rollout_seed: u64,
    trainer: &UafTrainer,
) -> Result<f64> {
    let mut branch = root.fork_for_rollout(rollout_seed);
    let mut decision = StdRng::seed_from_u64(rollout_seed ^ 0x517C_C1B7_2722_0A95);
    let mut streams = branch.base.take_rule_streams()?;
    let ev_res =
        branch.finish_begin_after_event(event, person_override, choice, &mut streams.event);
    branch.base.put_rule_streams(streams);
    ev_res?;
    // 在线事件帧还原在 Stage::Train 时需先执行本回合训练阶段，再进入后续阶段推进
    if branch.stage == Stage::Train {
        branch.run_stage(trainer, &mut decision)?;
    }
    while branch.next() {
        branch.run_stage(trainer, &mut decision)?;
    }
    trainer.terminal_score(&branch)
}

/// 在给定局面上运行根节点搜索（使用默认纯手写启发式作 Rollout 策略）
pub fn search_root(game: &UafGame, config: &UafConfig, seed: u64) -> Result<SearchOutput> {
    let trainer = UafTrainer::new(config.clone());
    search_root_with_trainer(game, config, &trainer, seed)
}

/// 在给定局面上运行根节点搜索（不携带跨回合 `LuckTracker`，`Darc` 模式安全退化为 `λ = 0`）
pub fn search_root_with_trainer(
    game: &UafGame,
    config: &UafConfig,
    trainer: &UafTrainer,
    seed: u64,
) -> Result<SearchOutput> {
    search_root_with_trainer_and_luck(game, config, trainer, None, seed)
}

/// 在给定局面上运行根节点搜索（支持 `Mean / APEX / D-ARC` 三模式，可透传 `LuckTracker` 驱动 D-ARC 顺风风险预算）
pub fn search_root_with_trainer_and_luck(
    game: &UafGame,
    config: &UafConfig,
    trainer: &UafTrainer,
    luck_tracker: Option<&LuckTracker>,
    seed: u64,
) -> Result<SearchOutput> {
    let mut root = game.clone();
    root.set_rule_master(seed);
    let actions = root.list_actions()?;
    ensure!(!actions.is_empty(), "当前局面没有合法动作可供搜索");

    let mode = config.search.mode;
    let policy_scores = trainer.score_actions(&root, &actions);
    let mut policy_argmax = 0usize;
    let mut best_policy_score = f64::NEG_INFINITY;
    for (idx, &s) in policy_scores.iter().enumerate() {
        if s > best_policy_score {
            best_policy_score = s;
            policy_argmax = idx;
        }
    }

    if actions.len() == 1 || config.search.search_n == 0 {
        let n_act = policy_scores.len();
        return Ok(SearchOutput {
            search_mode: mode,
            best_action: actions[policy_argmax],
            best_idx: policy_argmax,
            policy_argmax,
            actions,
            candidate_n: vec![0; n_act],
            candidate_means: policy_scores.clone(),
            candidate_ce: policy_scores,
            paired_se: vec![None; n_act],
            coarse_filtered: false,
            coarse_survivors: n_act,
            fine_indices: (0..n_act).collect(),
            total_rollouts: 0,
            best_stdev: 0.0,
            best_ess: 0.0,
            best_ess_ratio: 1.0,
            ess_warning: false,
            darc_lambda: (mode == SearchMode::Darc).then_some(0.0),
            darc_gate_blocked: false,
            health: RolloutHealth::default(),
            ordered_rollouts: None,
            chosen_unbiased_score: None,
            chosen_unbiased_mean: None,
        });
    }

    let num_actions = actions.len();
    let max_n = config.search.search_n;
    let apex_cfg = &config.search.apex;
    let probe: Arc<Mutex<Vec<SearchProbe>>> = Arc::new(Mutex::new(Vec::new()));
    let mut search_rng = StdRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);

    let mut candidate_n = vec![0usize; num_actions];
    let mut candidate_means = vec![f64::NEG_INFINITY; num_actions];
    let mut candidate_ce = vec![f64::NEG_INFINITY; num_actions];
    let mut raw_scores_by_action: Vec<Vec<f64>> = vec![Vec::new(); num_actions];
    let mut fine_indices: Vec<usize> = (0..num_actions).collect();
    let mut coarse_filtered = false;

    // 阶段 1：峰值回合（合法动作数 > coarse_threshold）先可选策略预剪，再用原始终局分 CRN 均值粗筛并保送 policy_argmax
    // （废除等样本量下反向奖励噪点的 ce_ucb，直接按原始分算术均值排名）
    if num_actions > config.search.coarse_threshold && max_n > config.search.coarse_n {
        coarse_filtered = true;
        let coarse_n = config.search.coarse_n.min(max_n);
        let prefilter_k = config.search.coarse_prefilter;
        let coarse_indices: Vec<usize> =
            if prefilter_k > 0 && trainer.has_distilled() && num_actions > prefilter_k {
                let mut by_policy: Vec<(usize, f64)> =
                    policy_scores.iter().copied().enumerate().collect();
                by_policy.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let keep_pre = prefilter_k.max(config.search.coarse_keep).min(num_actions);
                let mut pre: Vec<usize> = by_policy
                    .into_iter()
                    .take(keep_pre)
                    .map(|(i, _)| i)
                    .collect();
                if !pre.contains(&policy_argmax) {
                    if let Some(last) = pre.last_mut() {
                        *last = policy_argmax;
                    } else {
                        pre.push(policy_argmax);
                    }
                }
                pre.sort_unstable();
                pre
            } else {
                (0..num_actions).collect()
            };
        let coarse_actions: Vec<Action> = coarse_indices.iter().map(|&i| actions[i]).collect();

        let coarse_cfg = make_engine_search_config(SearchScheme::Ucb, coarse_n, true);
        let coarse_searcher = FlatSearch::<UafGame>::new(coarse_cfg)
            .with_rollout_trainer(trainer.clone())
            .with_parallel(true)
            .with_probe(Arc::clone(&probe));
        let coarse_out = coarse_searcher.search_with_terminal(
            &root,
            &coarse_actions,
            &mut search_rng,
            |g, a, rseed| {
                let s = rollout_once(g, *a, rseed, trainer)?;
                Ok(RolloutOutcome {
                    score: s,
                    terminal: UafTerminal { terminal_score: s },
                })
            },
        )?;

        let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(coarse_indices.len());
        for (local_i, &orig_idx) in coarse_indices.iter().enumerate() {
            let n = coarse_out.action_results[local_i].count() as usize;
            candidate_n[orig_idx] = n;
            let raw_vec: Vec<f64> = coarse_out
                .ordered_rollouts
                .as_ref()
                .and_then(|o| o.per_candidate.get(local_i))
                .map(|slots| {
                    slots
                        .iter()
                        .copied()
                        .flatten()
                        .filter(|s| s.is_finite())
                        .collect()
                })
                .unwrap_or_default();
            let mean = if coarse_out.terminal_results[local_i].terminal_score.count() > 0 {
                coarse_out.terminal_results[local_i].terminal_score.mean()
            } else if !raw_vec.is_empty() {
                raw_vec.iter().sum::<f64>() / raw_vec.len() as f64
            } else {
                f64::NEG_INFINITY
            };
            candidate_means[orig_idx] = mean;
            if !raw_vec.is_empty() {
                candidate_ce[orig_idx] = apex::certainty_equivalent(&raw_vec, apex_cfg);
            }
            raw_scores_by_action[orig_idx] = raw_vec;
            ranked.push((orig_idx, mean));
        }

        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let keep = config.search.coarse_keep.clamp(2, ranked.len());
        let mut survivors: Vec<usize> = ranked.into_iter().take(keep).map(|(idx, _)| idx).collect();
        if !survivors.contains(&policy_argmax) {
            if let Some(last) = survivors.last_mut() {
                *last = policy_argmax;
            } else {
                survivors.push(policy_argmax);
            }
        }
        survivors.sort_unstable();
        fine_indices = survivors;
    }

    let coarse_survivors = fine_indices.len();
    let fine_actions: Vec<Action> = fine_indices.iter().map(|&i| actions[i]).collect();

    // 阶段 2：引擎 FlatSearch (SearchScheme::Race) 精筛，按 SearchMode 分发 Mean / APEX / D-ARC
    let fine_cfg = make_engine_search_config(SearchScheme::Race, max_n, true);
    let fine_searcher = FlatSearch::<UafGame>::new(fine_cfg)
        .with_rollout_trainer(trainer.clone())
        .with_parallel(true)
        .with_probe(Arc::clone(&probe));

    let (
        fine_out_best_local,
        fine_action_results,
        fine_terminal_results,
        fine_ordered_rollouts,
        darc_lambda,
        darc_gate_blocked,
    ) = match mode {
        SearchMode::Darc => {
            let primed = fine_searcher.sample_race_first(
                &root,
                fine_actions.len(),
                &mut search_rng,
                |g, local_i, rseed| {
                    let s = rollout_once(g, fine_actions[local_i], rseed, trainer)?;
                    Ok(RolloutOutcome {
                        score: s,
                        terminal: UafTerminal { terminal_score: s },
                    })
                },
            )?;
            let first = primed.first_round();
            let leader_local = first.leader_idx;
            let best_first_mean = if first.terminal_results[leader_local].terminal_score.count() > 0
            {
                first.terminal_results[leader_local].terminal_score.mean()
            } else {
                first.action_results[leader_local].mean()
            };
            let hand_local = fine_indices
                .iter()
                .position(|&orig| orig == policy_argmax)
                .unwrap_or(leader_local);
            let hand_first_mean = if first.terminal_results[hand_local].terminal_score.count() > 0 {
                first.terminal_results[hand_local].terminal_score.mean()
            } else {
                best_first_mean
            };
            let first_stdev = if first.terminal_results[leader_local].terminal_score.count() > 1 {
                first.terminal_results[leader_local].terminal_score.stdev()
            } else {
                1500.0
            };
            let (z_luck, sigma_rem) = freeze_darc_luck(
                luck_tracker,
                root.turn(),
                DecisionSurface::Train,
                hand_first_mean,
                best_first_mean,
                first_stdev,
            );
            let risk_cfg = config.search.darc.to_risk_config();
            let gate = build_uaf_risk_gate(&root, risk_cfg.min_turn);
            let risk_ctx = RiskContext {
                z_luck,
                sigma_rem,
                gate,
            };
            let finish = primed.finish(Some((&risk_cfg, risk_ctx)))?;
            let lam = finish.risk_pick.map_or(0.0, |p| p.lambda);
            (
                finish.output.best_action_idx,
                finish.output.action_results,
                finish.output.terminal_results,
                finish.output.ordered_rollouts,
                Some(lam),
                !gate.is_safe(),
            )
        }
        SearchMode::Mean | SearchMode::Apex => {
            let fine_out = fine_searcher.search_with_terminal(
                &root,
                &fine_actions,
                &mut search_rng,
                |g, a, rseed| {
                    let s = rollout_once(g, *a, rseed, trainer)?;
                    let score = match mode {
                        SearchMode::Apex => apex::utility(s, apex_cfg),
                        SearchMode::Mean | SearchMode::Darc => s,
                    };
                    Ok(RolloutOutcome {
                        score,
                        terminal: UafTerminal { terminal_score: s },
                    })
                },
            )?;
            (
                fine_out.best_action_idx,
                fine_out.action_results,
                fine_out.terminal_results,
                fine_out.ordered_rollouts,
                None,
                false,
            )
        }
    };

    // 将精筛结果映回全候选空间（按原始分口径还原 OrderedRollouts 与 CRN 配对标准误）
    let mut full_ordered_raw: Vec<Vec<Option<f64>>> = vec![Vec::new(); num_actions];
    let fine_root_seed = fine_ordered_rollouts.as_ref().map_or(seed, |o| o.root_seed);

    for (local_i, &orig_idx) in fine_indices.iter().enumerate() {
        let n = fine_action_results[local_i].count() as usize;
        candidate_n[orig_idx] = n;
        let ordered_raw: Vec<Option<f64>> = fine_ordered_rollouts
            .as_ref()
            .and_then(|o| o.per_candidate.get(local_i))
            .map(|slots| {
                slots
                    .iter()
                    .map(|opt| {
                        opt.map(|u| score_from_engine(u, mode, apex_cfg))
                            .filter(|s| s.is_finite())
                    })
                    .collect()
            })
            .unwrap_or_default();
        let raw_vec: Vec<f64> = ordered_raw.iter().filter_map(|&v| v).collect();
        if fine_terminal_results[local_i].terminal_score.count() > 0 {
            candidate_means[orig_idx] = fine_terminal_results[local_i].terminal_score.mean();
        } else if !raw_vec.is_empty() {
            candidate_means[orig_idx] = raw_vec.iter().sum::<f64>() / raw_vec.len() as f64;
        }
        if !raw_vec.is_empty() {
            candidate_ce[orig_idx] = apex::certainty_equivalent(&raw_vec, apex_cfg);
        }
        raw_scores_by_action[orig_idx] = raw_vec;
        full_ordered_raw[orig_idx] = ordered_raw;
    }

    let best_idx = fine_indices
        .get(fine_out_best_local)
        .copied()
        .ok_or_else(|| anyhow!("精筛中选下标越界"))?;

    // 通过引擎 `race_paired_diff` 计算各候选相对 `best_idx` 的 CRN 配对标准误（终局分尺度）
    let mut paired_se = vec![None; num_actions];
    let best_ordered = &full_ordered_raw[best_idx];
    for &orig_idx in &fine_indices {
        if orig_idx == best_idx {
            continue;
        }
        let (cnt, _diff, se) = race_paired_diff(&full_ordered_raw[orig_idx], best_ordered);
        if cnt >= 2 && se.is_finite() {
            paired_se[orig_idx] = Some(se);
        }
    }

    // 中选动作统计量（优先取 UafTerminal 原始标准差，避免 APEX utility clamp 截断）
    let best_scores = &raw_scores_by_action[best_idx];
    let best_stdev = if fine_terminal_results[fine_out_best_local]
        .terminal_score
        .count()
        > 1
    {
        fine_terminal_results[fine_out_best_local]
            .terminal_score
            .stdev()
    } else if best_scores.len() > 1 {
        let m = candidate_means[best_idx];
        let var = best_scores.iter().map(|&x| (x - m) * (x - m)).sum::<f64>()
            / (best_scores.len() - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    let best_ess = apex::kish_ess(best_scores, apex_cfg);
    let best_ess_ratio = apex::ess_ratio(best_scores, apex_cfg);
    let ess_warning = mode == SearchMode::Apex
        && !best_scores.is_empty()
        && best_ess_ratio < apex_cfg.min_ess_ratio;

    // 汇总引擎探针健康度
    let health = probe.lock().map_or_else(
        |_| RolloutHealth::default(),
        |entries| {
            let mut h = RolloutHealth::default();
            for p in entries.iter() {
                h.planned += p.total_planned();
                h.succeeded += p.total_succeeded();
                h.failed += p.total_failed();
            }
            h
        },
    );
    let total_rollouts = health.succeeded;

    // 可选：独立单动作无偏重评（消除多候选 winner's curse / selection bias）
    let (chosen_unbiased_score, chosen_unbiased_mean) = if config.search.unbiased_eval_n > 0 {
        let eval_cfg =
            make_engine_search_config(SearchScheme::Ucb, config.search.unbiased_eval_n, true);
        let eval_searcher = FlatSearch::<UafGame>::new(eval_cfg)
            .with_rollout_trainer(trainer.clone())
            .with_parallel(true);
        let mut eval_rng = StdRng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15);
        let eval_out = eval_searcher.search_with(
            &root,
            &[actions[best_idx]],
            &mut eval_rng,
            |g, a, rseed| rollout_once(g, *a, rseed, trainer),
        )?;
        let eval_raw: Vec<f64> = eval_out
            .ordered_rollouts
            .as_ref()
            .and_then(|o| o.per_candidate.first())
            .map(|slots| {
                slots
                    .iter()
                    .copied()
                    .flatten()
                    .filter(|s| s.is_finite())
                    .collect()
            })
            .unwrap_or_default();
        if eval_raw.is_empty() {
            (None, None)
        } else {
            let mean = eval_raw.iter().sum::<f64>() / eval_raw.len() as f64;
            let obj = match mode {
                SearchMode::Apex => apex::certainty_equivalent(&eval_raw, apex_cfg),
                SearchMode::Mean | SearchMode::Darc => mean,
            };
            (Some(obj), Some(mean))
        }
    } else {
        (None, None)
    };

    Ok(SearchOutput {
        search_mode: mode,
        best_action: actions[best_idx],
        best_idx,
        policy_argmax,
        actions,
        candidate_n,
        candidate_means,
        candidate_ce,
        paired_se,
        coarse_filtered,
        coarse_survivors,
        fine_indices,
        total_rollouts,
        best_stdev,
        best_ess,
        best_ess_ratio,
        ess_warning,
        darc_lambda,
        darc_gate_blocked,
        health,
        ordered_rollouts: Some(OrderedRollouts {
            root_seed: fine_root_seed,
            per_candidate: full_ordered_raw,
        }),
        chosen_unbiased_score,
        chosen_unbiased_mean,
    })
}

/// 对多选项玩家事件（`player_select && event.choices.len() > 1`）执行 `FlatSearch`（支持 `Mean / APEX / D-ARC`）
pub fn search_event_choice_with_trainer(
    game: &UafGame,
    event: &EventData,
    person_override: Option<usize>,
    config: &UafConfig,
    trainer: &UafTrainer,
    luck_tracker: Option<&LuckTracker>,
    seed: u64,
) -> Result<EventSearchOutput> {
    let choices = &event.choices;
    let mode = config.search.mode;
    let hand_idx = crate::value::select_best_event_choice(game, choices, config);
    let n_choices = choices.len();
    if n_choices <= 1 || config.search.search_n == 0 || !config.search.event {
        return Ok(EventSearchOutput {
            search_mode: mode,
            best_idx: hand_idx,
            hand_idx,
            candidate_n: vec![0; n_choices],
            candidate_means: vec![0.0; n_choices],
            candidate_ce: vec![0.0; n_choices],
            best_stdev: 0.0,
            total_rollouts: 0,
            darc_lambda: (mode == SearchMode::Darc).then_some(0.0),
            darc_gate_blocked: false,
            health: RolloutHealth::default(),
        });
    }

    let mut root = game.clone();
    root.set_rule_master(seed);
    let apex_cfg = &config.search.apex;
    let probe: Arc<Mutex<Vec<SearchProbe>>> = Arc::new(Mutex::new(Vec::new()));
    let mut search_rng = StdRng::seed_from_u64(seed ^ 0xE7E7_1234_5678_9ABC);

    let search_cfg = make_engine_search_config(SearchScheme::Race, config.search.search_n, true);
    let searcher = FlatSearch::<UafGame>::new(search_cfg)
        .with_rollout_trainer(trainer.clone())
        .with_parallel(true)
        .with_probe(Arc::clone(&probe));

    let (
        best_idx,
        action_results,
        terminal_results,
        ordered_rollouts,
        darc_lambda,
        darc_gate_blocked,
    ) = match mode {
        SearchMode::Darc => {
            let primed = searcher.sample_race_first(
                &root,
                n_choices,
                &mut search_rng,
                |g, idx, rseed| {
                    let s = rollout_event_once(g, event, person_override, idx, rseed, trainer)?;
                    Ok(RolloutOutcome {
                        score: s,
                        terminal: UafTerminal { terminal_score: s },
                    })
                },
            )?;
            let first = primed.first_round();
            let leader = first.leader_idx;
            let best_first_mean = if first.terminal_results[leader].terminal_score.count() > 0 {
                first.terminal_results[leader].terminal_score.mean()
            } else {
                first.action_results[leader].mean()
            };
            let hand_first_mean = if first.terminal_results[hand_idx].terminal_score.count() > 0 {
                first.terminal_results[hand_idx].terminal_score.mean()
            } else {
                best_first_mean
            };
            let first_stdev = if first.terminal_results[leader].terminal_score.count() > 1 {
                first.terminal_results[leader].terminal_score.stdev()
            } else {
                1500.0
            };
            let (z_luck, sigma_rem) = freeze_darc_luck(
                luck_tracker,
                root.turn(),
                DecisionSurface::Event,
                hand_first_mean,
                best_first_mean,
                first_stdev,
            );
            let risk_cfg = config.search.darc.to_risk_config();
            let gate = build_uaf_risk_gate(&root, risk_cfg.min_turn);
            let risk_ctx = RiskContext {
                z_luck,
                sigma_rem,
                gate,
            };
            let finish = primed.finish(Some((&risk_cfg, risk_ctx)))?;
            let lam = finish.risk_pick.map_or(0.0, |p| p.lambda);
            (
                finish.output.best_action_idx,
                finish.output.action_results,
                finish.output.terminal_results,
                finish.output.ordered_rollouts,
                Some(lam),
                !gate.is_safe(),
            )
        }
        SearchMode::Mean | SearchMode::Apex => {
            let out = searcher.search_indices_with_terminal(
                &root,
                n_choices,
                &mut search_rng,
                |g, idx, rseed| {
                    let s = rollout_event_once(g, event, person_override, idx, rseed, trainer)?;
                    let score = match mode {
                        SearchMode::Apex => apex::utility(s, apex_cfg),
                        SearchMode::Mean | SearchMode::Darc => s,
                    };
                    Ok(RolloutOutcome {
                        score,
                        terminal: UafTerminal { terminal_score: s },
                    })
                },
            )?;
            (
                out.best_action_idx,
                out.action_results,
                out.terminal_results,
                out.ordered_rollouts,
                None,
                false,
            )
        }
    };

    let mut candidate_n = vec![0usize; n_choices];
    let mut candidate_means = vec![f64::NEG_INFINITY; n_choices];
    let mut candidate_ce = vec![f64::NEG_INFINITY; n_choices];
    for i in 0..n_choices {
        candidate_n[i] = action_results[i].count() as usize;
        let raw_vec: Vec<f64> = ordered_rollouts
            .as_ref()
            .and_then(|o| o.per_candidate.get(i))
            .map(|slots| {
                slots
                    .iter()
                    .filter_map(|opt| opt.map(|u| score_from_engine(u, mode, apex_cfg)))
                    .filter(|s| s.is_finite())
                    .collect()
            })
            .unwrap_or_default();
        if terminal_results[i].terminal_score.count() > 0 {
            candidate_means[i] = terminal_results[i].terminal_score.mean();
        } else if !raw_vec.is_empty() {
            candidate_means[i] = raw_vec.iter().sum::<f64>() / raw_vec.len() as f64;
        }
        if !raw_vec.is_empty() {
            candidate_ce[i] = apex::certainty_equivalent(&raw_vec, apex_cfg);
        }
    }

    let best_stdev = if terminal_results[best_idx].terminal_score.count() > 1 {
        terminal_results[best_idx].terminal_score.stdev()
    } else {
        0.0
    };
    let health = probe.lock().map_or_else(
        |_| RolloutHealth::default(),
        |entries| {
            let mut h = RolloutHealth::default();
            for p in entries.iter() {
                h.planned += p.total_planned();
                h.succeeded += p.total_succeeded();
                h.failed += p.total_failed();
            }
            h
        },
    );
    let total_rollouts = health.succeeded;

    Ok(EventSearchOutput {
        search_mode: mode,
        best_idx,
        hand_idx,
        candidate_n,
        candidate_means,
        candidate_ce,
        best_stdev,
        total_rollouts,
        darc_lambda,
        darc_gate_blocked,
        health,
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
    let uaf_cfg = trainer.config_with_search_n(config.search_n);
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
    use umasim::luck::P90Config;

    use super::*;
    use crate::heads::distilled_head::{
        DISTILLED_CAND_DIM, DISTILLED_GROUPS, DISTILLED_HIDDEN_DIM, DISTILLED_STATE_DIM,
        DISTILLED_VERSION, DistilledPolicy,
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
                row.iter()
                    .map(|v| format!("{v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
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
    fn race_apex_and_darc_modes_return_aligned_stats() -> Result<()> {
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

        for mode in [SearchMode::Mean, SearchMode::Apex, SearchMode::Darc] {
            let mut uaf_cfg = UafConfig::default();
            uaf_cfg.search.mode = mode;
            uaf_cfg.search.search_n = 16;
            uaf_cfg.search.coarse_threshold = 4;
            uaf_cfg.search.coarse_n = 4;
            uaf_cfg.search.coarse_keep = 4;
            uaf_cfg.search.unbiased_eval_n = 4;

            let tracker = LuckTracker::new(P90Config::default(), crate::MAX_TURN + 1)?;
            let trainer = UafTrainer::new(uaf_cfg.clone());
            let out =
                search_root_with_trainer_and_luck(&game, &uaf_cfg, &trainer, Some(&tracker), 7)?;
            assert_eq!(out.search_mode, mode);
            assert_eq!(out.candidate_n.len(), out.actions.len());
            assert_eq!(out.candidate_ce.len(), out.actions.len());
            assert_eq!(out.paired_se.len(), out.actions.len());
            assert!(out.best_idx < out.actions.len());
            assert!(out.fine_indices.contains(&out.best_idx));
            assert!(out.total_rollouts > 0);
            assert!(out.health.is_clean());
            assert!(out.chosen_unbiased_score.is_some());
            if mode == SearchMode::Darc {
                assert!(out.darc_lambda.is_some());
                assert!(out.darc_gate_blocked, "turn=0 应触发 early_turn 门控");
                assert_eq!(out.darc_lambda, Some(0.0));
            }
        }
        Ok(())
    }

    #[test]
    fn uaf_risk_gate_blocks_near_competition_deficit() -> Result<()> {
        let Some(dir) = testing::static_data_dir() else {
            return Ok(());
        };
        umaai_core::Data::init(&dir)?;
        let cfg = Config::load_from_data_root(&dir, None)?;
        let data = Arc::new(UafData::load(testing::data_dir())?);
        let mut game = build_game(&cfg, data)?;
        // 第 1 届运动会 turn = 23，胜线 10 级
        game.base.turn = 20; // turns_left = 3 <= 4
        game.uaf.training_level = [[10; 5]; 3];
        assert!(
            !build_uaf_risk_gate(&game, 12).scenario_blocked,
            "全达胜线时不应触发运动会门控"
        );
        game.uaf.training_level[2][4] = 9;
        assert!(
            build_uaf_risk_gate(&game, 12).scenario_blocked,
            "存在单项未达胜线且距运动会 <= 4 回合应触发门控"
        );
        game.base.turn = 18; // turns_left = 5 > 4
        assert!(
            !build_uaf_risk_gate(&game, 12).scenario_blocked,
            "距运动会 > 4 回合不应触发门控"
        );
        Ok(())
    }

    #[test]
    fn search_event_choice_evaluates_newyear_event() -> Result<()> {
        let Some(dir) = testing::static_data_dir() else {
            return Ok(());
        };
        umaai_core::Data::init(&dir)?;
        let cfg = Config::load_from_data_root(&dir, None)?;
        let data = Arc::new(UafData::load(testing::data_dir())?);
        let mut game = build_game(&cfg, data)?;
        game.set_rule_master(11);
        game.base.turn = 24;
        game.stage = Stage::Begin;
        let ev = crate::game::event::lookup_player_select_event(4009)
            .ok_or_else(|| anyhow!("应能查到经典年新年事件 4009"))?;

        let mut uaf_cfg = UafConfig::default();
        uaf_cfg.search.mode = SearchMode::Mean;
        uaf_cfg.search.search_n = 8;
        uaf_cfg.search.event = true;
        let trainer = UafTrainer::new(uaf_cfg.clone());
        let out = search_event_choice_with_trainer(&game, ev, None, &uaf_cfg, &trainer, None, 99)?;
        assert!(out.best_idx < ev.choices.len());
        assert!(out.total_rollouts > 0);
        assert!(out.health.is_clean());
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
        let dist_trainer =
            UafTrainer::with_distilled(uaf_cfg.clone(), Some(dummy_nonzero_distilled()));
        assert!(dist_trainer.has_distilled());

        let base_out = search_root_with_trainer(&game, &uaf_cfg, &base_trainer, 7)?;
        let dist_out = search_root_with_trainer(&game, &uaf_cfg, &dist_trainer, 7)?;
        assert_ne!(
            base_out.candidate_ce, dist_out.candidate_ce,
            "蒸馏残差头应对搜索输出生效"
        );
        Ok(())
    }
}
