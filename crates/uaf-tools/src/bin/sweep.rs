//! UAF 搜索超参 / 启发式价值权重网格扫描与分卡组坐标标定工具
//!
//! 用法：
//! - 扫 APEX 温度与粗筛保留数：`cargo run -p uaf-tools --release --bin sweep -- --mode apex --games 32 --search-n 128`
//! - 扫单点权重预设：`cargo run -p uaf-tools --release --bin sweep -- --mode weights --games 128 --search-n 0 --no-distilled`
//! - 4 卡组独立手写权重坐标标定：`cargo run -p uaf-tools --release --bin sweep -- --mode deck_weights --decks all --games 256 --seed 20261227 --no-distilled`

use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use uaf_core::config::{SearchMode, ValueWeightsConfig};
use uaf_core::heads::distilled_head::DistilledPolicy;
use uaf_core::{UafConfig, UafData};
use uaf_sim::bench::run_batch_with_distilled;
use umaai::Config;
use umaai_core::Data;

const DATA_ROOT: &str = "data";

/// 坐标标定目标函数：主追均分与 P90 均衡（`0.65 * mean + 0.35 * p90`），防止过度牺牲任一侧
#[inline]
fn deck_weight_objective(mean: f64, p90: f64) -> f64 {
    0.65 * mean + 0.35 * p90
}

fn read_weight(w: &ValueWeightsConfig, idx: usize) -> f64 {
    match idx {
        0 => w.status_scale,
        1 => w.pt_scale,
        2 => w.level_scale,
        3 => w.competition_urgency_scale,
        4 => w.buff_tier_scale,
        5 => w.social_scale,
        6 => w.hint_scale,
        7 => w.vital_cost_scale,
        8 => w.fail_penalty_scale,
        9 => w.xiangtan_cost_scale,
        _ => w.ryoka_outgoing_scale,
    }
}

fn write_weight(w: &mut ValueWeightsConfig, idx: usize, val: f64) {
    match idx {
        0 => w.status_scale = val,
        1 => w.pt_scale = val,
        2 => w.level_scale = val,
        3 => w.competition_urgency_scale = val,
        4 => w.buff_tier_scale = val,
        5 => w.social_scale = val,
        6 => w.hint_scale = val,
        7 => w.vital_cost_scale = val,
        8 => w.fail_penalty_scale = val,
        9 => w.xiangtan_cost_scale = val,
        _ => w.ryoka_outgoing_scale = val,
    }
}

fn calibrate_deck_weights(
    deck_name: &str,
    deck_cfg: &Config,
    data: Arc<UafData>,
    base_uaf_cfg: &UafConfig,
    games: usize,
    seed: u64,
) -> Result<(
    ValueWeightsConfig,
    uaf_sim::bench::BenchSummary,
    uaf_sim::bench::BenchSummary,
)> {
    // (名称, 字段下标, 候选网格)
    let axes: &[(&str, usize, &[f64])] = &[
        ("status_scale", 0, &[0.32, 0.45, 0.60, 0.80, 1.00]),
        ("pt_scale", 1, &[0.45, 0.65, 0.85, 1.05, 1.25]),
        ("vital_cost_scale", 7, &[0.65, 0.85, 1.05, 1.25]),
        ("xiangtan_cost_scale", 9, &[0.55, 0.80, 1.10, 1.40, 1.70]),
        ("fail_penalty_scale", 8, &[0.80, 1.10, 1.40, 1.70, 2.00]),
        ("level_scale", 2, &[0.60, 0.80, 1.00, 1.25]),
        ("competition_urgency_scale", 3, &[0.35, 0.55, 0.75, 1.00]),
        ("buff_tier_scale", 4, &[0.25, 0.45, 0.65, 0.90]),
        ("ryoka_outgoing_scale", 10, &[0.20, 0.45, 0.70, 1.00]),
        ("social_scale", 5, &[0.75, 0.95, 1.15, 1.35]),
        ("hint_scale", 6, &[0.70, 1.00, 1.30, 1.60]),
    ];

    let mut eval_cfg = base_uaf_cfg.clone();
    eval_cfg.search.search_n = 0;
    eval_cfg.trainer.use_distilled = false;
    eval_cfg.decks.clear(); // 标定直接操作 eval_cfg.value

    let (init_summary, _) =
        run_batch_with_distilled(deck_cfg, data.clone(), &eval_cfg, None, games, seed)?;
    let mut best_w = eval_cfg.value.clone();
    let mut best_summary = init_summary.clone();
    let mut best_obj = deck_weight_objective(best_summary.mean, best_summary.p90);

    eprintln!(
        "[sweep:{deck_name}] init mean={:.1} p90={:.1} obj={:.1} all_win={:.1}%",
        best_summary.mean,
        best_summary.p90,
        best_obj,
        best_summary.all_win_rate * 100.0
    );

    // 两轮坐标上升（第 1 轮粗格，第 2 轮在当前最优点周围细化 ±15%）
    for pass in 0..2 {
        let mut improved_any = false;
        for &(axis_name, idx, grid) in axes {
            let cur_val = read_weight(&best_w, idx);
            let candidates: Vec<f64> = if pass == 0 {
                grid.to_vec()
            } else {
                vec![
                    (cur_val * 0.85 * 100.0).round() / 100.0,
                    cur_val,
                    (cur_val * 1.15 * 100.0).round() / 100.0,
                ]
            };
            let mut local_best_val = cur_val;
            for &cand in &candidates {
                if (cand - cur_val).abs() < 1e-6 {
                    continue;
                }
                let mut trial_cfg = eval_cfg.clone();
                trial_cfg.value = best_w.clone();
                write_weight(&mut trial_cfg.value, idx, cand);
                let (sum, _) = run_batch_with_distilled(
                    deck_cfg,
                    data.clone(),
                    &trial_cfg,
                    None,
                    games,
                    seed,
                )?;
                let obj = deck_weight_objective(sum.mean, sum.p90);
                if obj > best_obj + 5.0 {
                    best_obj = obj;
                    best_summary = sum;
                    local_best_val = cand;
                    improved_any = true;
                }
            }
            if (local_best_val - cur_val).abs() >= 1e-6 {
                write_weight(&mut best_w, idx, local_best_val);
                eprintln!(
                    "[sweep:{deck_name}] pass={pass} {axis_name}: {cur_val:.2} -> {local_best_val:.2} | mean={:.1} p90={:.1} all_win={:.1}%",
                    best_summary.mean,
                    best_summary.p90,
                    best_summary.all_win_rate * 100.0
                );
            }
        }
        if !improved_any {
            break;
        }
    }

    Ok((best_w, init_summary, best_summary))
}

fn main() -> Result<()> {
    let mut mode = String::from("apex");
    let mut games: usize = 32;
    let mut search_n: Option<usize> = None;
    let mut seed: u64 = 20261223;
    let mut no_distilled = false;
    let mut decks_spec: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => {
                mode = args
                    .next()
                    .ok_or_else(|| anyhow!("--mode 需要 apex / weights / deck_weights"))?;
            }
            "--games" => {
                games = args
                    .next()
                    .ok_or_else(|| anyhow!("--games 需要正整数"))?
                    .parse()
                    .context("--games 必须为 usize")?;
            }
            "--search-n" => {
                search_n = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--search-n 需要整数"))?
                        .parse()
                        .context("--search-n 必须为 usize")?,
                );
            }
            "--seed" => {
                seed = args
                    .next()
                    .ok_or_else(|| anyhow!("--seed 需要整数"))?
                    .parse()
                    .context("--seed 必须为 u64")?;
            }
            "--no-distilled" => {
                no_distilled = true;
            }
            "--decks" => {
                decks_spec = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--decks 需要预设列表或 all"))?,
                );
            }
            other => return Err(anyhow!("未知参数: {other}")),
        }
    }

    Data::init(DATA_ROOT)?;
    let cfg = Config::load_with_overlay_file(DATA_ROOT, ".")?;
    let data = Arc::new(UafData::load(DATA_ROOT)?);
    let mut base_uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".")?;
    if no_distilled {
        base_uaf_cfg.trainer.use_distilled = false;
    }
    let distilled = if base_uaf_cfg.trainer.use_distilled {
        DistilledPolicy::load_for_mode(DATA_ROOT, base_uaf_cfg.search.mode)?
    } else {
        None
    };

    let mut rows = Vec::new();
    match mode.as_str() {
        "apex" => {
            let eff_search_n = search_n.unwrap_or(128);
            let temps = [None, Some(2000.0), Some(2500.0), Some(3000.0), Some(3500.0)];
            let keeps = [10usize, 14usize];
            for &t_opt in &temps {
                for &keep in &keeps {
                    let mut uaf_cfg = base_uaf_cfg.clone();
                    uaf_cfg.search.search_n = eff_search_n;
                    uaf_cfg.search.coarse_keep = keep;
                    match t_opt {
                        Some(t) => {
                            uaf_cfg.search.mode = SearchMode::Apex;
                            uaf_cfg.search.apex.temperature = t;
                        }
                        None => {
                            uaf_cfg.search.mode = SearchMode::Mean;
                        }
                    }
                    let (summary, _) = run_batch_with_distilled(
                        &cfg,
                        data.clone(),
                        &uaf_cfg,
                        distilled.clone(),
                        games,
                        seed,
                    )?;
                    let ess_warning = uaf_cfg.search.mode == SearchMode::Apex
                        && summary.apex_ess_ratio < uaf_cfg.search.apex.min_ess_ratio;
                    rows.push(serde_json::json!({
                        "mode": "apex",
                        "distilled_active": distilled.is_some(),
                        "search_mode": uaf_cfg.search.mode.to_string(),
                        "temperature": t_opt,
                        "coarse_keep": keep,
                        "ess_warning": ess_warning,
                        "summary": summary.rounded_for_display(),
                    }));
                }
            }
        }
        "weights" => {
            let eff_search_n = search_n.unwrap_or(0);
            type Mutator = (&'static str, Box<dyn Fn(&mut UafConfig)>);
            let presets: Vec<Mutator> = vec![
                ("baseline_concave", Box::new(|_| {})),
                (
                    "skill_eval_linear",
                    Box::new(|c| {
                        c.skill_eval.enabled = false;
                    }),
                ),
                (
                    "level_scale_1.25",
                    Box::new(|c| {
                        c.value.level_scale = 1.25;
                    }),
                ),
                (
                    "competition_urgency_1.3",
                    Box::new(|c| {
                        c.value.competition_urgency_scale = 1.3;
                    }),
                ),
                (
                    "pt_scale_0.8",
                    Box::new(|c| {
                        c.value.pt_scale = 0.8;
                    }),
                ),
                (
                    "pt_scale_1.2",
                    Box::new(|c| {
                        c.value.pt_scale = 1.2;
                    }),
                ),
                (
                    "xiangtan_cost_0.75",
                    Box::new(|c| {
                        c.value.xiangtan_cost_scale = 0.75;
                    }),
                ),
                (
                    "vital_cost_1.2",
                    Box::new(|c| {
                        c.value.vital_cost_scale = 1.2;
                    }),
                ),
            ];
            for (name, apply) in presets {
                let mut uaf_cfg = base_uaf_cfg.clone();
                uaf_cfg.search.search_n = eff_search_n;
                apply(&mut uaf_cfg);
                let (summary, _) = run_batch_with_distilled(
                    &cfg,
                    data.clone(),
                    &uaf_cfg,
                    distilled.clone(),
                    games,
                    seed,
                )?;
                rows.push(serde_json::json!({
                    "mode": "weights",
                    "preset": name,
                    "distilled_active": distilled.is_some(),
                    "summary": summary.rounded_for_display(),
                }));
            }
        }
        "deck_weights" => {
            let spec = decks_spec.as_deref().unwrap_or("all");
            let presets = uaf_tools::parse_deck_presets(spec)?;
            for preset in presets {
                let mut deck_cfg = cfg.clone();
                deck_cfg.sim.cards = preset.cards.to_vec();
                let (best_w, init_sum, best_sum) = calibrate_deck_weights(
                    preset.name,
                    &deck_cfg,
                    data.clone(),
                    &base_uaf_cfg,
                    games,
                    seed,
                )?;
                rows.push(serde_json::json!({
                    "mode": "deck_weights",
                    "deck": preset.name,
                    "cards": preset.cards,
                    "init": init_sum.rounded_for_display(),
                    "best": best_sum.rounded_for_display(),
                    "weights": {
                        "status_scale": best_w.status_scale,
                        "pt_scale": best_w.pt_scale,
                        "level_scale": best_w.level_scale,
                        "competition_urgency_scale": best_w.competition_urgency_scale,
                        "buff_tier_scale": best_w.buff_tier_scale,
                        "social_scale": best_w.social_scale,
                        "hint_scale": best_w.hint_scale,
                        "vital_cost_scale": best_w.vital_cost_scale,
                        "fail_penalty_scale": best_w.fail_penalty_scale,
                        "xiangtan_cost_scale": best_w.xiangtan_cost_scale,
                        "ryoka_outgoing_scale": best_w.ryoka_outgoing_scale,
                    },
                }));
            }
        }
        other => {
            return Err(anyhow!(
                "未知 --mode: {other}（可选 apex / weights / deck_weights）"
            ));
        }
    }

    println!("{}", serde_json::to_string_pretty(&rows)?);
    Ok(())
}
