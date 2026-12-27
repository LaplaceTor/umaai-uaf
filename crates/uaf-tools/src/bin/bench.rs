//! UAF 批量跑分基线工具（`cargo run -p uaf-tools --release --bin bench -- --games 200 --search-n 0`）

use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use uaf_core::config::SearchMode;
use uaf_core::heads::distilled_head::DistilledPolicy;
use uaf_core::{UafConfig, UafData};
use uaf_sim::bench::run_batch_with_distilled;
use umaai::Config;
use umaai_core::Data;

const DATA_ROOT: &str = "data";

fn main() -> Result<()> {
    let mut games: usize = 64;
    let mut search_n: usize = 0;
    let mut seed: u64 = 20261223;
    let mut mode: Option<SearchMode> = None;
    let mut no_event_search = false;
    let mut temp: Option<f64> = None;
    let mut ref_score: Option<f64> = None;
    let mut coarse_threshold: Option<usize> = None;
    let mut coarse_prefilter: Option<usize> = None;
    let mut coarse_n: Option<usize> = None;
    let mut coarse_keep: Option<usize> = None;
    let mut no_distilled = false;
    let mut policy_path: Option<std::path::PathBuf> = None;
    let mut decks_spec: Option<String> = None;
    let mut uma_override: Option<u32> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--games" => {
                games = args
                    .next()
                    .ok_or_else(|| anyhow!("--games 需要正整数"))?
                    .parse()
                    .context("--games 必须为 usize")?;
            }
            "--search-n" => {
                search_n = args
                    .next()
                    .ok_or_else(|| anyhow!("--search-n 需要整数"))?
                    .parse()
                    .context("--search-n 必须为 usize")?;
            }
            "--seed" => {
                seed = args
                    .next()
                    .ok_or_else(|| anyhow!("--seed 需要整数"))?
                    .parse()
                    .context("--seed 必须为 u64")?;
            }
            "--mode" => {
                mode = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--mode 需要 mean / apex / darc"))?
                        .parse()
                        .context("--mode 解析失败")?,
                );
            }
            "--no-event-search" => {
                no_event_search = true;
            }
            "--temp" => {
                temp = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--temp 需要浮点数"))?
                        .parse()
                        .context("--temp 必须为 f64")?,
                );
            }
            "--ref-score" => {
                ref_score = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--ref-score 需要浮点数"))?
                        .parse()
                        .context("--ref-score 必须为 f64")?,
                );
            }
            "--coarse-threshold" => {
                coarse_threshold = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--coarse-threshold 需要整数"))?
                        .parse()
                        .context("--coarse-threshold 必须为 usize")?,
                );
            }
            "--coarse-prefilter" => {
                coarse_prefilter = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--coarse-prefilter 需要整数"))?
                        .parse()
                        .context("--coarse-prefilter 必须为 usize")?,
                );
            }
            "--coarse-n" => {
                coarse_n = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--coarse-n 需要整数"))?
                        .parse()
                        .context("--coarse-n 必须为 usize")?,
                );
            }
            "--coarse-keep" => {
                coarse_keep = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--coarse-keep 需要整数"))?
                        .parse()
                        .context("--coarse-keep 必须为 usize")?,
                );
            }
            "--no-distilled" => {
                no_distilled = true;
            }
            "--policy" => {
                policy_path = Some(std::path::PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow!("--policy 需要权重文件路径"))?,
                ));
            }
            "--decks" => {
                decks_spec = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--decks 需要预设列表或 all"))?,
                );
            }
            "--uma" => {
                uma_override = Some(
                    args.next()
                        .ok_or_else(|| anyhow!("--uma 需要马娘 ID"))?
                        .parse()
                        .context("--uma 必须为 u32")?,
                );
            }
            other => return Err(anyhow!("未知参数: {other}")),
        }
    }

    Data::init(DATA_ROOT)?;
    let mut cfg = Config::load_with_overlay_file(DATA_ROOT, ".")?;
    if let Some(uma_id) = uma_override {
        cfg.sim.uma = uma_id;
    }
    let data = Arc::new(UafData::load(DATA_ROOT)?);
    let mut uaf_cfg = UafConfig::load_with_overlay_file(DATA_ROOT, ".")?;
    uaf_cfg.search.search_n = search_n;
    if let Some(m) = mode {
        uaf_cfg.search.mode = m;
    }
    if no_event_search {
        uaf_cfg.search.event = false;
    }
    if no_distilled {
        uaf_cfg.trainer.use_distilled = false;
    }
    if let Some(t) = temp {
        uaf_cfg.search.apex.temperature = t;
    }
    if let Some(r) = ref_score {
        uaf_cfg.search.apex.ref_score = r;
    }
    if let Some(v) = coarse_threshold {
        uaf_cfg.search.coarse_threshold = v;
    }
    if let Some(v) = coarse_prefilter {
        uaf_cfg.search.coarse_prefilter = v;
    }
    if let Some(v) = coarse_n {
        uaf_cfg.search.coarse_n = v;
    }
    if let Some(v) = coarse_keep {
        uaf_cfg.search.coarse_keep = v;
    }

    let distilled = if let Some(ref path) = policy_path {
        Some(DistilledPolicy::load_file(path)?)
    } else if uaf_cfg.trainer.use_distilled {
        DistilledPolicy::load_for_mode(DATA_ROOT, uaf_cfg.search.mode)?
    } else {
        None
    };
    eprintln!(
        "[bench] mode={} event_search={} distilled_active={}",
        uaf_cfg.search.mode,
        uaf_cfg.search.event,
        distilled.is_some()
    );

    if let Some(spec) = decks_spec {
        let presets = uaf_tools::parse_deck_presets(&spec)?;
        let mut rows = Vec::with_capacity(presets.len());
        for preset in presets {
            let mut deck_cfg = cfg.clone();
            deck_cfg.sim.cards = preset.cards.to_vec();
            let (summary, _) = run_batch_with_distilled(
                &deck_cfg,
                data.clone(),
                &uaf_cfg,
                distilled.clone(),
                games,
                seed,
            )?;
            eprintln!(
                "[bench:{}] games={} mean={:.1} pt={:.1} hint={:.1} stdev={:.1} p50={:.1} p90={:.1} p95={:.1} max={:.1} apex_ce={:.1} ess={:.1} ({:.1}%) all_win={:.2}% avg_lv={:.1}",
                preset.name,
                summary.games,
                summary.mean,
                summary.pt_mean,
                summary.hint_mean,
                summary.stdev,
                summary.p50,
                summary.p90,
                summary.p95,
                summary.max,
                summary.apex_ce,
                summary.apex_ess,
                summary.apex_ess_ratio * 100.0,
                summary.all_win_rate * 100.0,
                summary.avg_total_level,
            );
            rows.push(serde_json::json!({
                "deck": preset.name,
                "cards": preset.cards,
                "summary": summary.rounded_for_display(),
            }));
        }
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        let (summary, _) = run_batch_with_distilled(&cfg, data, &uaf_cfg, distilled, games, seed)?;
        eprintln!(
            "[bench] games={} mean={:.1} pt={:.1} hint={:.1} stdev={:.1} p50={:.1} p90={:.1} p95={:.1} max={:.1} apex_ce={:.1} ess={:.1} ({:.1}%) all_win={:.2}% avg_lv={:.1}",
            summary.games,
            summary.mean,
            summary.pt_mean,
            summary.hint_mean,
            summary.stdev,
            summary.p50,
            summary.p90,
            summary.p95,
            summary.max,
            summary.apex_ce,
            summary.apex_ess,
            summary.apex_ess_ratio * 100.0,
            summary.all_win_rate * 100.0,
            summary.avg_total_level,
        );
        println!(
            "{}",
            serde_json::to_string_pretty(&summary.rounded_for_display())?
        );
    }
    Ok(())
}
