//! UAF APEX 温度 / 粗筛超参网格扫描工具（`cargo run -p uaf-tools --release --bin sweep -- --games 32 --search-n 128`）

use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use uaf_core::heads::distilled_head::DistilledPolicy;
use uaf_core::{UafConfig, UafData};
use uaf_sim::bench::run_batch_with_distilled;
use umaai::Config;
use umaai_core::Data;

const DATA_ROOT: &str = "data";

fn main() -> Result<()> {
    let mut games: usize = 32;
    let mut search_n: usize = 128;
    let mut seed: u64 = 20261223;
    let mut no_distilled = false;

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
            "--no-distilled" => {
                no_distilled = true;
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
        DistilledPolicy::load_optional(DATA_ROOT)?
    } else {
        None
    };

    // 扫描 APEX 温度（含关闭 APEX 的纯均值基线）与粗筛保留数
    let temps = [None, Some(1500.0), Some(2500.0), Some(3500.0)];
    let keeps = [10usize, 14usize];
    let mut rows = Vec::new();

    for &t_opt in &temps {
        for &keep in &keeps {
            let mut uaf_cfg = base_uaf_cfg.clone();
            uaf_cfg.search.search_n = search_n;
            uaf_cfg.search.coarse_keep = keep;
            match t_opt {
                Some(t) => {
                    uaf_cfg.search.apex.enabled = true;
                    uaf_cfg.search.apex.temperature = t;
                }
                None => {
                    uaf_cfg.search.apex.enabled = false;
                }
            }
            let (summary, _) = run_batch_with_distilled(&cfg, data.clone(), &uaf_cfg, distilled.clone(), games, seed)?;
            rows.push(serde_json::json!({
                "distilled_active": distilled.is_some(),
                "apex_enabled": uaf_cfg.search.apex.enabled,
                "temperature": t_opt,
                "coarse_keep": keep,
                "summary": summary,
            }));
        }
    }

    println!("{}", serde_json::to_string_pretty(&rows)?);
    Ok(())
}
