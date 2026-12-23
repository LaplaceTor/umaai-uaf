//! 搜索驱动训练员（`SearchTrainer`）：整局跑分与在线决策共用 `RACE + APEX`

use anyhow::Result;
use rand::RngCore;
use rand::rngs::StdRng;
use umaai_core::gamedata::EventChoice;
use umasim::game::Trainer;

use crate::UafConfig;
use crate::game::{Action, UafGame};
use crate::search::search_root;
use crate::trainer::UafTrainer;

/// 由 `RACE + APEX` 驱动的训练员（`search_n == 0` 时自动回退启发式 `UafTrainer`）
#[derive(Debug, Clone)]
pub struct SearchTrainer {
    config: UafConfig,
    heuristic: UafTrainer,
}

impl SearchTrainer {
    /// 用 UAF 总配置构造搜索训练员
    pub fn new(config: UafConfig) -> Self {
        let heuristic = UafTrainer::new(config.clone());
        Self { config, heuristic }
    }

    /// 只读访问配置
    #[must_use]
    pub fn config(&self) -> &UafConfig {
        &self.config
    }
}

impl Trainer<UafGame> for SearchTrainer {
    fn select_action(&self, game: &UafGame, actions: &[Action], rng: &mut StdRng) -> Result<usize> {
        if self.config.search.search_n == 0 || actions.len() <= 1 {
            return self.heuristic.select_action(game, actions, rng);
        }
        let seed = rng.next_u64();
        let out = search_root(game, &self.config, seed)?;
        Ok(out.best_idx)
    }

    fn select_choice(&self, _game: &UafGame, _choices: &[Vec<EventChoice>], _rng: &mut StdRng) -> Result<usize> {
        Ok(0)
    }
}
