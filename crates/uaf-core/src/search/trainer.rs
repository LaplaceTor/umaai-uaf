//! 搜索驱动训练员（`SearchTrainer`）：支持 `Mean / APEX / D-ARC` 三模式、局隔离 `LuckTracker` 与多选事件搜索

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use rand::RngCore;
use rand::rngs::StdRng;
use umaai_core::gamedata::{EventChoice, EventData};
use umasim::game::{Game, Trainer};
use umasim::luck::{DecisionInput, DecisionSurface, LuckTracker, P90Config};

use crate::UafConfig;
use crate::game::{Action, UafGame};
use crate::heads::distilled_head::DistilledPolicy;
use crate::search::{search_event_choice_with_trainer, search_root_with_trainer_and_luck};
use crate::trainer::UafTrainer;

/// 单局离线运气追踪态（随新开局或回合回退自动重置，不跨局污染）
#[derive(Debug)]
struct OfflineLuckState {
    tracker: LuckTracker,
    last_turn: Option<i32>,
}

impl OfflineLuckState {
    fn new() -> Self {
        let tracker =
            LuckTracker::new(P90Config::default(), crate::MAX_TURN + 1).unwrap_or_else(|_| {
                LuckTracker::new(P90Config::default(), 78)
                    .expect("默认 P90Config 与 78 回合必然合法")
            });
        Self {
            tracker,
            last_turn: None,
        }
    }

    fn sync_turn(&mut self, turn: i32) {
        if turn == 0 || self.last_turn.is_some_and(|prev| turn < prev) {
            self.tracker.reset();
        }
        self.last_turn = Some(turn);
    }

    fn snapshot_tracker(&mut self, turn: i32) -> LuckTracker {
        self.sync_turn(turn);
        self.tracker.clone()
    }

    fn commit(
        &mut self,
        turn: i32,
        surface: DecisionSurface,
        hand_mean: f64,
        best_mean: f64,
        actual_mean: f64,
        rollout_stdev: f64,
    ) {
        if !hand_mean.is_finite() || !best_mean.is_finite() || !actual_mean.is_finite() {
            return;
        }
        self.sync_turn(turn);
        let input = DecisionInput {
            turn,
            surface,
            hand_official_score: hand_mean,
            best_official_score: best_mean,
            rollout_stdev: rollout_stdev.max(1.0),
            career_failed_rate: 0.0,
            hard_quit_triggered: false,
        };
        let _ = self.tracker.step_selfplay(input, actual_mean);
    }
}

/// 由 `FlatSearch`（`Mean / APEX / D-ARC`）驱动的训练员（`search_n == 0` 时自动回退启发式 `UafTrainer`）
///
/// 并行多局跑分时应为每局调用 [`SearchTrainer::fresh_session`] 或独立构造实例，确保每局拥有独立 `LuckTracker`。
#[derive(Debug, Clone)]
pub struct SearchTrainer {
    config: UafConfig,
    rollout_trainer: UafTrainer,
    luck: Arc<Mutex<OfflineLuckState>>,
}

impl SearchTrainer {
    /// 用 UAF 总配置构造纯手写 Rollout 的搜索训练员
    pub fn new(config: UafConfig) -> Self {
        let rollout_trainer = UafTrainer::new(config.clone());
        Self {
            config,
            rollout_trainer,
            luck: Arc::new(Mutex::new(OfflineLuckState::new())),
        }
    }

    /// 用 UAF 总配置与可选蒸馏权重构造搜索训练员
    pub fn with_distilled(config: UafConfig, distilled: Option<Arc<DistilledPolicy>>) -> Self {
        let rollout_trainer = UafTrainer::with_distilled(config.clone(), distilled);
        Self {
            config,
            rollout_trainer,
            luck: Arc::new(Mutex::new(OfflineLuckState::new())),
        }
    }

    /// 按配置从数据目录自动加载 `distilled_apex.toml` 构造搜索训练员
    pub fn load_from_data_dir(config: UafConfig, data_dir: impl AsRef<Path>) -> Result<Self> {
        let rollout_trainer = UafTrainer::load_from_data_dir(config.clone(), data_dir)?;
        Ok(Self {
            config,
            rollout_trainer,
            luck: Arc::new(Mutex::new(OfflineLuckState::new())),
        })
    }

    /// 派生持有独立全新 `LuckTracker` 的同配置副本（供多线程并行跑分逐局隔离使用）
    #[must_use]
    pub fn fresh_session(&self) -> Self {
        Self {
            config: self.config.clone(),
            rollout_trainer: self.rollout_trainer.clone(),
            luck: Arc::new(Mutex::new(OfflineLuckState::new())),
        }
    }

    /// 只读访问配置
    #[must_use]
    pub fn config(&self) -> &UafConfig {
        &self.config
    }

    /// 内部 Rollout 策略是否已挂载蒸馏残差头
    #[must_use]
    pub fn has_distilled(&self) -> bool {
        self.rollout_trainer.has_distilled()
    }
}

impl Trainer<UafGame> for SearchTrainer {
    fn select_action(&self, game: &UafGame, actions: &[Action], rng: &mut StdRng) -> Result<usize> {
        if self.config.search.search_n == 0 || actions.len() <= 1 {
            return self.rollout_trainer.select_action(game, actions, rng);
        }
        let seed = rng.next_u64();
        let luck_snap = self
            .luck
            .lock()
            .ok()
            .map(|mut st| st.snapshot_tracker(game.turn()));
        let out = search_root_with_trainer_and_luck(
            game,
            &self.config,
            &self.rollout_trainer,
            luck_snap.as_ref(),
            seed,
        )?;
        let actual_mean = out
            .candidate_means
            .get(out.best_idx)
            .copied()
            .unwrap_or(f64::NAN);
        let best_mean = out
            .candidate_means
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        let hand_mean = out
            .candidate_means
            .get(out.policy_argmax)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(actual_mean);
        if let Ok(mut st) = self.luck.lock() {
            st.commit(
                game.turn(),
                DecisionSurface::Train,
                hand_mean,
                best_mean,
                actual_mean,
                out.best_stdev,
            );
        }
        Ok(out.best_idx)
    }

    fn select_choice(
        &self,
        game: &UafGame,
        choices: &[Vec<EventChoice>],
        _rng: &mut StdRng,
    ) -> Result<usize> {
        Ok(crate::value::select_best_event_choice(
            game,
            choices,
            &self.config,
        ))
    }

    fn select_event_choice(
        &self,
        game: &UafGame,
        event: &EventData,
        choices: &[Vec<EventChoice>],
        rng: &mut StdRng,
    ) -> Result<usize> {
        if !self.config.search.event
            || self.config.search.search_n == 0
            || !event.player_select
            || choices.len() <= 1
        {
            return self.select_choice(game, choices, rng);
        }
        let seed = rng.next_u64();
        let luck_snap = self
            .luck
            .lock()
            .ok()
            .map(|mut st| st.snapshot_tracker(game.turn()));
        let out = search_event_choice_with_trainer(
            game,
            event,
            None,
            &self.config,
            &self.rollout_trainer,
            luck_snap.as_ref(),
            seed,
        )?;
        let actual_mean = out
            .candidate_means
            .get(out.best_idx)
            .copied()
            .unwrap_or(f64::NAN);
        let best_mean = out
            .candidate_means
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        let hand_mean = out
            .candidate_means
            .get(out.hand_idx)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(actual_mean);
        if let Ok(mut st) = self.luck.lock() {
            st.commit(
                game.turn(),
                DecisionSurface::Event,
                hand_mean,
                best_mean,
                actual_mean,
                out.best_stdev,
            );
        }
        Ok(out.best_idx)
    }
}
