//! UAF 阶段机（内部强类型；对外只投影显式赋号的 `StageId`）

use umasim::game::StageId;

/// UAF 剧本阶段（S3 阶段按 S0 核对结果扩展运动会/事件阶段，只增不改编号）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stage {
    /// 回合开始（事件链与人头/颜色分布）
    #[default]
    Begin,
    /// 训练 / 相谈 / 休息 / 出行 / 比赛决策点
    Train,
    /// 回合末结算（含运动会与 buff 维护）
    End,
}

impl Stage {
    /// 下一个阶段（`None` = 本回合走完）
    pub(crate) fn next(self) -> Option<Self> {
        match self {
            Self::Begin => Some(Self::Train),
            Self::Train => Some(Self::End),
            Self::End => None,
        }
    }
}

impl From<Stage> for StageId {
    /// 显式赋号：只增不改，修改旧编号会导致旧种子失效
    fn from(stage: Stage) -> Self {
        Self::new(match stage {
            Stage::Begin => 0,
            Stage::Train => 1,
            Stage::End => 2,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_chain() {
        assert_eq!(Stage::Begin.next(), Some(Stage::Train));
        assert_eq!(Stage::Train.next(), Some(Stage::End));
        assert_eq!(Stage::End.next(), None);
    }

    #[test]
    fn stage_ids_are_stable() {
        assert_eq!(StageId::from(Stage::Begin), StageId::new(0));
        assert_eq!(StageId::from(Stage::Train), StageId::new(1));
        assert_eq!(StageId::from(Stage::End), StageId::new(2));
    }
}
