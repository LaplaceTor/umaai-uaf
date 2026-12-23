//! UAF 动作枚举（53 动作：`10 相谈 × 5 训练 + 休息 / 出行 / 比赛`）与结算入口

use std::fmt::Display;

use anyhow::{Result, bail};
use rand::Rng;
use umasim::game::ActionEnum;

use super::UafGame;
use super::xiangtan::Xiangtan;

/// UAF 动作空间总大小（`10 * 5 + 3 = 53`）
pub const MAX_ACTION_TYPE: usize = 53;

/// 训练名称（用于展示）
const TRAIN_NAMES: [&str; 5] = ["速", "耐", "力", "根", "智"];

/// UAF 剧本动作
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    /// 训练（可附带相谈）
    Train {
        /// 训练下标（0..5：速/耐/力/根/智）
        train: u8,
        /// 相谈类型（0..10）
        xiangtan: Xiangtan,
    },
    /// 休息（编码 50）
    Rest,
    /// 出行（编码 51）
    Outgoing,
    /// 自选比赛（编码 52）
    Race,
}

impl Action {
    /// 转为固定 0..53 整数编码（与旧仓 `Action::toInt` 对齐）
    #[must_use]
    pub const fn to_index(self) -> usize {
        match self {
            Self::Train { train, xiangtan } => (xiangtan.as_u8() as usize) * 5 + (train as usize),
            Self::Rest => 50,
            Self::Outgoing => 51,
            Self::Race => 52,
        }
    }

    /// 从 0..53 整数编码解码动作
    pub fn from_index(idx: usize) -> Result<Self> {
        match idx {
            0..=49 => Ok(Self::Train {
                train: (idx % 5) as u8,
                xiangtan: Xiangtan::from_u8((idx / 5) as u8)?,
            }),
            50 => Ok(Self::Rest),
            51 => Ok(Self::Outgoing),
            52 => Ok(Self::Race),
            _ => bail!("UAF 动作编码越界: {idx}（应为 0..53）"),
        }
    }
}

impl Display for Action {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Train { train, xiangtan } => {
                let name = TRAIN_NAMES.get(usize::from(train)).copied().unwrap_or("?");
                if xiangtan == Xiangtan::None {
                    write!(f, "{name}")
                } else {
                    write!(f, "{name} 相谈:{xiangtan}")
                }
            }
            Self::Rest => write!(f, "休息"),
            Self::Outgoing => write!(f, "出行"),
            Self::Race => write!(f, "比赛"),
        }
    }
}

impl ActionEnum for Action {
    type Game = UafGame;

    fn apply(&self, game: &mut Self::Game, rng: &mut impl Rng) -> Result<()> {
        match *self {
            Self::Train { train, xiangtan } => game.do_train(usize::from(train), xiangtan, rng),
            Self::Rest => game.do_rest(rng),
            Self::Outgoing => game.do_outgoing(rng),
            Self::Race => game.do_race(rng),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_index_roundtrip() -> Result<()> {
        for idx in 0..MAX_ACTION_TYPE {
            let act = Action::from_index(idx)?;
            assert_eq!(act.to_index(), idx);
        }
        assert!(Action::from_index(MAX_ACTION_TYPE).is_err());
        Ok(())
    }
}
