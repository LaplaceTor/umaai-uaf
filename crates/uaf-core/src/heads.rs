//! UAF 动作残差蒸馏头入口（单头纯栈 `DistilledPolicy`，无 `advice_head`）

pub mod distilled_head;

pub use distilled_head::{
    DISTILLED_APEX_FILE, DISTILLED_CAND_DIM, DISTILLED_GROUPS, DISTILLED_HIDDEN_DIM,
    DISTILLED_RESIDUAL_CLAMP, DISTILLED_STATE_DIM, DISTILLED_VERSION, DistilledPolicy,
    extract_cand_features, extract_state_features,
};
