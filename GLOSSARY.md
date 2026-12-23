# 领域术语表（GLOSSARY）

| 术语 | 代码/英文标识 | 含义 |
|---|---|---|
| UAF 剧本 | `uaf` / `scenarioId = 7` | 「U.A.F. Ready GO! ～アスリートのキラメキ～」 |
| 三色训练 | `Color` (`Blue=0`, `Red=1`, `Yellow=2`) | 蓝（Sphere）/ 红（Heat）/ 黄（Active）三类竞技颜色 |
| 训练等级 | `training_level[3][5]` | 三色 × 五项训练的竞技等级（1–100） |
| 相谈 | `Xiangtan` (`None` / `Single(from, to)` / `All(to)`) | 变换当回合训练颜色的剧本操作，单色消耗 1 次、全转消耗 2 次 |
| 运动会 | `Tournament`（5 届） | 半年一届的 UAF 竞技赛，按三色 × 五项等级判定胜负 |
| 全胜 | `all_win` / `!have_lose` | 截至当前所有届运动会全部项目取胜（触发终局/训练额外加成） |
| 凉花 | `Ryoka`（SSR / R / 非卡人头） | 剧本友人「都留岐凉花」，提供 5 段出行与回复/事件加成 |
| 同色连击 | `link_count` | 当回合与所选训练同色的训练位数量（1–5） |
| APEX | `search.apex` | 指数效用确定性等价搜索目标（ADR-0013 范式） |
| 动作残差蒸馏头 | `DistilledPolicy` | 纯栈 `f32` MLP，输出 `clamp(±1500)` 叠加在手写基线分之上 |
