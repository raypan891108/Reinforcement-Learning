# Reinforcement-Learning：Q-Learning 走迷宮

用 **Q-Learning** 讓代理人（agent）在 10×10 的迷宮中，從左上角學會走到終點。

## 環境設定

- 迷宮：`0` 是空地、`1` 是障礙物、`2` 是終點
- 動作：上、下、左、右
- 獎勵：
  - 走進障礙物：`-1`
  - 移動到新位置：`0`
  - 撞牆、停在原地：`-0.1`

## 演算法參數

| 參數 | 預設值 | 說明 |
|---|---|---|
| `learning_rate` | 0.1 | 每次更新 Q 值時新資訊的影響程度 |
| `discount_factor` | 0.9 | 對未來獎勵的重視程度 |
| `exploration_prob` | 0.1 | ε-greedy 隨機探索的機率 |
| `num_episodes` | 2000 | 訓練回合數 |

## 執行

```bash
pip install -r requirements.txt
python Maze.py
```

執行時會印出每次找到更短、且沒有碰到障礙物的路徑，結束後畫出三張圖：

1. 各回合的平均獎勵
2. Q 值熱度圖（狀態 × 動作）
3. 最後 100 回合的平均獎勵

最後也會印出最佳、最差、平均獎勵和完整的 Q 值表。
