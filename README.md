# SpaceInvaders-AI

Atari 2600 版 Space Invaders の既存 ALE 環境を使い、ゲームの得点と連続面突破を比較する実験プロジェクトです。Phase 2.14終了時点で累計正式学習は2億4,000万手です。ROM、動画、仮想環境は Git に含めません。

## Phase 2.14　RAMと敵配置入力の比較

敵の横位置を加えたO4-Xで初めて第2面を突破しました。追跡した208試合のうち1試合で、72体撃破・1,460点です。第3面の編隊が現れたのはゲームオーバーと同じフレームでした。検証Bestの平均性能は従来のO1が首位、500万手のFinalではO4-Xが首位です。

**[実験結果と仮説判定](research/phase214/README.md)** ｜ [事前計画](research/phase214/protocol.md) ｜ [比較図](research/phase214/comparison.svg) ｜ [第2面の突破画面](research/phase214/clear2.png) ｜ [観戦と再現](phase214/README.md)

`watch_network_phase214.bat --frame 7994` で第2面の最後の敵を倒した場面を開きます。P で敵配置と学習曲線を切り替えます。

## Phase 2.13　残機減少ペナルティと第2面の追跡

均等抽出のDueling Double DQNに残機減少時の25点・50点減点を適用し、各1,500万手学習しました。検証BestのS+第1面突破は生得点のみのR0が70/3,000、25点が41/3,000、50点が13/3,000でした。突破したBest・Finalの全212例を同じゲームseedで追跡し、第2面の残り5体まで到達しました。

**[研究報告](research/phase213/README.md)** ｜ [対照差と区間](research/phase213/contrasts.csv) ｜ [第2面の追跡](research/phase213/follow.csv) ｜ [観戦と再現方法](phase213/README.md)

`watch_network_phase213.bat --frame 6316` で[67体目の撃破](research/phase213/wave2.png)を表示します。`[` は最後の被弾候補、`]` は最後の残機減少へのジャンプです。

## Phase 2.12　終盤在庫に応じた適応型層化再生

終盤経験の在庫比率を2倍または4倍にして抽出する方式を各1,500万手学習しました。最大再利用は固定20%方式の3,658回から、適応型2倍で37回、4倍で59回まで減りました。検証Bestの独立耐久平均とS+第1面突破率は均等抽出が最高で、490.55点、83/3,000試合でした。

**[研究記録](research/phase212/README.md)** ｜ [S+比較図](research/phase212/comparison.svg) ｜ [画面端の行動](research/phase212/edge.md) ｜ [8方式の総括表](research/phase212/history.md) ｜ [起動方法](phase212/README.md)

`watch_network_phase212.bat` で観戦を開始。Eで端の注意表示を切り替えます。[新規モデルの66体撃破](research/phase212/replays/independent_kills.json) はF6で第2面残り6体へジャンプできます。

## Phase 2.11　終盤経験の層化再生

残り6体以下の経験を10%または20%優先確保する方式を各1,500万手学習しました。追加評価S+では、500万手の20%方式が30体到達後の突破率を3.26%から10.06%に引き上げました。一方で30体に届く頻度が減り、独立耐久の平均点は下がりました。検証Bestの第1面突破率は均等抽出が最も高く、57/3,000試合でした。

**[研究記録](research/phase211/README.md)** ｜ [比較グラフ](research/phase211/comparison.svg) ｜ [1,000seed評価](research/phase211/plus.md) ｜ [残敵数別の結果](research/phase211/endgame.md) ｜ [70体撃破の観戦画面](research/phase211/watch70.png) ｜ [起動と操作](phase211/README.md)

`watch_network_phase211.bat` で前回の70体撃破試合を開きます。F6〜F8は第2面の残り6・3・1体、F9は最後の撃破、F10はゲームオーバー1秒前です。Hで操作一覧を表示します。

## Phase 2.10　優先度指数αと終盤攻略

2026年12月30日 02:04:32 JST に累計1億手に到達しました。Dueling Double DQNでα=0.2と0.4を各1,500万手追加学習しました。独立耐久で500万手平均が最も高かったのはα=0.6の402.00点、検証Best平均が最も高かったのは均等抽出の497.92点です。

**[研究記録](research/phase210/README.md)** ｜ [全測定表](research/phase210/details.md) ｜ [比較グラフ](research/phase210/comparison.svg) ｜ [観戦画面](research/phase210/P3_perfect.png) ｜ [起動と操作](phase210/README.md)

`watch_network_phase210.bat` で観戦を開始。F1〜F5で残敵6体・3体・1体、初回被弾候補、第2面突入へジャンプします。

## Phase 2.9 の結果とネットワーク観戦

Dueling Double DQNに優先度付き経験再生（PER）を導入し、3本を各500万手学習しました。今回の独立耐久評価では均等抽出とPERの順に、Finalが394.02点と394.75点、検証Bestが483.17点と458.82点でした。PERでは30体撃破まで進む試合が増え、そこから第1面を突破した割合は下がりました。

**[研究記録](research/phase29/README.md)** ｜ [比較グラフ](research/phase29/comparison.svg) ｜ [抽出の推移](research/phase29/sampling.svg) ｜ [観戦画面](research/phase29/watch29_formal_highest.png) ｜ [起動と操作](phase29/README.md)

`watch_network_phase29.bat` で正式最高950点を観戦できます。Hで操作一覧、Rでリプレイ、Mでモデルを選びます。`open_monitor.bat` は別ウィンドウで進捗を表示します。

## Phase 2.8 の結果

Dueling Double DQNを3本、各500万手学習しました。新規独立耐久評価で500万手時点の3本平均は通常DDQNが329.50点、Duelingが390.50点でした。検証Bestでは378.07点と476.57点です。Duelingは得点を改善しましたが、検証BestからFinalへの低下は大きくなりました。

**[研究記録と実行方法](research/phase28/README.md)** ｜ [得点比較](research/phase28/comparison.svg) ｜ [学習曲線](research/phase28/learning.svg) ｜ [価値の分解](research/phase28/decomposition.svg) ｜ [Vの分布](research/phase28/distribution.svg) ｜ [進捗GUI](research/phase28/monitor.png)

`replay_phase28.bat` で正式最高1,030点、`replay_phase28.bat research\phase28\replays\train_highest.json` で学習中の1,615点・61体撃破を再生できます。

## Phase 2.7 の結果

Phase 2.6のLR1を完全チェックポイントから再開し、3本とも100万手の重みと全行動の一致を確認して500万手まで延長しました。追加学習は計1,200万手です。新規独立耐久の平均は100万手で333.15点、500万手で327.75点、検証Bestで367.18点でした。撃破効率は毎分24.69体から28.89体に上がり、生存時間は49.03秒から44.07秒に短縮しました。

**[研究記録と実行方法](research/phase27/README.md)** ｜ [学習曲線](research/phase27/learning.svg) ｜ [独立耐久](research/phase27/independentL.svg) ｜ [勾配と更新量](research/phase27/updates.svg) ｜ [進捗GUI](research/phase27/monitor.png) ｜ [代表リプレイ](research/phase27/replays/)

`replay_phase27.bat` で正式最高1,005点、`replay_phase27.bat research\phase27\replays\most_kills.json` で学習中の63体撃破を再生できます。

## Phase 2.6 の結果

RAM履歴4観測と3-stepのDouble DQNで学習率を比較し、600万手を追加学習しました。100万手時点の独立耐久平均は固定0.0001で275.38点、固定0.00005で337.63点、後半Cosine Decayで262.48点でした。検証で選んだBestの独立耐久平均は順に347.90点、348.30点、345.33点です。

**[研究記録と実行方法](research/phase26/README.md)** ｜ [得点比較](research/phase26/scores.svg) ｜ [学習曲線](research/phase26/learning.svg) ｜ [終盤の安定性](research/phase26/stability.svg) ｜ [更新量](research/phase26/updates.svg) ｜ [行動の変化](research/phase26/s3.svg) ｜ [進捗GUI](research/phase26/cosine.png)

`replay_phase26.bat` で新規6ランの正式最高970点を再生できます。`replay_phase26.bat research\phase26\replays\independent_highest.json` で独立評価の1,195点・58体撃破を再生できます。

## Phase 2.5 の結果

現在のRAMまたは直近4観測と、1-stepまたは3-stepのDouble DQNを組み合わせ、900万手を追加学習しました。100万手モデルの独立耐久平均は、現在のRAMのみの1-stepが310.73点、3-stepが292.52点、4観測の1-stepが258.98点、3-stepが278.20点でした。4観測と3-stepの併用は検証曲線面積が最大で、終盤の得点低下も最大でした。

**[研究記録と実行方法](research/phase25/README.md)** ｜ [4条件の得点と撃破数](research/phase25/scores.svg) ｜ [学習曲線](research/phase25/learning.svg) ｜ [交互作用](research/phase25/effects.svg) ｜ [残敵数別命中率](research/phase25/accuracy.svg) ｜ [進捗GUI](research/phase25/stacked.png)

`replay_phase25.bat` で正式最高1,210点・50体撃破の試合を再生できます。比較用の12本は [同一seedのリプレイ](research/phase25/paired/) に保存しています。

## Phase 2.4 の結果

Double DQNで割引率だけを変え、600万手を追加学習しました。100万手モデルの独立耐久評価はγ=0.990で305.97点、0.970で277.73点、0.995で258.00点でした。γ=0.995は学習曲線面積が最大でしたが、最終得点ではγ=0.990が正式・独立の両評価で首位でした。

**[研究記録と再生方法](research/phase24/README.md)** ｜ [正式・独立評価](research/phase24/scores.svg) ｜ [学習曲線](research/phase24/learning.svg) ｜ [命中率](research/phase24/accuracy.svg) ｜ [報酬減衰](research/phase24/discount.svg) ｜ [進捗GUI](research/phase24/monitor.png)

`replay_phase24.bat` で正式最高1,075点、`replay_phase24.bat research\phase24\replays\formal_most_kills.json` で正式最多42体の試合を再生します。

## Phase 2.3 の結果

Double DQN・RAM直接入力・生得点報酬で3種類の損失を比較しました。100万手モデルの耐久平均はSmooth L1のβ=1で313.00点、β=16で162.06点、MSEで283.22点でした。独立評価でも同じ順位で、β=1の再実験はPhase 2.0の39モデルの重みと全評価行動列を再現しました。

**[研究記録と実行方法](research/phase23/README.md)** ｜ [正式・独立評価](research/phase23/scores.svg) ｜ [学習曲線](research/phase23/learning.svg) ｜ [価値推定](research/phase23/values.svg) ｜ [共通状態の比較](research/phase23/values.csv) ｜ [進捗GUI](research/phase23/monitor.png)

`replay_phase23.bat` で正式最高点895点、`replay_phase23.bat research\phase23\replays\formal_most_kills.json` で42体撃破の試合を再生します。

## Phase 2.2 の結果

Double DQN・RAM直接入力で報酬を比較しました。100万手モデルの耐久平均は、得点差そのままのR0が313.00点、符号に変換するR1が248.61点、16で割るR3が245.61点です。未使用seedでの耐久平均は順に276.11点、274.56点、260.39点で、R0とR1の差は小さくなりました。

**[研究記録と再現方法](research/phase22/README.md)** ｜ [正式・独立評価](research/phase22/scores.svg) ｜ [学習曲線](research/phase22/learning.svg) ｜ [撃破数](research/phase22/reach.svg) ｜ [学習中のTD誤差](research/phase22/td.svg) ｜ [Qと割引収益](research/phase22/values.svg)

`replay_phase22.bat` で追加学習モデルの正式最高点945点、`replay_phase22.bat research\phase22\replays\formal_most_kills.json` で1面突破を再生します。`open_monitor.bat` は学習、評価、事後分析の進捗を表示します。

## Phase 2.1 の結果

100万手モデルの耐久平均は、DQNでO1の292.22点からO2の189.56点、Double DQNで313.00点から265.78点に低下しました。O2で唯一の正式1面突破は、検証平均で選んだDQNの50万手モデルでした。

**[Phase 2.1 研究記録・実行手順](research/phase21/README.md)** ｜ [学習曲線](research/phase21/learning.svg) ｜ [撃破数別の到達率](research/phase21/reach.svg) ｜ [敗因の集計](research/phase21/loss_summary.csv) ｜ [学習GUI](research/phase21/monitor.png)

セットアップ後、`replay_phase21.bat` で正式最高点の1,075点を再生します。1面突破は `replay_phase21.bat research\phase21\replays\formal_most_kills.json` で確認できます。`open_monitor.bat` で学習・評価の進捗を表示します。

## Phase 2.0 の結果

100万手モデルの耐久平均は DQN 292.22点、Double DQN 313.00点です。3学習seedで各30試合を評価し、第1面突破は両方式とも90試合中1試合でした。

**[Phase 2.0 研究記録・起動方法](research/phase20/README.md)** ｜ [学習曲線](research/phase20/learning.svg) ｜ [行動の変化](research/phase20/actions.svg) ｜ [全モデル比較](research/phase20/models.csv) ｜ [進捗画面](research/phase20/monitor.png)

セットアップ後に `replay_phase20.bat` で探索ありの学習中の最高点（1,095点）を再生します。`open_monitor.bat` は学習を開始せず進捗だけを表示します。新しい実験には保存済みデータと別の出力先を指定します。

## Phase 0〜1 の記録

**[研究記録と実測表](research/README.md)** ｜ [650試合の明細](research/evaluation/games.csv) ｜ [性能測定](research/performance/performance.csv) ｜ [模倣学習の旧記録](PROTOTYPE.md) ｜ [GAの旧記録](LEGACY.md)

## まず再生する

Windows 11 x64 の PowerShell でプロジェクト直下から実行します。

```powershell
.\setup.bat
.\replay.bat
.\replay.bat research\best.json
```

1本目は3面突破・1,890点の代表試合、2本目は今回の最高点5,810点・8面突破の試合です。Esc で閉じます。画面なしで照合するには末尾に `--headless` を付けます。

`setup.bat` は `py -3.12` があれば利用し、なければ NuGet の Python 3.12.10 x64 を SHA-256 照合後に `.tools/bootstrap` に展開します。依存は `.venv` のみに導入します。初回はネット接続が必要です。ローカル版 Python を使う場合は `.tools/bootstrap/tools` を残してください。GPU は観戦・評価には不要です。

| コマンド | 動作 |
|---|---|
| `.\play.bat` | B4、seed 5100021 で新たに推論。既定は最大15,000手の耐久 |
| `.\play.bat --model B3 --seed 2000126 --goal 1 --headless` | GA で1面クリアまで推論し、新しいリプレイを保存 |
| `.\evaluate.bat --workers 6` | B0〜B4 の S・L、計650試合と全リプレイ、集計 CSV / JSON / SVG を作成 |
| `.\benchmark.bat` | O1、A2、R0 の環境単体を1・2・4・8・16並列で測定 |
| `.\setup.bat torch` | 任意の CPU 版 PyTorch 2.8.0 を追加。展開に数GB必要 |
| `.\benchmark.bat --train --seconds 6` | 環境単体と小規模 NN の更新込みを各条件6秒ずつ測定。重みは保存しない |
| `.\replay.bat research\best.json --record outputs\best.mp4 --height 1080 --seconds 10` | 冒頭10秒を無音の60fpsで出力。720、1080、2160に対応。秒数省略で全編 |
| `.\.venv\Scripts\python.exe -m unittest -v` | 既存・追加テストを実行 |

既存の `start.bat`（3面デモ）、`random.bat`（ランダムseed）、`endurance.bat`（無制限）、`record.bat`（ダッシュボード付き720p60）も使えます。旧画面では Space で一時停止、Esc で終了します。`benchmark.py` は旧64seed比較で、`benchmark.bat` は新しい速度測定です。

新規の試行は `outputs/` 配下に日時別で保存します。`--out` は play では新しい JSON ファイル名、evaluate と benchmark では未使用のディレクトリ名を指定します。動画は新規パスを指定してください。`research/` は今回の固定記録です。

## Gymnasium の利用例

```python
from phase1.env import Invaders
from phase1.settings import Config
from phase1.episodes import Trace

env = Invaders(Config.load())  # GUI は render_mode="human"
try:
    obs, info = env.reset(seed=10_000_000)
    env.action_space.seed(42)
    trace = Trace(env, "random-example")
    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        trace.add(env, action)
        if terminated or truncated:
            break
    trace.save(env, "outputs/example.json")
finally:
    env.close()
```

並列実行は `from phase1.env import vector` と `env = vector(4, Config.load())` を使い、Windows では `if __name__ == "__main__":` 内で起動します。`env.reset(seed=[10000000,10000001,10000002,10000003])` のように個別指定できます。終了した環境は同じ step 内で自動リセットされ、直前の情報は `final_info` と `final_obs` に入ります。学習時は時間切れのブートストラップにリセット後の観測を混ぜないでください。

### 入出力と終了条件

`config/default.json` を複製し `play.bat --config ファイル名` または `Config.load(パス)` で読み込みます。公式比較と性能測定は条件を固定しています。

- O1 は RAM 128バイトを255で割った float32。照準・回避補助はありません。
- O2 は自機・敵集団・弾・防御壁・残機・面の264要素。[フィールド順と実測根拠](research/README.md#ramの測定) を参照してください。
- O3 は連続2フレームの画素別最大値をグレースケール化し、84×84 に縮小した直近4判断分の uint8。初期は同じ画像を4枚使います。観測と info に RAM 値を渡さず、終了時だけ reason を返します。B3・B4 は RAM 専用なので O3 と併用できません。
- A1 の順序は停止射撃・左射撃・右射撃、ALE コードは `[1,12,11]`。A2 は停止・射撃・左・右・左射撃・右射撃、`[0,1,4,3,12,11]`。環境に渡すのは0始まりの添字です。
- R0 は素点差分、R1 は符号へのクリップ、R2 は素点差分から1機失うごとに `life_penalty`（初期値50）を減算。ゲーム得点は常に加工前です。
- 60fps、4フレームごとに1判断、sticky 0.25。`goal=0` は面数制限なし。`game_over` と `stage_goal` は terminated、`time_limit` は truncated。残機減少と面突破は通常続行し、`life_lost`、`stage_clear`、次面の敵が現れた `stage_entered` を区別します。
- 通常の RAM 実行は ALE の skip=4、画像・表示・録画は skip=1 を4回実行。リプレイはモデルなしでも保存済みの指示列を再生でき、全手の得点・残機・撃破数・到達面と終端を検査します。

## 固定記録を検証する

```powershell
Expand-Archive research\evaluation\replays.zip -DestinationPath outputs\audit
Copy-Item research\evaluation\games.json,research\evaluation\summary.json outputs\audit
.\.venv\Scripts\python.exe -m phase1.verify outputs\audit
.\replay.bat outputs\audit\replays\L-B4-31000011.json --headless
.\.venv\Scripts\python.exe -m phase1.probe
```

新規の評価結果は `python -m phase1.verify outputs\評価フォルダー名` で直接確認できます。上記の展開先は未使用の場所にしてください。旧モデルと試行記録は `flight/`、`trial/`、`results/`、`training/` に保存しています。旧説明書の Windows 未検証という記載は移行前のものです。
