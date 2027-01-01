# Phase 2.13　残機減少ペナルティと第2面の追跡

[事前登録](../research/phase213/protocol.md) ・ [固定設定](../research/phase213/config.json)

## 起動手順

プロジェクト直下で既存のCPU用 `.venv`、ALE、ROMを使用する。新規研究用の最初の1回に限り、旧資産が揃った作業コピーで次の順に実行する。過去の学習は不要。最初に全試験を完了させ、同時実行を避ける。

```bat
.venv\Scripts\python.exe -m phase213.preflight
.venv\Scripts\python.exe -m phase213 bench
.venv\Scripts\python.exe -m phase213.regression
train_phase213.bat
```

- `train_phase213.bat` は新規6ランと全評価、集計、監査を順番に実行する。既存結果があれば初回実行を拒否する。モニターは初回開始時だけ別プロセスで自動起動する。
- `open_monitor.bat` は進捗の再表示用。モニターを閉じても処理は続く。上段は学習70%と評価・監査30%に配分した全工程の概算。学習手数は実測。残り時間は処理中の速度と、未開始部分の予算秒数から推定する。
- `outputs\phase213\pause` を作ると安全停止する。空きRAM 256 MiB未満、空きディスク2 GiB未満、コミット余裕640 MiB未満または4 GiB未満が120秒続いたときも停止する。資源回復と停止記録を確認し、手動停止時はpauseを取り除いて `resume_phase213.bat` を実行する。最新の完全保存から継続し、完了済みの学習は省略する。評価途中の再開では評価を最初から行い保存値を照合する。
- `evaluate_phase213.bat` は保存済み評価の再計算と検算用。`.venv\Scripts\python.exe -m phase213 audit` は最終復元・ハッシュ監査用。ローカルの完全保存と全行動列、旧資産台帳も使用する。
- `replay_phase213.bat` は正式評価の最高得点、`watch_network_phase213.bat` は追跡評価で最も進んだ試合を開く。どちらもリプレイJSONを指定できる。観戦には保存モデルnpzと `--seed` も使用可能。

## 観戦

```bat
watch_network_phase213.bat research\phase213\replays\matched_R0.json
watch_network_phase213.bat research\phase213\replays\matched_R2-25.json
watch_network_phase213.bat research\phase213\replays\matched_R2-50.json
```

スペースで一時停止、左右で1フレーム、Dで次の判断、1〜6で速度、Eで端表示、Tで学習曲線、Hで操作一覧。F1〜F3で残り6・3・1体、F4で最初の被弾候補、F5で第2面開始、F6〜F8で第2面の残り6・3・1体、F9で最後の撃破、F10で終了1秒前、F11で最初の残機減少。`[` は最後の被弾候補、`]` は最後の残機減少。該当しないキーは無効。減点は判断確定時に集計。学習中の探索試合は重みを代用せず、映像と指示列を再生する。

## 記録の再集計

[完了報告](../research/phase213/README.md) ・ [リプレイ索引](../research/phase213/representatives.json)

主処理終了後、`.venv\Scripts\python.exe -m phase213.supplement` で未完の学習試合を含む検算と最深例の単フレーム表を作成する。`.venv\Scripts\python.exe -m phase213.publish` で主比較図と各面の区間を再集計する。前者には実験開始時のローカルログが必要。`watch_network_phase213.bat --frame 6316` は最深例の67体撃破を一時停止で表示する。


公開前の照合は `.venv\Scripts\python.exe -m phase213.check_results` で行う。正式評価、独立評価、S+、追跡で採用した全試合のseedと順序を検証し、ローカルのリプレイと旧資産台帳も照合する。回帰テストや他の長時間処理と同時には実行しない。
