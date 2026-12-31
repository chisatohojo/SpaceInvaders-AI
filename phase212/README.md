# Phase 2.12　起動・再現手順

[研究記録](../research/phase212/README.md) ・ [6方式の比較](../research/phase212/details.md) ・ [端の行動](../research/phase212/edge.md) ・ [経験再生8方式](../research/phase212/history.md)

プロジェクト直下のWindows用バッチを使う。ゲームプレイには既存のALE環境とROMが必要。PyTorchの学習はCPUを使う。

|起動|用途|
|---|---|
|`watch_network_phase212.bat`|E4の長時間端滞在例をネットワーク付きで表示。リプレイJSON・モデルnpz指定も可能|
|`replay_phase212.bat`|新規2方式の正式評価最高点を再生。第1引数で記録を切り替える|
|`open_monitor.bat`|最新の進捗を別プロセスで表示。閉じても学習・評価は継続。重複起動を抑止|
|`train_phase212.bat`|初回専用。6ランの学習から全方式の評価・集計を実施。結果があれば開始しない|
|`resume_phase212.bat`|最後の完全保存から再開。完了ランはハッシュ確認後に省略。評価に入っていた場合は評価から再実行|
|`evaluate_phase212.bat`|全保存モデルの再評価、照合。数時間を要する。代表例の検算にはローカルの学習行動列も必要|

## 観戦

```bat
watch_network_phase212.bat research\phase212\replays\independent_kills.json
watch_network_phase212.bat research\phase212\replays\E3_last_failed.json
watch_network_phase212.bat research\phase212\replays\E4_cleared.json
watch_network_phase212.bat research\phase212\M1-E3-S3\3000000.npz --seed 52200037
watch_network_phase212.bat research\phase210\replays\matched_P1.json
```

**E** でX座標・左右端・外向き指示の経過時間と注意表示をまとめて切り替える。同じ端で外向きの指示が1秒続くと色が変わり、指示変更や移動、再出現時に解除する。画面上のXは表示フレームの位置、指示は判断直前の状態に基づく。表示処理は行動を変更しない。保存時の在庫率・抽出率は学習時の値。E0など未保存の項目は「―」。学習中の探索を伴う記録は判断ごとの重みがないため送信指示と映像を再生する。

Spaceで再生・停止、左右キーで1フレーム、Dで次の判断、1〜6で速度、A・B・Cでネットワーク密度、Nでネット単独、Tで曲線、Fで全画面。Rで記録、Mでモデル、Hで操作一覧。F1〜F3で第1面の残り6・3・1体、F4で初回被弾候補、F5で第2面開始、F6〜F8で第2面の残り6・3・1体、F9で最後の撃破、F10でゲームオーバー1秒前。未到達地点は無効。

`replays/matched_方式.json` はゲームseed 52300647、S3、500万手の同一条件。E3かE4が突破した試合で6方式の撃破数合計が最大の試合を事後選定。`方式_long_edge.json` は端に長時間滞在した例、`方式_last_failed.json` は残り1体での失敗、`方式_cleared.json` は突破例。詳細は [索引](../research/phase212/representatives.json)、[比較例](../research/phase212/matched.json)、[端滞在例](../research/phase212/edge_peaks.json) を参照。

## 初回実行の流れ

正式実験は完了済み。以下はPhase 2.11までの資産を保持する新しい作業コピーで再現する場合の記録。既存結果は上書きしない。

```bat
.venv\Scripts\python.exe -m phase212.preflight
.venv\Scripts\python.exe -m phase212.simulate
.venv\Scripts\python.exe -m phase212 bench
.venv\Scripts\python.exe -m unittest discover
train_phase212.bat
```

完全状態は2万手ごとと500万手終了時に `outputs\phase212\ラン名.pt` へ保存。学習時の全指示は `outputs\phase212\ラン名\train.actions` にローカル保存。`research\phase212\ラン名` には各53個の軽量モデル。完全保存にはネットワーク、Adam、乱数、RAM履歴、待機キュー、抽出index、統計、各環境を再構成するseedと指示列を含む。

Windowsコミット残量4 GiB未満で警告、120秒連続で安全停止。空きRAM・ディスクの急減時も停止対象。手動中断用に `outputs\phase212\pause` を作った場合は、中断表示を確認してからそのファイルを取り除き再開する。

主処理後の補足集計は `.venv\Scripts\python.exe -m phase212.モジュール名` を使用。`telemetry`、`tables`、`history`、`intervals`、`contrast`、`showcase`、`distribution`、`verify`、`report` の順。`verify` はローカルの完全状態と初回ハッシュ一覧も使う。旧モデルを含む全比較にはPhase 2.8〜2.11のモデルと研究記録が必要。
