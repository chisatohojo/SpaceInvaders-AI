# Phase 2.11 の実行と観戦

[研究記録](../research/phase211/README.md) ・ [観戦画面](../research/phase211/watch70.png) ・ [キー一覧](../research/phase211/jumps.png)

プロジェクト直下から実行する。既存のWindows用 .venv、CPU版PyTorchとALEを使う。完了済みの実験データは残す。

| 起動 | 動作 |
|---|---|
| `open_monitor.bat` | 更新が最新の実験を表示。重複起動は無効。閉じても別プロセスの処理は継続 |
| `watch_network_phase211.bat` | 旧P1の70体撃破試合をネットワーク付きで表示。第1引数にリプレイJSONまたはモデルnpzも指定可能 |
| `replay_phase211.bat` | 今回の正式評価最高点を通常再生。第1引数で別の記録を指定可能 |
| `evaluate_phase211.bat` | 保存モデルから全評価を再計算して検査。数時間を要する。ローカルの学習行動列も必要 |
| `resume_phase211.bat` | 中断した学習を最後の完全保存から復元。完了ランはハッシュ照合後に省略。学習完了後は評価から再実行 |
| `train_phase211.bat` | 初回専用。新規に6ランを開始して評価まで続行。既存の正式データがあると開始しない |

```bat
watch_network_phase211.bat research\phase211\replays\matched_E2.json
watch_network_phase211.bat research\phase211\replays\E1_last_failed.json
watch_network_phase211.bat research\phase211\M1-E1-S1\2700000.npz --seed 31000001
replay_phase211.bat research\phase211\replays\independent_kills.json
```

`matched_E0`、`matched_E1`、`matched_E2`、`matched_P1` はS3・500万手でゲームseed 51300155を共有する。S+でE2が突破した試合のうち他3方式の撃破数合計が最大の例を事後選定した。方式全体の代表値は集計表を参照。`E1_cleared` 等は突破例、`E1_last_failed` 等は残り1体での失敗例。`M1-E1-S1-0500000` 等は同一の検証seed 20000000。学習中の探索行動記録は各判断の重みがないため、画面と送信指示だけを再生する。E0の実測抽出率など保存されていない値は「―」で表示する。

## 観戦操作

Space で再生・停止、左右キーで1フレーム、Dで次の判断、1〜6で速度変更。Rでリプレイ、Mでモデルを選択。A・B・Cで表示密度、Nでネット単独、Tで曲線、Fで全画面、Hで全操作、Escで終了。F1〜F3で第1面の残り6・3・1体、F4で初回被弾候補、F5で第2面突入。F6〜F8で第2面の残り6・3・1体、F9で最後の撃破、F10でゲームオーバー1秒前。未到達箇所はグレー表示で無効。経過秒は残敵数が変化したフレームから数える。

## 再現と保存

今回の正式学習は終了済み。以下は2.10までの資産を持つ新規実験用の別作業コピーでの手順。学習seedは固定で、結果を保護するため既存出力を消去しない。

```bat
.venv\Scripts\python.exe -m phase211.preflight
.venv\Scripts\python.exe -m phase211.simulate
.venv\Scripts\python.exe -m phase211 bench
.venv\Scripts\python.exe -m unittest test_phase211
train_phase211.bat
```

学習は16並列環境、6ラン順次。2万手ごとと500万手終了時に `outputs\phase211\ラン名.pt` へ完全保存。軽量モデルは `research\phase211\ラン名` に各53個。Windowsコミット残量4 GiBを下回ると警告し、120秒連続で安全停止する。空きRAM・ディスクの急減時も停止対象。手動中断は `outputs\phase211\pause` という空ファイルを作成し、中断表示後に自分で作った同ファイルを取り除いてから再開する。ローカルの完全保存や全学習行動列はGit管理外。

補足集計は `.venv\Scripts\python.exe -m phase211.モジュール名` で実行。`focus` は旧70体撃破の監査、`telemetry` は資源、`tables` は測定表、`distribution` は独立耐久のQ分布、`verify` は再開・既存資産照合、`contrast` はS+の対応差、`showcase` は同一seed素材と図を生成する。`verify` には初回計測前のハッシュ記録とローカルの完全保存が必要。
