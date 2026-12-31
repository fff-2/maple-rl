# maple-rl

[한국어](README.md) · [English](README.en.md) · 日本語

真・ヒルラを倒すAIを強化学習で育てるリポジトリです。ゲームには、メイプルストーリーのボス戦を2Dで作った[maple-sim](https://github.com/fff-2/maple-sim/blob/main/README.ja.md)を使い、アルゴリズムはMaskablePPOです。

[![真・ヒルラと戦うAIの画面](https://raw.githubusercontent.com/fff-2/maple-sim/main/docs/images/battle.webp)](https://fff-2.github.io/maple-sim/?lang=ja)

学習したAIは、[Web](https://fff-2.github.io/maple-sim/?lang=ja)で`AI観戦`を押すと見られます。

## 今の成績

| 開始時のドクロ | 5個 | 4個 | 3個 | 2個 |
| --- | --- | --- | --- | --- |
| エクストリームの勝率 | 99.9% | 98.9% | 95.3% | 88.0% |

基本キャラクター、ダメージ1.5倍での成績です。ドクロはライフのことで、本来は5個で始まります。学習に使っていないシードで、5個は2,048戦、残りは1,024戦ずつ試しました。

1.5倍は、休まず殴り続けると390秒ほどで倒せる難易度です（制限時間は600秒）。Webで動いているのは、このモデルを引き継ぎ、倍率を1.2倍まで下げて追加学習したAIです。1.2倍での勝率はハード99.9%、エクストリーム98.9%です。1.1倍では制限時間が足りず、まだハード21.1%、エクストリーム3.9%です。

AIへの入力には、画面に見える情報のほかに、行動ごとにいつ攻撃に当たるかをシミュレーターが計算した値も入っています。

これまでの実験は[実験レポート](experiments/README.ja.md)にまとめました。時間順に見るなら[実験の流れ](experiments/LOG.md)、参考にした論文は[参考文献](experiments/REFERENCES.md)にあります。この2つは韓国語だけです。

## インストール

[uv](https://docs.astral.sh/uv/)とRustが必要です。

```bash
git clone --recurse-submodules https://github.com/fff-2/maple-rl.git
cd maple-rl && uv sync
```

## 使い方

```bash
# 学習 (結果はruns/smoke/に保存)
uv run python train_ppo.py --steps 500000 --name smoke

# 学習曲線を見る
uv run tensorboard --logdir runs

# ルールベースのボット、ランダム行動と成績を比べる
uv run python evaluate.py runs/smoke/best.zip --damage-mult 3

# テスト
uv run pytest tests
```

50万ステップは動作確認くらいの量で、これでは勝てません。

`--damage-mult`はプレイヤーのダメージ倍率で、高いほど簡単です。初期値は学習が3倍、評価が1倍なので、評価するときは学習した倍率を必ず指定してください。職業は`--job adele`のように変えます。

学習したモデルはリポジトリに上げていません。Webで使う重みだけ、maple-simの[`web/ai`](https://github.com/fff-2/maple-sim/tree/main/web/ai)にあります。

## フォルダ

```text
train_ppo.py      学習
evaluate.py       評価
core/             環境との接続、ニューラルネット、左右反転
tools/            モデルの変換ツール
methods/          実験で試した学習方法
experiments/      レポートと実験データ
tests/
sim/              maple-sim (submodule)
```

`tools`と`methods`のファイルは、`uv run python -m tools.widen`のように実行します。

| ファイル | 役割 |
| --- | --- |
| `tools/widen.py` | 観測や行動が増えたとき、前のモデルを引き続き使えるようにする |
| `tools/export_actor.py` | Web用の重みファイルに変換 |
| `tools/win_chance.py` | Webに表示する予想勝率のモデル |
| `tools/grow.py` | 別の大きさのモデルに移す (蒸留) |
| `methods/expert.py`, `coach.py`, `taught.py`, `correct.py` | 数秒先までシミュレーションして見つけた行動を教える |
| `methods/focus.py` | TD誤差が大きい状況を選んで練習する |
| `methods/altar_rule.py` | 祭壇を使うルール |

## シミュレーターの更新

ゲームのルールはすべてmaple-simにあります。新しいバージョンを使うには、submoduleを更新してビルドし直します。

```bash
git submodule update --remote --merge sim   # simのmainを最新にする
uv sync
git add sim && git commit -m "Update simulator"
```

どのバージョンで学習したかは、モデルごとに`runs/<名前>/config.json`の`sim_commit`に残ります。観測や行動が後ろに追加されただけなら、`tools/widen.py`で前のモデルを引き継いで学習できます。順番や意味が変わった場合は、最初から学習し直しです。
