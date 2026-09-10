# スパークプラグギャップ測定プログラム

スパークプラグの電極間ギャップを画像処理技術を用いて自動測定するツールです。  
様々な角度や条件で撮影されたスパークプラグ画像から0.001mm精度でギャップを測定することができます。

![サンプル測定結果](sample/result.png)

## 機能

- 画像ファイルまたはUSBカメラからのリアルタイムキャプチャに対応
- 自動的な電極エッジ検出（サブピクセル補間使用で高精度化）
- 自動検出失敗時のフォールバック検出機能
- 関心領域（ROI）選択による検出精度向上
- 手動測定モード（自動検出が難しい場合）
- 測定結果の画像保存機能
- 日本語対応UI

## 動作環境

- Python 3.9以上
- OpenCV 4.x
- NumPy
- Matplotlib
- japanize_matplotlib
- 対応OS: Windows, macOS, Linux

## インストール方法

1. リポジトリをクローン:

```bash
git clone https://github.com/todateman/spark-plug-gap-analyzer.git
cd spark-plug-gap-analyzer
```

2. `uv`のインストール

```bash
# macOS / Linuxの場合
curl -LsSf https://astral.sh/uv/install.sh | sh

# windowsの場合
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

3. 仮想環境の作成と依存パッケージのインストール

依存パッケージは `pyproject.toml` に定義済みなので、`uv sync` を実行するだけで仮想環境の作成と依存パッケージのインストールが完了します。  
（`uv init` は実行しないでください。空のプロジェクトとして初期化され、`pyproject.toml` の依存パッケージ定義が上書きされてしまいます）

```bash
uv sync
```

4. （Linuxの場合）GUI表示のためTcl/Tk関連パッケージをインストールする

```bash
sudo apt update
sudo apt install python3-opencv python3-matplotlib python3-tk python3-pyqt5
```

5. （macOSの場合）GUI表示のためTkinterが利用可能か確認する

本プログラムはグラフ描画に`matplotlib`の`TkAgg`バックエンドを使用するため、PythonにTkinterが組み込まれている必要があります。  
以下のコマンドでエラーが出なければ問題ありません。

```bash
uv run python -c "import tkinter"
```

Homebrewの`python`（`brew install python@3.x`）など、標準でTkinterを含まないPythonを使っている場合は、次のように`python-tk`パッケージを追加でインストールしてください（バージョンは使用しているPythonに合わせてください）。

```bash
brew install python-tk@3.13
```

Anaconda/Miniforgeなどの配布版Pythonでは、Tkinterは標準で同梱されています。

## 使用方法

### 基本的な使用法

```bash
uv run spark-plug-gap-analyzer.py [オプション]
```

### オプション

| オプション | 説明 |
| ---------- | ---- |
| `--image IMAGE` | 画像ファイルパス（指定がない場合はカメラモード） |
| `--camera CAMERA_ID` | USBカメラID（デフォルト: 0） |
| `--pixels_per_mm PIXELS_PER_MM` | 1mmあたりのピクセル数（デフォルト: 99.0） |
| `--no_auto` | 自動検出を無効にする |
| `--debug` | デバッグモード（検出過程を表示） |
| `--output OUTPUT` | 出力画像ファイル名（デフォルト: gap_measurement_result.jpg） |

### 使用例

```bash
# 画像ファイルを読み込んで測定
uv run spark-plug-gap-analyzer.py --image ./image/1.jpg

# カメラモードで起動（0番目のカメラ使用）
uv run spark-plug-gap-analyzer.py

# 自動検出を無効にして手動測定モードで起動
uv run spark-plug-gap-analyzer.py --image ./image/1.jpg --no_auto

# カメラID 1を使用して別のカメラで測定
uv run spark-plug-gap-analyzer.py --camera 1

# 校正値を変更して測定（例: 130ピクセル/mm）
uv run spark-plug-gap-analyzer.py --image ./image/1.jpg --pixels_per_mm 130
```

## 画像処理の仕組み

このプログラムは以下のステップで電極ギャップを測定します：

1. 画像の前処理
   - グレースケール変換
   - ガウシアンブラーによるノイズ除去
   - CLAHE（コントラスト制限適応ヒストグラム平坦化）による画像強調

2. エッジ検出と輪郭抽出
   - 適応的閾値処理による2値化
   - モルフォロジー処理によるノイズ除去
   - Cannyエッジ検出で輪郭を抽出

3. 電極の識別と検出
   - 横長の矩形領域を電極候補として抽出
   - 上部1/3と下部1/3の領域から上部電極と下部電極を識別
   - 電極エッジをサブピクセル補間で高精度に位置決め

4. フォールバック検出（主検出失敗時）
   - 画像中央の輝度プロファイルから急激な変化点を検出
   - 勾配の最大値位置を電極エッジとして検出

5. 測定と表示
   - 電極間の垂直距離を計算
   - ピクセル単位からmm単位への変換
   - 測定結果の画像上への描画

## 検出アルゴリズムの特徴

- **サブピクセル補間**: 単なるピクセル単位ではなく、勾配の2次補間により0.001mm単位の高精度測定を実現
- **輪郭に基づく検出**: 単純な輝度プロファイルだけでなく、形状認識を用いて電極を検出
- **二段階検出アルゴリズム**: 主検出に失敗した場合の代替手法を内蔵し、様々な画像条件に対応
- **ROI選択機能**: 複雑な背景や複数の電極がある場合でも、関心領域を指定して正確に検出
- **適応的画像処理**: CLAHE処理により様々な照明条件下での画像に対応

## サンプル画像

`image` ディレクトリにサンプルとしてスパークプラグのネジ部～電極先端までの画像を保存しています。  
追加の画像を追加したり、カメラで測定対象のスパークプラグ画像を撮影する際の参考にしてください。

## 注意事項

- 測定の精度は画像の品質と解像度に大きく依存します。  
  可能な限り鮮明で拡大された画像を使用してください。
- `pixels_per_mm`のキャリブレーションは測定精度に直接影響します。  
  [USB顕微鏡](https://www.amazon.co.jp/dp/B0DQ12RQ55/)には校正用のプレートが付属するので、このプレートを治具にセットしてあらかじめ1.0mmあたりのピクセル数を確認することをお勧めします。
- 自動検出が難しい場合は、ROI選択機能を使用するか手動測定モードに切り替えてください。  
  
  ROI選択機能  
  ![ROI選択機能](./sample/ROI.png)  

  手動測定モード  
  ![手動測定モード](./sample/manual_measure.png)
- 測定結果はあくまで参考値です。重要な調整の場合は、必ず適切な工具でも確認してください。

## カスタマイズ

コード内の以下のパラメータを調整することで、特定の画像状況に最適化できます:

- `subpixel_edge`関数の`window`パラメータ: エッジ検出時の探索範囲
- `min_contour_area`: 検出される輪郭の最小面積（小さすぎるノイズ輪郭を除外）
- `adaptiveThreshold`のパラメータ: 二値化の感度調整
- Cannyエッジ検出のしきい値: エッジ検出の感度調整

## ライセンス

MITライセンス

## 謝辞

このプログラムは以下のオープンソースライブラリを利用しています:

- OpenCV
- NumPy
- Matplotlib
- japanize_matplotlib

## スパークプラグ位置決め治具（キャリブレーション用プレートセット可）

また、撮影に使用する[USB顕微鏡](https://www.amazon.co.jp/dp/B0DQ12RQ55/)とスパークプラグを固定し安定した撮影を行うため3Dプリンタで製作できる治具の3Dモデルを作成しました。  
治具のベースにはUSB顕微鏡を固定できるよう、M6のセットボルト穴を120度間隔で空けています。  

![撮像環境](./3DPrint/jigu_1.jpg)

また、スパークプラグはNGK・CR9E(6263)を想定していますが、スパークプラグによって交換できるようにベースとは別体パーツにしています。  
多色印刷可能な3Dプリンタであれば `3DPrint/***.obj` ファイルを用いて文字・図部分が多色印刷できます。  
※ 多色印刷できない機種でも、 `3DPrint/***.stl` で印字部分を凹凸で表現できます。  
　 また、他のスパークプラグに対応するよう3Dモデルの修正を行う場合は `3DPrint/***.step` を利用してください。

![撮像環境](./3DPrint/jigu_2.jpg)

なお、USB顕微鏡に付属のキャリブレーション用プレートをセットできるようにしています。  
焦点距離はスパークプラグの電極部と同じになるようにしているので、ピント調整用としても使用できます。

![撮像環境](./3DPrint/jigu_3.jpg)

---

© 2025 Tomohiro Kusu  
このプログラムとreadme.mdは、 `Claude 3.7 Sonnet` と `ChatGPT o3-mini-high` で出力しました。
