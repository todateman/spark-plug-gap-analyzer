# -*- coding: utf-8 -*-
"""
Raspberry Pi OS対応スパークプラグギャップ測定プログラム
- matplotlib のバックエンドを TkAgg に固定
- picamera 利用時は PiCamera からキャプチャ
- 必要パッケージ: python3-opencv, python3-matplotlib, python3-picamera
"""
import cv2
import numpy as np
import argparse
import matplotlib
# Linux環境でGUIライブラリが使用できない場合はAggバックエンドを使用
#matplotlib.use('Agg')
matplotlib.use('qtagg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from matplotlib.widgets import RectangleSelector, Button
import sys
import matplotlib.font_manager as fm
import os
import platform

# --- ギャップ帯検出のパラメータ ---
BLUR_KSIZE = 5              # 前処理のガウシアンぼかしサイズ
GRAD_THRESHOLD = 20.0       # 縦方向勾配のピーク判定しきい値（輝度/px）
FLATNESS_RATIO = 0.6        # ギャップ内部が平坦とみなす勾配の上限（しきい値比）
MIN_GAP_PIXELS = 4          # 上下エッジ間の最小距離（px）
PEAK_SEARCH_RADIUS = 60     # 支持度を数える左右の列数
BAND_TOLERANCE = 8          # 同一の帯とみなすエッジy座標のずれ（px）
BAND_COLLECT_TOLERANCE = 25 # 種を中心に帯として収集するy座標のずれ（px）
MIN_BAND_SUPPORT = 20       # 帯として採用する最小支持列数


# --- サブピクセル補間によるエッジ検出ヘルパー関数 ---
def _find_gradient_peaks(grad, threshold):
    """
    符号付き縦方向勾配マップから、列ごとの正のピーク位置を抽出する。

    しきい値を超える縦方向の極大点を求め、3点放物線フィットで
    サブピクセル位置に精密化して返す。

    負のエッジ（明→暗）を得たい場合は -grad を渡す。

    戻り値: {x: [(y_subpixel, peak_value), ...]} の辞書
    """
    center = grad[1:-1, :]
    # 縦方向の極大（上側は等号を許して平坦なピークでも1点だけ拾う）
    is_peak = (center > threshold) & (center >= grad[:-2, :]) & (center > grad[2:, :])
    ys, xs = np.nonzero(is_peak)
    ys += 1  # center は1行ずらしているので元のy座標に戻す

    v0 = grad[ys - 1, xs]
    v1 = grad[ys, xs]
    v2 = grad[ys + 1, xs]
    denom = v0 - 2 * v1 + v2
    delta = np.where(denom != 0, 0.5 * (v0 - v2) / np.where(denom != 0, denom, 1), 0.0)

    peaks = {}
    for x, y, d, v in zip(xs, ys, delta, v1):
        peaks.setdefault(int(x), []).append((y + d, v))
    return peaks


def _find_gap_band(grad, threshold=GRAD_THRESHOLD):
    """
    電極間ギャップの帯を検出する。

    ギャップは「上端が正の勾配（金属の暗部→背景の明部）、下端が負の勾配
    （背景の明部→金属の暗部）で、その間が平坦な背景」という縦方向の
    輝度パターンとして現れる。この符号の組み合わせは電極内部の反射エッジや
    電極アームと原理的に区別できる。

    候補ストライプを全列から集め、左右の列に似たストライプがいくつあるか
    （支持度）で投票し、最も支持された帯を採用する。

    戻り値: (band, support) — band は (x, y_up, y_lo) の ndarray。
            検出失敗時は (None, 0)。
    """
    pos_peaks = _find_gradient_peaks(grad, threshold)
    neg_peaks = _find_gradient_peaks(-grad, threshold)
    flat_limit = threshold * FLATNESS_RATIO

    # --- 候補ストライプの生成 ---
    candidates = []
    for x, ups in pos_peaks.items():
        los = neg_peaks.get(x)
        if not los:
            continue
        column = grad[:, x]
        for y_up, _ in ups:
            # 直下で最も近い負のピークを探す
            for y_lo, _ in sorted(los):
                if y_lo <= y_up + MIN_GAP_PIXELS:
                    continue
                # 上下エッジの間が平坦（＝背景のみ）であることを確認
                inner = np.abs(column[int(y_up) + 3:int(y_lo) - 2])
                if inner.size == 0 or inner.max() > flat_limit:
                    break
                candidates.append((x, y_up, y_lo))
                break

    if not candidates:
        return None, 0
    candidates = np.array(candidates, dtype=np.float64)

    # --- 支持度投票で正しい帯を選ぶ ---
    best_support = 0
    best_seed = None
    for x, y_up, y_lo in candidates:
        near = candidates[np.abs(candidates[:, 0] - x) <= PEAK_SEARCH_RADIUS]
        support = int(np.count_nonzero(
            (np.abs(near[:, 1] - y_up) < BAND_TOLERANCE) &
            (np.abs(near[:, 2] - y_lo) < BAND_TOLERANCE)
        ))
        if support > best_support:
            best_support = support
            best_seed = (y_up, y_lo)

    if best_seed is None or best_support < MIN_BAND_SUPPORT:
        return None, best_support

    seed_up, seed_lo = best_seed
    band = candidates[
        (np.abs(candidates[:, 1] - seed_up) < BAND_COLLECT_TOLERANCE) &
        (np.abs(candidates[:, 2] - seed_lo) < BAND_COLLECT_TOLERANCE)
    ]
    band = band[np.argsort(band[:, 0])]
    return band, best_support

# --- 測定クラス ---
class SparkGapMeasurement:
    def __init__(self, pixels_per_mm=99.0, camera_id=0, debug=False):
        self.pixels_per_mm = pixels_per_mm
        self.camera_id = camera_id
        self.debug = debug
        self.start_point = None  # 上部電極の下端（補正後）
        self.end_point = None    # 下部電極の上端（補正後）
        self.img = None
        self.display_img = None
        self.current_axis = None
        self.is_measuring = False
        self.measurement_mm = 0
        self.gap_text = None
        self.status_text = None
        self.auto_detected = False
        self.roi = None          # 関心領域
        self.from_camera = False # カメラから入力されたかどうかのフラグ
        self.rs = None           # RectangleSelector オブジェクト

    def load_image(self, image_path):
        """画像をファイルから読み込む"""
        self.img = cv2.imread(image_path)
        if self.img is None:
            print(f"エラー: 画像 '{image_path}' を読み込めませんでした。")
            return False
        self.img = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        self.display_img = self.img.copy()
        self.from_camera = False
        return True

    def capture_from_camera(self, camera_id=None):
        """USBカメラまたは PiCamera から画像をキャプチャ"""
        if camera_id is not None:
            self.camera_id = camera_id
        print("スペースキーでキャプチャ、Escキーで終了")
        # 通常の USB カメラ
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print(f"エラー: カメラID {self.camera_id} を開けませんでした。")
            return False
        while True:
            ret, frame = cap.read()
            if not ret:
                print("エラー: フレームの取得に失敗しました。")
                break
            cv2.imshow('カメラプレビュー - スペースキーでキャプチャ', frame)
            key = cv2.waitKey(1)
            if key == 27:   # Escキー
                break
            elif key == 32: # スペースキー
                self.img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.display_img = self.img.copy()
                cap.release()
                cv2.destroyAllWindows()
                self.from_camera = True
                return True
        cap.release()
        cv2.destroyAllWindows()
        return False

    def update_measurement(self):
        """測定結果を画像に描画して表示する"""
        if not self.is_measuring or self.start_point is None or self.end_point is None:
            return
        
        # 画像コピー
        self.display_img = self.img.copy()

        # ROIが設定されていれば矩形を描画
        if self.roi is not None:
            x, y, w, h = self.roi
            cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (0, 255, 0), 1)

        # 測定線の色（画像はRGBなので青）
        line_color = (0, 0, 255)
        # 中央X座標
        mid_x = (self.start_point[0] + self.end_point[0]) // 2
        vertical_start = (mid_x, int(round(self.start_point[1])))
        vertical_end   = (mid_x, int(round(self.end_point[1])))
        
        # 垂直線を描画
        cv2.line(self.display_img, vertical_start, vertical_end, line_color, 2)
        
        # ピクセル単位の距離からmm換算
        gap_pixels = abs(self.end_point[1] - self.start_point[1])
        self.measurement_mm = gap_pixels / self.pixels_per_mm
        
        # テキスト描画位置（線の中央より右に少しずらす）
        text_y = (vertical_start[1] + vertical_end[1]) // 2
        text_pos = (mid_x + 10, text_y)
        text = f"{self.measurement_mm:.3f} mm"
        cv2.putText(self.display_img, text, text_pos, 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, line_color, 2)
        
        # Matplotlib上に描画更新
        if self.current_axis is not None:
            self.current_axis.clear()
            self.current_axis.imshow(self.display_img)
            title = '自動検出されたギャップ' if self.auto_detected else 'ギャップ測定'
            self.current_axis.set_title(title)
            if self.gap_text is not None:
                self.gap_text.set_text(f"測定値: {self.measurement_mm:.3f} mm")
            if self.status_text is not None:
                msg = "自動検出成功！手動調整も可能" if self.auto_detected else "手動測定完了"
                self.status_text.set_text(msg)
            self.current_axis.figure.canvas.draw()

    def reset_measurement(self, event):
        """測定をリセットする"""
        self.start_point = None
        self.end_point = None
        self.is_measuring = False
        self.display_img = self.img.copy()
        if self.current_axis is not None:
            self.current_axis.clear()
            self.current_axis.imshow(self.display_img)
            self.current_axis.set_title('ギャップ測定')
            if self.gap_text is not None:
                self.gap_text.set_text("測定値: --- mm")
            self.current_axis.figure.canvas.draw()

    def recapture_from_camera(self, event):
        """カメラから再度画像をキャプチャし、現在のGUI上を更新する"""
        # カメラから新たな画像を取得
        if self.capture_from_camera():
            # 測定状態およびROI等をリセット
            self.start_point = None
            self.end_point = None
            self.is_measuring = False
            self.auto_detected = False
            self.roi = None
            # 既存のGUI上を更新
            if self.current_axis is not None:
                self.current_axis.clear()
                self.current_axis.imshow(self.display_img)
                self.current_axis.set_title('新規画像 - 自動検出または手動測定')
                # 以前の RectangleSelector が存在する場合は無効化して再生成
                if self.rs is not None:
                    self.rs.set_active(False)
                    self.rs.disconnect_events()
                self.rs = RectangleSelector(
                    self.current_axis, self.line_select_callback,
                    useblit=True, button=[1],
                    minspanx=5, minspany=5,
                    spancoords='pixels', interactive=True
                )
                self.current_axis.figure.canvas.draw()

    def save_result(self, event):
        """結果を保存する"""
        if not self.is_measuring:
            print("測定が行われていません。")
            if self.status_text is not None:
                self.status_text.set_text("測定後に保存してください。")
                self.current_axis.figure.canvas.draw()
            return
        output_filename = 'gap_measurement_result.jpg'
        cv2.imwrite(output_filename, cv2.cvtColor(self.display_img, cv2.COLOR_RGB2BGR))
        print(f"結果を {output_filename} に保存しました。 測定値: {self.measurement_mm:.3f} mm")
        if self.status_text is not None:
            self.status_text.set_text(f"保存: {output_filename} 測定値: {self.measurement_mm:.3f} mm")
            self.current_axis.figure.canvas.draw()

    def save_result_image(self, output_filename):
        """結果を指定されたファイル名で保存する（Aggバックエンド用）"""
        if not self.is_measuring:
            print("測定が行われていません。")
            return
        cv2.imwrite(output_filename, cv2.cvtColor(self.display_img, cv2.COLOR_RGB2BGR))
        print(f"結果を {output_filename} に保存しました。 測定値: {self.measurement_mm:.3f} mm")

    def set_pixels_per_mm(self, pixels_per_mm):
        """1mmあたりのピクセル数を設定"""
        self.pixels_per_mm = pixels_per_mm
        if self.is_measuring:
            self.update_measurement()

    def show_debug_image(self, title, img):
        """デバッグモードでの画像表示"""
        if self.debug:
            plt.figure(figsize=(8, 6))
            plt.title(title)
            if len(img.shape) == 2:
                plt.imshow(img, cmap='gray')
            else:
                plt.imshow(img)
            plt.show(block=False)

    def auto_detect_gap(self):
        """
        電極ギャップを自動検出する。

        接地電極の下面と中心電極の上面に挟まれた「ギャップ帯」を縦方向の
        符号付き勾配から検出し、帯の全列のうち最も狭い箇所を測定値とする。
        すきまゲージが測るのは最小クリアランスであり、接地電極は傾いている
        ことが多いため、単一の列ではなく列方向の最小値を採用する。
        """
        if self.img is None:
            print("画像が読み込まれていません。")
            return False

        # ROIが設定されていればその領域を使用
        img_proc = self.img.copy()
        if self.roi is not None:
            x, y, w, h = self.roi
            img_proc = self.img[y:y+h, x:x+w].copy()
        gray = cv2.cvtColor(img_proc, cv2.COLOR_RGB2GRAY)
        if self.debug:
            self.show_debug_image("グレースケール変換", gray)

        blurred = cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0).astype(np.float32)
        if self.debug:
            self.show_debug_image("ブラー処理後", blurred.astype(np.uint8))

        # 縦方向の符号付き勾配（Sobelのスケール8で正規化し輝度/pxの単位にする）
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        if self.debug:
            self.show_debug_image("縦方向の符号付き勾配", grad_y)

        band, support = _find_gap_band(grad_y)
        if band is None:
            print(f"自動検出に失敗しました。（帯の支持列数 {support}）")
            return False

        if self.debug:
            band_img = img_proc.copy()
            for bx, by_up, by_lo in band:
                cv2.circle(band_img, (int(bx), int(round(by_up))), 1, (255, 0, 0), -1)
                cv2.circle(band_img, (int(bx), int(round(by_lo))), 1, (0, 128, 255), -1)
            self.show_debug_image("検出されたギャップ帯（上:赤、下:橙）", band_img)

        # 帯の中で最も狭い列を測定点とする
        heights = band[:, 2] - band[:, 1]
        idx = int(np.argmin(heights))
        center_x = int(band[idx, 0])
        upper_edge = float(band[idx, 1])
        lower_edge = float(band[idx, 2])

        if self.debug:
            plt.figure(figsize=(8, 6))
            plt.title("列ごとのギャップ幅")
            plt.plot(band[:, 0], heights / self.pixels_per_mm)
            plt.plot(center_x, heights[idx] / self.pixels_per_mm, 'ro')
            plt.xlabel("X座標")
            plt.ylabel("ギャップ [mm]")
            plt.show(block=False)
            print(f"検出列 x={center_x} 上端 y={upper_edge:.2f} 下端 y={lower_edge:.2f} "
                  f"帯の列数={len(band)} 支持列数={support}")

        # ROIがある場合はオフセットを加える
        if self.roi is not None:
            x_offset, y_offset, _, _ = self.roi
            self.start_point = (center_x + x_offset, upper_edge + y_offset)
            self.end_point   = (center_x + x_offset, lower_edge + y_offset)
        else:
            self.start_point = (center_x, upper_edge)
            self.end_point   = (center_x, lower_edge)
        self.is_measuring = True
        self.auto_detected = True
        self.update_measurement()
        print(f"自動検出: {(lower_edge - upper_edge) / self.pixels_per_mm:.3f} mm")
        return True

    def select_roi_callback(self, eclick, erelease):
        """ROI選択時のコールバック"""
        x1, y1 = int(eclick.xdata), int(eclick.ydata)
        x2, y2 = int(erelease.xdata), int(erelease.ydata)
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        self.roi = (x, y, w, h)
        self.display_img = self.img.copy()
        cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        if self.current_axis is not None:
            self.current_axis.clear()
            self.current_axis.imshow(self.display_img)
            self.current_axis.set_title('ROI選択完了 - 自動検出を実行してください')
            self.current_axis.figure.canvas.draw()

    def auto_detect_button_callback(self, event):
        """自動検出ボタンのコールバック"""
        if self.auto_detect_gap():
            print("電極ギャップを自動検出しました")
        else:
            print("自動検出に失敗しました。手動で測定してください。")

    def roi_select_button_callback(self, event):
        """ROI選択ボタンのコールバック"""
        self.display_img = self.img.copy()
        self.roi = None
        self.is_measuring = False
        self.auto_detected = False
        if self.current_axis is not None:
            self.current_axis.clear()
            self.current_axis.imshow(self.display_img)
            self.current_axis.set_title('関心領域(ROI)を選択してください')
            if self.gap_text is not None:
                self.gap_text.set_text("測定値: --- mm")
            self.current_axis.figure.canvas.draw()
            if self.rs is not None:
                self.rs.set_active(False)
            self.rs = RectangleSelector(
                self.current_axis, self.select_roi_callback,
                useblit=True, button=[1],
                minspanx=5, minspany=5,
                spancoords='pixels', interactive=True
            )

    def enable_manual_measurement(self, event):
        """手動測定モードの有効化"""
        self.display_img = self.img.copy()
        if self.roi is not None:
            x, y, w, h = self.roi
            cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        self.is_measuring = False
        self.auto_detected = False
        if self.current_axis is not None:
            self.current_axis.clear()
            self.current_axis.imshow(self.display_img)
            self.current_axis.set_title('手動測定モード - 線を引いて測定')
            if self.gap_text is not None:
                self.gap_text.set_text("測定値: --- mm")
            if self.status_text is not None:
                self.status_text.set_text("線を引いてギャップを測定してください")
            self.current_axis.figure.canvas.draw()
        self.rs = RectangleSelector(
            self.current_axis, self.line_select_callback,
            useblit=True, button=[1],
            minspanx=5, minspany=5,
            spancoords='pixels', interactive=True
        )

    def line_select_callback(self, eclick, erelease):
        """手動測定用：線描画のコールバック"""
        x1, y1 = int(eclick.xdata), int(eclick.ydata)
        x2, y2 = int(erelease.xdata), int(erelease.ydata)
        # 垂直方向の測定とするため、中央のX座標を使用
        mid_x = (x1 + x2) // 2
        self.start_point = (mid_x, y1)
        self.end_point = (mid_x, y2)
        self.is_measuring = True
        self.auto_detected = False
        self.update_measurement()

    def start_measurement(self):
        """測定インターフェースの開始"""
        if self.img is None:
            print("画像が読み込まれていません。")
            return
            
        # Aggバックエンド使用時は自動処理のみ実行して結果を保存
        if matplotlib.get_backend() == 'Agg':
            global args
            if not args.no_auto:
                print("自動検出を実行中...")
                if self.auto_detect_gap():
                    self.save_result_image(args.output)
                else:
                    print("自動検出に失敗しました")
            else:
                print("GUI環境が利用できません。手動測定は使用できません。")
            return
            
        fig, ax = plt.subplots(figsize=(10, 8))
        self.current_axis = ax
        plt.subplots_adjust(bottom=0.3)
        ax.imshow(self.display_img)
        ax.set_title('ギャップ測定 - 自動検出または手動測定')
        self.gap_text = plt.figtext(0.5, 0.22, "測定値: --- mm", ha="center", fontsize=12)
        self.status_text = plt.figtext(0.5, 0.15, "測定を開始します...", ha="center", fontsize=10)
        self.rs = RectangleSelector(
            ax, self.line_select_callback,
            useblit=True, button=[1],
            minspanx=5, minspany=5,
            spancoords='pixels', interactive=True
        )
        
        # ボタン配置のためのスペース調整
        btn_width = 0.14
        btn_spacing = 0.02
        btn_y = 0.05
        btn_height = 0.075
        
        # ボタン配置
        ax_reset = plt.axes([0.05, btn_y, btn_width, btn_height])
        ax_save = plt.axes([0.05 + (btn_width + btn_spacing), btn_y, btn_width, btn_height])
        ax_auto = plt.axes([0.05 + 2 * (btn_width + btn_spacing), btn_y, btn_width, btn_height])
        ax_roi = plt.axes([0.05 + 3 * (btn_width + btn_spacing), btn_y, btn_width, btn_height])
        ax_manual = plt.axes([0.05 + 4 * (btn_width + btn_spacing), btn_y, btn_width, btn_height])
        btn_reset = Button(ax_reset, 'リセット')
        btn_reset.on_clicked(self.reset_measurement)
        btn_save = Button(ax_save, '測定保存')
        btn_save.on_clicked(self.save_result)
        btn_auto = Button(ax_auto, '自動検出')
        btn_auto.on_clicked(self.auto_detect_button_callback)
        btn_roi = Button(ax_roi, 'ROI選択')
        btn_roi.on_clicked(self.roi_select_button_callback)
        btn_manual = Button(ax_manual, '手動測定')
        btn_manual.on_clicked(self.enable_manual_measurement)

        # カメラから入力された場合のみ再撮影ボタンを表示
        if self.from_camera:
            ax_recapture = plt.axes([0.05 + 5 * (btn_width + btn_spacing), btn_y, btn_width, btn_height])
            btn_recapture = Button(ax_recapture, '再撮影')
            btn_recapture.on_clicked(self.recapture_from_camera)

        # 自動検出実行（--no_autoが指定されていなければ）
        if args.no_auto:
            self.status_text.set_text("手動で測定してください")
        else:
            self.status_text.set_text("自動検出を実行中...")
            if self.auto_detect_gap():
                self.status_text.set_text("自動検出成功！手動調整も可能")
            else:
                self.status_text.set_text("自動検出失敗。ROI選択または手動測定してください")
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='スパークプラグギャップ測定ツール')
    parser.add_argument('--image', type=str, help='画像ファイルパス')
    parser.add_argument('--camera', type=int, default=0, help='USBカメラID (デフォルト: 0)')
    parser.add_argument('--pixels_per_mm', type=float, default=99.0, help='1mmあたりのピクセル数 (デフォルト: 99.0)')
    parser.add_argument('--no_auto', action='store_true', help='自動検出を無効にする')
    parser.add_argument('--debug', action='store_true', help='デバッグモード（検出過程を表示）')
    parser.add_argument('--output', type=str, default='gap_measurement_result.jpg', help='出力画像ファイル名')
    global args
    args = parser.parse_args()

    import warnings
    warnings.filterwarnings("ignore", "Glyph .* missing from font")
    warnings.filterwarnings("ignore", category=UserWarning)

    measurement = SparkGapMeasurement(
        pixels_per_mm=args.pixels_per_mm,
        camera_id=args.camera,
        debug=args.debug
    )
    success = False
    if args.image:
        success = measurement.load_image(args.image)
    else:
        success = measurement.capture_from_camera(args.camera)
    if not success:
        sys.exit(1)
    measurement.start_measurement()

if __name__ == "__main__":
    main()