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
# Raspberry Pi OS: TkAgg バックエンドを使用
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from matplotlib.widgets import RectangleSelector, Button
import sys
import matplotlib.font_manager as fm
import os
import platform

# PiCamera 利用設定
try:
    from picamera import PiCamera
    from picamera.array import PiRGBArray
    PICAMERA_AVAILABLE = True
except ImportError:
    PICAMERA_AVAILABLE = False

# --- サブピクセル補間によるエッジ検出ヘルパー関数 ---
def subpixel_edge(y_rough, gray, x, window=5):
    """
    指定したx座標付近の縦方向輝度プロファイルから、
    勾配の最大位置をサブピクセル補間で求める
    """
    y_min = max(0, int(y_rough) - window)
    y_max = min(gray.shape[0] - 1, int(y_rough) + window)
    profile = gray[y_min:y_max+1, x].astype(np.float32)
    # 勾配計算
    grad = np.gradient(profile)
    idx = np.argmax(np.abs(grad))
    # 3点（idx-1, idx, idx+1）による2次補間
    if idx == 0 or idx == len(profile) - 1:
        refined = y_min + idx
    else:
        g0 = grad[idx - 1]
        g1 = grad[idx]
        g2 = grad[idx + 1]
        denom = (g0 - 2 * g1 + g2)
        delta = 0.5 * (g0 - g2) / denom if denom != 0 else 0
        refined = y_min + idx + delta
    return refined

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
        # PiCamera を優先
        if PICAMERA_AVAILABLE and platform.system() == 'Linux':
            camera = PiCamera()
            camera.resolution = (640, 480)
            raw = PiRGBArray(camera)
            for frame in camera.capture_continuous(raw, format='bgr', use_video_port=True):
                img_bgr = frame.array
                cv2.imshow('カメラプレビュー - スペースキーでキャプチャ', img_bgr)
                key = cv2.waitKey(1)
                if key == 27:  # Esc
                    break
                elif key == 32:  # Space
                    self.img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    self.display_img = self.img.copy()
                    self.from_camera = True
                    raw.truncate(0)
                    camera.close()
                    cv2.destroyAllWindows()
                    return True
                raw.truncate(0)
            camera.close()
            cv2.destroyAllWindows()
            return False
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
            if key == 27:
                break
            elif key == 32:
                self.img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.display_img = self.img.copy()
                self.from_camera = True
                cap.release()
                cv2.destroyAllWindows()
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

        # 測定線の色（赤）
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

    def set_pixels_per_mm(self, pixels_per_mm):
        """1mmあたりのピクセル数を設定"""
        self.pixels_per_mm = pixels_per_mm
        if self.is_measuring:
            self.update_measurement()

    def setup_japanese_font(self):
        """日本語フォントの設定"""
        system = platform.system()
        if system == 'Windows':
            font_candidates = ['MS Gothic', 'Yu Gothic', 'Meiryo', 'MS Mincho']
            for font in font_candidates:
                if font in fm.findSystemFonts(fontpaths=None, fontext='ttf'):
                    plt.rcParams['font.family'] = font
                    return
            win_font_path = 'C:\\Windows\\Fonts\\msgothic.ttc'
            if os.path.exists(win_font_path):
                font_prop = fm.FontProperties(fname=win_font_path)
                plt.rcParams['font.family'] = font_prop.get_name()
                return
        elif system == 'Darwin':
            plt.rcParams['font.family'] = 'AppleGothic'
            return
        elif system == 'Linux':
            font_candidates = ['Noto Sans CJK JP', 'IPAGothic', 'Sazanami Gothic']
            for font in font_candidates:
                if any(font in f for f in fm.findSystemFonts(fontpaths=None, fontext='ttf')):
                    plt.rcParams['font.family'] = font
                    return
        plt.rcParams['font.sans-serif'] = ['IPAGothic', 'VL Gothic', 'Noto Sans CJK JP', 'Yu Gothic', 'Meiryo']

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
        """電極ギャップを自動検出する（改良版）"""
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
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.debug:
            self.show_debug_image("ブラー処理後", blurred)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        if self.debug:
            self.show_debug_image("CLAHE強調後", enhanced)

        # 適応的閾値とモルフォロジー処理で2値化
        thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 11, 2)
        if self.debug:
            self.show_debug_image("適応的二値化", thresh)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        if self.debug:
            self.show_debug_image("モルフォロジー処理後", opening)
        edges = cv2.Canny(enhanced, 30, 100)
        if self.debug:
            self.show_debug_image("エッジ検出", edges)

        # 輪郭抽出
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_contour_area = 50
        filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_contour_area]
        if self.debug:
            contour_img = img_proc.copy()
            cv2.drawContours(contour_img, filtered_contours, -1, (0, 255, 0), 2)
            self.show_debug_image("検出された輪郭", contour_img)
        
        # 候補矩形（電極と思われる横長領域）
        bounding_boxes = []
        for cnt in filtered_contours:
            x_box, y_box, w_box, h_box = cv2.boundingRect(cnt)
            if w_box > h_box * 1.5:
                bounding_boxes.append((x_box, y_box, w_box, h_box))
        if self.debug and bounding_boxes:
            boxes_img = img_proc.copy()
            for x_box, y_box, w_box, h_box in bounding_boxes:
                cv2.rectangle(boxes_img, (x_box, y_box), (x_box+w_box, y_box+h_box), (255, 0, 0), 2)
            self.show_debug_image("電極候補の矩形領域", boxes_img)
        
        # 上部候補（画像上部1/3以内）・下部候補（画像下部1/3以降）
        upper_candidates = [box for box in bounding_boxes if box[1] < gray.shape[0] // 3]
        lower_candidates = [box for box in bounding_boxes if (box[1] + box[3]) > gray.shape[0] * 2 // 3]
        if upper_candidates and lower_candidates:
            upper_candidates.sort(key=lambda b: b[2]*b[3], reverse=True)
            lower_candidates.sort(key=lambda b: b[2]*b[3], reverse=True)
            upper_box = upper_candidates[0]
            lower_box = lower_candidates[0]
            if self.debug:
                electrode_img = img_proc.copy()
                x, y, w, h = upper_box
                cv2.rectangle(electrode_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
                x, y, w, h = lower_box
                cv2.rectangle(electrode_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                self.show_debug_image("識別された電極（上:赤、下:青）", electrode_img)
            # 各ボックスの中心X座標
            center_x_upper = upper_box[0] + upper_box[2] // 2
            center_x_lower = lower_box[0] + lower_box[2] // 2
            center_x = (center_x_upper + center_x_lower) // 2

            # エッジの粗い位置：上部電極の下端、下部電極の上端
            upper_edge_rough = upper_box[1] + upper_box[3]
            lower_edge_rough = lower_box[1]
            
            # サブピクセル補間によるエッジ位置の再計算
            upper_edge_refined = subpixel_edge(upper_edge_rough, gray, center_x)
            lower_edge_refined = subpixel_edge(lower_edge_rough, gray, center_x)
            if self.debug:
                edge_img = img_proc.copy()
                cv2.circle(edge_img, (center_x, int(upper_edge_refined)), 5, (0, 0, 255), -1)
                cv2.circle(edge_img, (center_x, int(lower_edge_refined)), 5, (255, 0, 0), -1)
                cv2.line(edge_img, (center_x, int(upper_edge_refined)), (center_x, int(lower_edge_refined)), (0, 255, 0), 2)
                self.show_debug_image("検出されたエッジと測定線", edge_img)
            # ROIがある場合はオフセットを加える
            if self.roi is not None:
                x_offset, y_offset, _, _ = self.roi
                self.start_point = (center_x + x_offset, upper_edge_refined + y_offset)
                self.end_point   = (center_x + x_offset, lower_edge_refined + y_offset)
            else:
                self.start_point = (center_x, upper_edge_refined)
                self.end_point   = (center_x, lower_edge_refined)
            self.is_measuring = True
            self.auto_detected = True
            self.update_measurement()
            print(f"自動検出: {abs(self.end_point[1] - self.start_point[1]) / self.pixels_per_mm:.3f} mm")
            return True
        else:
            # フォールバック：画像中央の縦方向輝度プロファイルからエッジ検出
            center_x = gray.shape[1] // 2
            profile = gray[:, center_x].astype(np.float32)
            if self.debug:
                plt.figure(figsize=(8, 6))
                plt.title("中央縦プロファイル（フォールバック検出）")
                plt.plot(profile)
                plt.axvline(x=len(profile)//2, color='r', linestyle='--')
                plt.xlabel("Y座標")
                plt.ylabel("輝度値")
                plt.show(block=False)
            grad = np.gradient(profile)
            half = len(profile) // 2
            # 上半分の最大勾配（下端候補）
            if self.debug:
                plt.figure(figsize=(8, 6))
                plt.title("輝度勾配プロファイル")
                plt.plot(grad)
                plt.axvline(x=half, color='r', linestyle='--')
                plt.xlabel("Y座標")
                plt.ylabel("勾配値")
                plt.show(block=False)
            upper_idx = np.argmax(np.abs(grad[:half]))
            # 下半分の最大勾配（上端候補）
            lower_idx = np.argmax(np.abs(grad[half:])) + half
            
            # サブピクセル補間
            upper_refined = subpixel_edge(upper_idx, gray, center_x)
            lower_refined = subpixel_edge(lower_idx, gray, center_x)
            if self.debug:
                fallback_img = img_proc.copy()
                cv2.circle(fallback_img, (center_x, int(upper_refined)), 5, (0, 0, 255), -1)
                cv2.circle(fallback_img, (center_x, int(lower_refined)), 5, (255, 0, 0), -1)
                cv2.line(fallback_img, (center_x, int(upper_refined)), (center_x, int(lower_refined)), (0, 255, 0), 2)
                self.show_debug_image("フォールバック検出されたエッジと測定線", fallback_img)
            if self.roi is not None:
                x_offset, y_offset, _, _ = self.roi
                self.start_point = (center_x + x_offset, upper_refined + y_offset)
                self.end_point   = (center_x + x_offset, lower_refined + y_offset)
            else:
                self.start_point = (center_x, upper_refined)
                self.end_point   = (center_x, lower_refined)
            self.is_measuring = True
            self.auto_detected = False
            self.update_measurement()
            print(f"(フォールバック) 自動検出: {abs(self.end_point[1] - self.start_point[1]) / self.pixels_per_mm:.3f} mm")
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
        self.setup_japanese_font()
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
        global args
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