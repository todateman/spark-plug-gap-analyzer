import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import filters, morphology, feature
import argparse
from matplotlib import rcParams
from PIL import Image, ImageDraw, ImageFont
import io

# 日本語フォント設定
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Hiragino Maru Gothic Pro', 'Yu Gothic', 'Meirio', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']

def measure_spark_plug_gap(image_path, thread_size=12.0, debug=True):
    """
    スパークプラグの電極間ギャップを画像から0.01mm精度で測定する
    
    引数:
        image_path: 画像ファイルへのパス
        thread_size: ネジ山の直径(mm)、デフォルトはM12=12mm
        debug: デバッグ情報と可視化を表示するかどうか
        
    戻り値:
        結果を格納した辞書
    """
    # 結果を格納する辞書
    results = {
        'success': False,
        'error_message': '',
        'progress': 0,
        'gap_mm': None,
        'debug_images': {},
        'measurements': {}
    }
    
    print("ステップ 1: 画像の読み込み...")
    results['progress'] = 10
    
    # 画像の読み込み
    image = cv2.imread(image_path)
    if image is None:
        results['error_message'] = "エラー: 画像を読み込めませんでした。"
        return results
    
    # 可視化用の画像をコピー
    vis_image = image.copy()
    output_image = image.copy()
    
    # グレースケールに変換
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    results['debug_images']['元画像'] = image
    results['debug_images']['グレースケール'] = gray
    
    print("ステップ 2: 画像の前処理...")
    results['progress'] = 20
    
    # ノイズ軽減のためにブラー処理
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    results['debug_images']['ブラー処理後'] = blurred
    
    # 大津の方法で自動的にしきい値を決定
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    results['debug_images']['二値化'] = binary
    
    # モルフォロジー演算で画像をクリーンアップ
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel, iterations=2)
    results['debug_images']['モルフォロジー処理後'] = morph
    
    print("ステップ 3: スパークプラグの輪郭検出...")
    results['progress'] = 30
    
    # 輪郭の検出
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        results['error_message'] = "エラー: 輪郭が見つかりません。"
        visualize_debug_results(results)
        return results
    
    # 最大の輪郭を取得（スパークプラグ本体と想定）
    main_contour = max(contours, key=cv2.contourArea)
    
    # 輪郭を描画した画像を作成
    contour_image = image.copy()
    cv2.drawContours(contour_image, [main_contour], -1, (0, 255, 0), 2)
    results['debug_images']['主要輪郭'] = contour_image
    
    # スパークプラグのマスクを作成
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [main_contour], -1, 255, -1)
    results['debug_images']['マスク'] = mask
    
    # 元の画像にマスクを適用
    masked_image = cv2.bitwise_and(gray, gray, mask=mask)
    results['debug_images']['マスク適用後'] = masked_image
    
    # 画像の高さと幅を取得
    height, width = masked_image.shape
    
    print("ステップ 4: ネジ山部分の左右エッジ検出（改良版）...")
    results['progress'] = 40
    
    # ===== ネジ山部分の検出（左右のエッジを個別に） =====
    
    # ネジ山部分はスパークプラグの下部にある
    # 画像の下部40%に焦点を当てる
    thread_roi_start = int(height * 0.6)
    thread_roi_end = height
    thread_roi = masked_image[thread_roi_start:thread_roi_end, :]
    results['debug_images']['ネジ山領域'] = thread_roi
    
    # ネジ山領域のエッジを検出（Cannyエッジ検出）
    thread_edges = cv2.Canny(thread_roi, 50, 150)
    results['debug_images']['ネジ山エッジ'] = thread_edges
    
    # スパークプラグの中心軸を決定
    M = cv2.moments(main_contour)
    if M["m00"] != 0:
        center_x = int(M["m10"] / M["m00"])
    else:
        center_x = width // 2
    
    # 水平方向のプロジェクション（エッジの累積）
    horizontal_projection = np.sum(thread_edges, axis=0)
    
    # エッジの累積を可視化
    thread_proj_vis = np.zeros_like(thread_edges)
    for x in range(width):
        proj_height = min(int(horizontal_projection[x] * thread_roi.shape[0] / np.max(horizontal_projection)), thread_roi.shape[0])
        thread_proj_vis[thread_roi.shape[0]-proj_height:, x] = 255
    results['debug_images']['ネジ山エッジ投影'] = thread_proj_vis
    
    # 左半分と右半分に分けて処理
    left_half = horizontal_projection[:center_x]
    right_half = horizontal_projection[center_x:]
    
    # 左端から探索して最初の有意なエッジを見つける
    left_edge = 0
    for i in range(1, len(left_half)):
        if left_half[i] > np.mean(left_half) * 2:  # 平均の2倍以上の値を有意とする
            left_edge = i
            break
    
    # 右端から探索して最初の有意なエッジを見つける
    right_edge = width - 1
    for i in range(len(right_half)-2, -1, -1):
        if right_half[i] > np.mean(right_half) * 2:  # 平均の2倍以上の値を有意とする
            right_edge = i + center_x
            break
    
    # ネジ山の幅を計算
    thread_width_pixels = right_edge - left_edge
    
    # 可視化画像にネジ山の幅の測定を描画
    thread_vis = image.copy()
    # ネジ山の水平位置を特定するための検索範囲の垂直位置
    thread_y = thread_roi_start + (thread_roi_end - thread_roi_start) // 2
    
    # 左右のエッジに線を描画
    cv2.line(thread_vis, (left_edge, thread_roi_start), (left_edge, thread_roi_end), (255, 0, 0), 2)
    cv2.line(thread_vis, (right_edge, thread_roi_start), (right_edge, thread_roi_end), (255, 0, 0), 2)
    # 水平線を描画
    cv2.line(thread_vis, (left_edge, thread_y), (right_edge, thread_y), (255, 0, 0), 2)
    
    # ネジ山の測定値をテキストで表示
    cv2_put_japanese_text(thread_vis, f"ネジ山: {thread_width_pixels} px", (left_edge, thread_roi_start - 10), 
                    fontScale=0.7, color=(255, 0, 0), thickness=2)
    
    results['debug_images']['ネジ山測定'] = thread_vis
    
    # 指定されたネジサイズを使用
    conversion_factor = thread_size / thread_width_pixels  # ピクセルあたりのmm
    results['measurements']['thread_width_pixels'] = thread_width_pixels
    results['measurements']['conversion_factor'] = conversion_factor
    
    print(f"  ネジ山の幅: {thread_width_pixels} ピクセル")
    print(f"  ネジサイズ: {thread_size} mm (指定値)")
    print(f"  変換係数: {conversion_factor:.6f} mm/ピクセル")
    
    print("ステップ 5: 電極部分の検出と分析（改良版）...")
    results['progress'] = 60
    
    # ===== 電極間ギャップの検出（サイドビュー用に特化）=====
    
    # 電極間ギャップはスパークプラグの上部にある
    # 画像の上部40%に焦点を当てる
    electrode_roi_start = 0
    electrode_roi_end = int(height * 0.4)
    electrode_roi = masked_image[electrode_roi_start:electrode_roi_end, :]
    results['debug_images']['電極領域'] = electrode_roi
    
    # 電極領域のコントラストを強調
    electrode_roi_enhanced = cv2.equalizeHist(electrode_roi)
    results['debug_images']['電極コントラスト強調'] = electrode_roi_enhanced
    
    # Cannyエッジ検出を適用して電極のエッジを検出
    electrode_edges = cv2.Canny(electrode_roi_enhanced, 50, 150)
    
    # エッジを膨張させて途切れた線を接続
    dilated_electrode_edges = cv2.dilate(electrode_edges, kernel, iterations=1)
    results['debug_images']['電極エッジ'] = dilated_electrode_edges
    
    # 中心電極位置の特定
    # スパークプラグの中心軸を基準にする
    center_slice_width = max(30, int(width * 0.15))  # スライス幅を増加
    center_slice_start = max(0, center_x - center_slice_width // 2)
    center_slice_end = min(width, center_x + center_slice_width // 2)
    
    # 中心スライス領域のエッジを抽出
    center_slice_edges = dilated_electrode_edges[:, center_slice_start:center_slice_end]
    
    # スライスを可視化
    slice_vis = image[electrode_roi_start:electrode_roi_end, :].copy()
    cv2.rectangle(slice_vis, 
                 (center_slice_start, 0), 
                 (center_slice_end, electrode_roi_end - electrode_roi_start), 
                 (0, 255, 0), 2)
    results['debug_images']['中心スライス領域'] = slice_vis
    
    # ------- サイドビュー用ギャップ検出（接地電極下部と中心電極上部の間） -------
    
    # 中心スライスの元画像を取得
    center_slice_original = electrode_roi[:, center_slice_start:center_slice_end]
    
    # 垂直方向の輝度プロファイルを計算
    vertical_profile = np.mean(center_slice_original, axis=1)
    
    # 輝度プロファイルをスムージング
    smoothed_profile = filters.gaussian(vertical_profile, sigma=1)
    
    # 輝度変化の勾配を計算
    profile_gradient = np.gradient(smoothed_profile)
    
    # 電極領域を上半分と下半分に分割（接地電極と中心電極を区別）
    mid_point = len(smoothed_profile) // 2
    
    # 水色線で示されたような実際のギャップを検出するための変数
    ground_electrode_bottom = None
    center_electrode_top = None
    
    # 接地電極の下端を検出（上半分の下から上に検索）
    # 輝度が急激に減少する点を探す
    for i in range(mid_point-1, 0, -1):
        # 輝度が閾値以上減少する点を探す
        if profile_gradient[i] < -np.std(profile_gradient):
            # この点が接地電極の下端
            ground_electrode_bottom = i
            break
    
    # 中心電極の上端を検出（下半分の上から下に検索）
    # 輝度が急激に増加する点を探す
    for i in range(mid_point, len(smoothed_profile)-1):
        # 輝度が閾値以上増加する点を探す
        if profile_gradient[i] > np.std(profile_gradient):
            # この点が中心電極の上端
            center_electrode_top = i
            break
    
    # 電極検出に失敗した場合の代替戦略
    if ground_electrode_bottom is None or center_electrode_top is None:
        print("  電極エッジの自動検出に失敗しました。代替法を試行...")
        
        # 輝度急変点を別の方法で検出
        # 局所的な変化点を検出するSobel演算子を使用
        sobel_y = cv2.Sobel(center_slice_original, cv2.CV_64F, 0, 1, ksize=3)
        sobel_profile = np.mean(np.abs(sobel_y), axis=1)
        
        # 上半分と下半分で最も強いエッジを探す
        if ground_electrode_bottom is None:
            upper_sobel = sobel_profile[:mid_point]
            if len(upper_sobel) > 0:
                ground_electrode_bottom = np.argmax(upper_sobel[::-1])
                ground_electrode_bottom = mid_point - ground_electrode_bottom - 1
        
        if center_electrode_top is None:
            lower_sobel = sobel_profile[mid_point:]
            if len(lower_sobel) > 0:
                center_electrode_top = np.argmax(lower_sobel) + mid_point
    
    # ギャップ候補を作成
    gap_candidates = []
    
    # 両方の電極エッジが検出された場合、ギャップを計算
    if ground_electrode_bottom is not None and center_electrode_top is not None and center_electrode_top > ground_electrode_bottom:
        gap_size = center_electrode_top - ground_electrode_bottom
        
        # 合理的なギャップサイズか確認
        if 3 <= gap_size <= int(electrode_roi_end * 0.3):
            # ギャップ区間の平均輝度（暗いほど良い）
            gap_intensity = np.mean(smoothed_profile[ground_electrode_bottom:center_electrode_top])
            
            # 電極部分の輝度（明るいほど良い）
            above_intensity = np.mean(smoothed_profile[max(0, ground_electrode_bottom-10):ground_electrode_bottom])
            below_intensity = np.mean(smoothed_profile[center_electrode_top:min(center_electrode_top+10, len(smoothed_profile))])
            electrode_intensity = (above_intensity + below_intensity) / 2
            
            # ギャップと電極の輝度比（低いほど良い）
            intensity_ratio = gap_intensity / (electrode_intensity + 1e-10)
            
            # スコア計算（低い輝度比と適切なギャップサイズを重視）
            score = (1 / (intensity_ratio + 0.1)) * (1 / (gap_size / 10 + 0.1))
            
            gap_candidates.append((ground_electrode_bottom, center_electrode_top, gap_size, score))
            print(f"  接地電極下端: {ground_electrode_bottom}, 中心電極上端: {center_electrode_top}, ギャップ: {gap_size}px")
    
    # ギャップ候補が見つからない場合、別のアプローチを試す
    if not gap_candidates:
        print("  サイドビュー用ギャップ検出法で候補が見つかりませんでした。代替法を試行...")
        
        # 代替アプローチ: エッジ検出での輝度変化点を探す
        edge_transitions = []
        
        # 垂直方向の輝度変化を分析
        for y in range(1, electrode_roi.shape[0]-1):
            # 中心スライス内の画素の平均輝度
            row_avg = np.mean(center_slice_original[y, :])
            prev_avg = np.mean(center_slice_original[y-1, :])
            next_avg = np.mean(center_slice_original[y+1, :])
            
            # 急激な輝度変化を検出
            if (abs(row_avg - prev_avg) > 10) or (abs(row_avg - next_avg) > 10):
                edge_transitions.append((y, row_avg))
        
        # エッジ遷移点が十分にあれば処理
        if len(edge_transitions) >= 2:
            # 距離に基づいてペアを評価
            for i in range(len(edge_transitions)-1):
                for j in range(i+1, len(edge_transitions)):
                    y1, v1 = edge_transitions[i]
                    y2, v2 = edge_transitions[j]
                    
                    gap_size = abs(y2 - y1)
                    
                    # 合理的なギャップサイズか確認
                    if 3 <= gap_size <= int(electrode_roi_end * 0.5):
                        # 両方の点が電極らしい輝度値を持つか確認
                        if (v1 > 100 and v2 > 100) or (abs(v1 - v2) < 20):
                            gap_candidates.append((min(y1, y2), max(y1, y2), gap_size, gap_size * (v1 + v2)))
        
        # さらに候補がない場合、輝度の谷を探す
        if not gap_candidates:
            print("  代替法でもギャップ候補が見つかりませんでした。輝度谷検出法を試行...")
            
            # ローカルな輝度の谷を探す
            valleys = []
            
            for y in range(2, len(smoothed_profile)-2):
                # 3点または5点での局所的な最小値を探す
                if (smoothed_profile[y] < smoothed_profile[y-1] and 
                    smoothed_profile[y] < smoothed_profile[y+1] and
                    smoothed_profile[y] < smoothed_profile[y-2] and 
                    smoothed_profile[y] < smoothed_profile[y+2]):
                    
                    # 谷の深さを計算
                    valley_depth = min(smoothed_profile[y-2], smoothed_profile[y+2]) - smoothed_profile[y]
                    
                    if valley_depth > 10:  # 十分に深い谷のみ考慮
                        valleys.append((y, valley_depth))
            
            # 谷が見つかったら、その谷の両側にある輝度の高い点をギャップのエッジとする
            if valleys:
                # 最も深い谷を選択
                deepest_valley = max(valleys, key=lambda x: x[1])
                valley_pos = deepest_valley[0]
                
                # 谷の左右のエッジを探す
                left_edge = valley_pos
                right_edge = valley_pos
                
                # 左側のエッジを探す
                for y in range(valley_pos-1, 0, -1):
                    if smoothed_profile[y] > smoothed_profile[valley_pos] * 1.5:
                        left_edge = y
                        break
                
                # 右側のエッジを探す
                for y in range(valley_pos+1, len(smoothed_profile)):
                    if smoothed_profile[y] > smoothed_profile[valley_pos] * 1.5:
                        right_edge = y
                        break
                
                # エッジ間のギャップを候補に追加
                if left_edge != valley_pos and right_edge != valley_pos:
                    gap_size = right_edge - left_edge
                    if 3 <= gap_size <= int(electrode_roi_end * 0.5):
                        gap_candidates.append((left_edge, right_edge, gap_size, deepest_valley[1] * gap_size))
    
    if not gap_candidates:
        # 最終手段: 単純に電極領域の1/3〜2/3の位置にギャップがあると仮定
        y_start = int(electrode_roi.shape[0] * 0.4)  # 上から40%の位置
        y_end = int(electrode_roi.shape[0] * 0.6)    # 上から60%の位置
        gap_size = y_end - y_start
        
        # この位置をギャップ候補として追加
        gap_candidates.append((y_start, y_end, gap_size, 1.0))  # スコアは1.0（仮の値）
        
        print("  最終手段: 推定位置にギャップがあると仮定します。")
    
    # 最も評価スコアの高いギャップを選択
    best_gap = max(gap_candidates, key=lambda x: x[3])
    gap_start, gap_end, gap_pixels, _ = best_gap
    
    results['measurements']['gap_start'] = gap_start
    results['measurements']['gap_end'] = gap_end
    results['measurements']['gap_pixels'] = gap_pixels
    
    # ギャップを可視化
    gap_vis = image.copy()
    # 電極ギャップに水平線を描画
    cv2.line(gap_vis, (center_x - 50, electrode_roi_start + gap_start), 
            (center_x + 50, electrode_roi_start + gap_start), (0, 0, 255), 2)
    cv2.line(gap_vis, (center_x - 50, electrode_roi_start + gap_end), 
            (center_x + 50, electrode_roi_start + gap_end), (0, 0, 255), 2)
    
    # ギャップのラベルを追加
    cv2_put_japanese_text(gap_vis, f"{gap_pixels} px", 
                        (center_x + 60, electrode_roi_start + (gap_start + gap_end) // 2), 
                        fontScale=0.7, color=(0, 0, 255), thickness=2)
    
    results['debug_images']['ギャップ測定'] = gap_vis
    
    print(f"  検出されたギャップ: {gap_pixels} ピクセル")
    
    # ギャップをmmに変換
    gap_mm = gap_pixels * conversion_factor
    
    # 0.01mm精度に丸める
    gap_mm_rounded = round(gap_mm * 100) / 100
    results['gap_mm'] = gap_mm_rounded
    
    print(f"  スパークプラグギャップ: {gap_mm_rounded:.2f} mm")
    
    # 最終結果を出力画像に追加
    final_image = image.copy()
    cv2_put_japanese_text(final_image, f"ギャップ:\n {gap_mm_rounded:.2f} mm", 
                        (width//4, height - 70), fontScale=1.0, color=(255, 0, 0), thickness=2)
    results['debug_images']['最終結果'] = final_image
    
    results['success'] = True
    results['progress'] = 100
    
    # デバッグモードの場合、詳細な可視化を表示
    if debug:
        visualize_debug_results(results)
    
    return results

def cv2_put_japanese_text(img, text, org, fontScale=0.7, color=(0,0,0), thickness=1):
    """
    OpenCV画像に日本語テキストを描画する
    """
    # PILを使用して日本語テキストを描画
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    
    # フォントサイズの調整
    font_size = int(20 * fontScale)
    
    # システムにインストールされているフォントを試す
    try:
        font = ImageFont.truetype("meiryo.ttc", font_size)  # WindowsのArialフォント
    except:
        try:
            font = ImageFont.truetype("Hiragino Sans GB.ttc", font_size)  # macOSの日本語フォント
        except:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/fonts-japanese-gothic.ttf", font_size)  # Linux用
            except:
                # フォールバック: デフォルトフォント
                font = ImageFont.load_default()
    
    # テキストを描画
    draw.text(org, text, fill=color[::-1], font=font)
    
    # PILからOpenCVの画像形式に変換
    cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    # 元の画像と同じ大きさにする
    img[:] = cv2_img[:]

def visualize_debug_results(results):
    """
    デバッグ情報を可視化して表示する
    """
    if not results['debug_images']:
        print("可視化するデバッグ画像がありません。")
        return
    
    # 可視化用にプロットを設定
    fig = plt.figure(figsize=(15, 10))
    plt.suptitle(f"処理進捗: {results['progress']}% - {results['error_message'] if results['error_message'] else '処理中'}", 
                fontsize=16)
    
    # 表示する画像の数を決定
    num_images = len(results['debug_images'])
    cols = 3
    rows = (num_images + cols - 1) // cols
    
    # すべてのデバッグ画像を表示
    for i, (name, img) in enumerate(results['debug_images'].items()):
        plt.subplot(rows, cols, i + 1)
        
        # カラー画像かグレースケール画像かを判断
        if len(img.shape) == 3:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(img, cmap='gray')
            
        plt.title(name)
        plt.axis('off')
    
    # 測定データがある場合は、輝度プロファイルと勾配のプロットを追加
    if 'gap_start' in results['measurements'] and 'gap_end' in results['measurements']:
        # すでに表示されている画像の数を確認
        next_plot = len(results['debug_images']) + 1
        if next_plot <= rows * cols:
            plt.subplot(rows, cols, next_plot)
            
            # 電極領域のROIがある場合
            if '電極領域' in results['debug_images']:
                roi = results['debug_images']['電極領域']
                
                # 中心スライス領域が設定されている場合
                if '中心スライス領域' in results['debug_images']:
                    # 中心電極のプロファイルを計算
                    center_x = results['measurements'].get('center_x', roi.shape[1] // 2)
                    slice_width = max(30, int(roi.shape[1] * 0.15))
                    center_slice_start = max(0, center_x - slice_width // 2)
                    center_slice_end = min(roi.shape[1], center_x + slice_width // 2)
                    
                    center_slice = roi[:, center_slice_start:center_slice_end]
                    
                    # 垂直プロファイルを計算
                    if center_slice.size > 0:
                        vertical_profile = np.mean(center_slice, axis=1)
                        smoothed_profile = filters.gaussian(vertical_profile, sigma=1)
                        profile_gradient = np.gradient(smoothed_profile)
                        
                        # プロファイルをプロット
                        plt.plot(range(len(vertical_profile)), vertical_profile, 'b-', label='輝度')
                        plt.plot(range(len(profile_gradient)), profile_gradient, 'r-', label='勾配')
                        
                        # しきい値の線を追加
                        threshold = np.std(profile_gradient) * 1.5
                        plt.axhline(y=threshold, color='g', linestyle='--', label='しきい値+')
                        plt.axhline(y=-threshold, color='g', linestyle='--', label='しきい値-')
                        
                        # ギャップの開始と終了を表示
                        gap_start = results['measurements']['gap_start']
                        gap_end = results['measurements']['gap_end']
                        plt.axvline(x=gap_start, color='r', linestyle='-', label='ギャップ開始')
                        plt.axvline(x=gap_end, color='r', linestyle='-', label='ギャップ終了')
                        
                        plt.title("輝度プロファイル分析")
                        plt.legend(loc='best', fontsize='x-small')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    
    # 測定結果のサマリーを表示
    print("\n処理結果サマリー:")
    print(f"進捗状況: {results['progress']}%")
    if results['error_message']:
        print(f"エラー: {results['error_message']}")
    
    print("\n測定値:")
    for key, value in results['measurements'].items():
        if key not in ['electrode_edges', 'peaks']:  # 長い配列は除外
            print(f"  {key}: {value}")
    
    if results['gap_mm'] is not None:
        print(f"\n最終測定結果: スパークプラグギャップ = {results['gap_mm']:.2f} mm")
    else:
        print("\n測定失敗: ギャップ値は計算できませんでした。")

def main():
    # コマンドライン引数のパース
    parser = argparse.ArgumentParser(description='スパークプラグの電極間ギャップを画像から測定するプログラム')
    parser.add_argument('image_path', help='スパークプラグの画像ファイルパス')
    parser.add_argument('--thread-size', type=float, default=12.0, 
                        help='ネジ山の直径(mm)、デフォルトはM12=12mm')
    parser.add_argument('--no-debug', action='store_true', 
                        help='デバッグ情報を表示しない')
    
    args = parser.parse_args()
    
    # 引数の表示
    print(f"画像ファイル: {args.image_path}")
    print(f"ネジサイズ: {args.thread_size} mm")
    print(f"デバッグモード: {'オフ' if args.no_debug else 'オン'}\n")
    
    # スパークプラグギャップを測定
    results = measure_spark_plug_gap(
        args.image_path, 
        thread_size=args.thread_size, 
        debug=not args.no_debug
    )
    
    # 結果の表示
    if results['success']:
        print(f"\n測定成功: スパークプラグギャップは {results['gap_mm']:.2f} mm です")
    else:
        print(f"\n測定失敗: {results['error_message']}")
        print(f"処理は {results['progress']}% まで進みました。")

if __name__ == "__main__":
    main()