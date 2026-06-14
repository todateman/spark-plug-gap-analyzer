#!/usr/bin/env python3
"""
カメラ機能の簡易テスト - GUI機能なし
"""
import os
import cv2
import time

# Qt無効化
os.environ['QT_QPA_PLATFORM'] = 'minimal'

def test_camera():
    print("カメラテストを開始...")
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("カメラを開けませんでした")
            return False
        
        print("カメラを開きました。5秒後にキャプチャします...")
        time.sleep(5)
        
        ret, frame = cap.read()
        if ret:
            # 画像を保存
            cv2.imwrite("camera_test.jpg", frame)
            print("画像をcamera_test.jpgに保存しました")
            print(f"画像サイズ: {frame.shape}")
        else:
            print("フレームの読み取りに失敗")
        
        cap.release()
        return ret
        
    except Exception as e:
        print(f"エラー: {e}")
        return False

if __name__ == "__main__":
    test_camera()