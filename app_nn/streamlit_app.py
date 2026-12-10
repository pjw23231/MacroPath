"""MacroPath 신경망 버전 (두 번째 온라인 앱).

본 앱(apps/macropath_platform.py)을 그대로 실행한다. 이 폴더의 requirements.txt에 PyTorch가 있어서,
문장 분석기의 'M4 모델'에서 Transformer+MLM(신경망)을 고르거나 두 모델을 나란히 볼 수 있다.
인과 그래프·시나리오·앱 기본 M4는 본 앱과 같다 (검증셋으로 고른 TF-IDF).
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[1] / "apps" / "macropath_platform.py"), run_name="__main__")
