# 앱을 인터넷에 올리기 (Streamlit Community Cloud, 무료)

1. https://share.streamlit.io 에 GitHub 계정으로 로그인한다.
2. **Create app → Deploy a public app from GitHub**를 누른다.
3. 아래처럼 채운다.
   - Repository: 이 저장소 (예: `내아이디/MacroPath`)
   - Branch: `main`
   - Main file path: `apps/macropath_platform.py`
   - App URL: 원하는 주소 (예: `macropath`)
4. **Advanced settings**에서 Python 버전을 **3.11**로 고른다 (M4 모델을 만든 PC와 같은 버전).
5. **Deploy**를 누르면 몇 분 뒤 앱이 열린다. 주소를 README 맨 위에 적어 두면 된다.

- 패키지는 `apps/requirements.txt`(앱 전용, 버전 고정)를 쓴다. torch 없이 돈다: 앱의 M4는 TF-IDF 모델이다.
- 앱이 한동안 쓰이지 않으면 잠든다. 다시 열면 1분 정도 뒤 깨어난다.
- 코드를 고쳐 GitHub에 올리면 앱이 자동으로 다시 배포된다.

## 두 번째 앱: 신경망 버전 (선택)

문장 분석기에서 M4를 **Transformer+MLM(신경망)** 으로 바꿔 보거나 TF-IDF와 나란히 비교할 수 있는 앱이다.
본 앱과 코드는 같고, 패키지에 PyTorch(CPU)가 더 들어간다. 본 앱은 그대로 둔다.

1. https://share.streamlit.io → **Create app → Deploy a public app from GitHub**
2. Repository `pjw23231/MacroPath`, Branch `main`
3. Main file path: **`app_nn/streamlit_app.py`** (이 폴더의 `requirements.txt`를 읽는다)
4. App URL: 아무 이름 (지금 배포된 주소: https://macropath-mihhwhdu7w6qscghbfxkhl.streamlit.app)
5. **Advanced settings**에서 Python **3.11**
6. **Deploy**. PyTorch 설치 때문에 첫 배포는 본 앱보다 오래 걸린다(수 분).

- 신경망 모델: `experiments_m4_export/transformer_bpe_mlm_s42/` (가중치·BPE 토크나이저 포함)
- 인과 그래프·시나리오·앱 기본 M4는 본 앱과 같다 (검증셋으로 고른 TF-IDF).
- 무료 서버 메모리가 모자라면 앱이 멈출 수 있다. 그때는 본 앱(TF-IDF)을 쓴다.
