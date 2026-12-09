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
