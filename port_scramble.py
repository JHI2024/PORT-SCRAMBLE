# %% 
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import plotly.express as px
import yfinance as yf
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, set_link_color_palette
from scipy.spatial.distance import squareform
import datetime



# ----------------------------------------------------------------
# 데이터 업로드 및 전처리 함수
# ----------------------------------------------------------------
def combine_csv_data_st(uploaded_files):
    """
    업로드 된 각 종목의 수익률 데이터르 하나로 합침
    출력: 입력 받은 여러 종목들의 일일 수익률 데이터를 하나로 합친 dataframe
    """
    combined_df = pd.DataFrame()

    for uploaded_file in uploaded_files:
        df = pd.read_csv(uploaded_file)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date')
        column_name = uploaded_file.name.split('.')[0]
        # 'Change %' 컬럼 처리
        daily_returns_data = df['Change %'].str.rstrip('%').astype('float') / 100
        if combined_df.empty:
            combined_df = daily_returns_data.to_frame(name=column_name)
        else:
            combined_df[column_name] = daily_returns_data
    combined_df = combined_df.sort_index(ascending=True)
    combined_df = combined_df.dropna()                                                                                                                                              
    return combined_df


# ----------------------------------------------------------------
# 기초 통계량(수익률, 공분산, 상관계수) 계산 함수
# ----------------------------------------------------------------
def get_return_cov(com_df):
    """
    일일 수익률 데이터를 기반으로 연간 수익률, 공분산 행렬, 상관계수 행렬을 계산
    출력: 종목별 연간 수익률, 공분산 행렬, 상관계수 행렬(각각 dataframe)
    """
    daily_returns = com_df.mean()
    annual_returns=daily_returns*252
    cov_matrix=com_df.cov()*252
    corr_matrix=com_df.corr()
    
    return annual_returns, cov_matrix, corr_matrix



####---------------------------------------------------------------- DIVERSIFICATION OPT ---------------------------------------------------------------- ####
# ----------------------------------------------------------------
# 계층적 클러스터링 및 그룹 분할 함수
# ----------------------------------------------------------------
def perform_clustering(corr_matrix, distance_threshold=1.18, max_k=6):
    """
    상관계수 행렬을 바탕으로 계층적 클러스터링을 수행 
    출력: 세 가지 경우 중 하나로 나눠진 그룹 클러스터링 결과 및 그룹 개수
    """

    ##상관계수를 거리 척도로 변환 및 클러스터링
    distance=np.sqrt(2*(1-corr_matrix))
    condensed_dist = squareform(distance)
    Z = linkage(condensed_dist, method='ward') 

    ##조건에 따른 그룹 나누기
    clusters = fcluster(Z, t=distance_threshold, criterion='distance')
    num_k = len(np.unique(clusters))
    #시장이 너무 파편화되어 그룹이 6개 초과로 나올 때
    if num_k > max_k:
        clusters = fcluster(Z, t=max_k, criterion='maxclust')
        num_k = max_k
    ##어떤 종목이 몇 번 그룹에 들어갔는지 데이터프레임으로 출력
    clustering_result = pd.DataFrame({
        'Group': clusters
    }, index=corr_matrix.index).sort_values(by='Group')
    return clustering_result, num_k, Z

# ----------------------------------------------------------------
# 그룹별 대표 종목 선정 함수 (샤프지수 기준)
# ----------------------------------------------------------------
def select_representative_tickers(clustering_result, annual_return, cov_matrix, num_k, rf_rate):
    """
    각 그룹에서 샤프 지수가 가장 높은 대표 종목을 선정
    출력: 선정된 그룹 별 대표 종목 이름
    """
    selected_tickers = []

    for i in range(1, num_k + 1):
        group_members = clustering_result[clustering_result['Group'] == i].index.tolist()
        group_returns = annual_return[group_members]
        group_std = np.sqrt(np.diag(cov_matrix.loc[group_members, group_members]))
        
        # 개별 샤프지수 계산
        group_sharpe = (group_returns - rf_rate) / group_std
        best_ticker = group_sharpe.idxmax()
        selected_tickers.append(best_ticker)

    return selected_tickers


# ----------------------------------------------------------------
# 리스크 패리티 최적화 함수
# ----------------------------------------------------------------

def optimize_risk_parity(selected_tickers, cov_matrix):
    """
    선정된 종목들을 대상으로 리스크 패리티(Risk Parity) 비중을 최적화
    최적화 목표: 포폴 내 모든 종목의 RC가 같아지도록 만드는 것(=포폴 변동성/종목 개수)
    출력: 최적화를 거친 종목 별 포폴의 비중
    """

    sub_cov = cov_matrix.loc[selected_tickers, selected_tickers]
    n_assets = len(selected_tickers)
        
    def risk_parity_objective(weights, cov):
        """
        최적화 진행할 목적함수 정의
        출력: 종목 별(RC_i-target_risk)^2의 합
        """
      
        # 포트폴리오의 총 변동성 (표준편차)
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov, weights)))
        
        # 각 종목의 Risk Contribution(RC) 계산
            # -Marginal risk(MR)이란 특정 종목 비중 조금 늘렸을 때 포폴의 std가 얼마나 변하는지 나타내는 지표
            # -곧,MR은 포폴 std를 w_i로 미분한 값(정리하면 아래처럼 식이 나옴)
            # -이렇게 구한 MR에 실제 종목이 차지하는 비중 곱해서 해당 종목이 전체 포폴의 위험도에 기여하는 정도(RC) 산출
            # -곧, RC=MR*weight
        marginal_risk = np.dot(cov, weights) / portfolio_std
            
        risk_contribution = weights * marginal_risk 

        # 최적화를 통해 도달하려는 종목별 목표 리스크=포폴 전체 변동성/종목 개수
        target_risk = portfolio_std / len(weights)
        
        # 각 자산의 실제 위험 기여도와 목표치의 차이의 제곱합을 출력
            # -최적화를 통해 0으로 만드는 게 목표
            # -곧, 모든 종목이 동일한 위험(1 / N)을 부담하는 게 목표
        return np.sum(np.square(risk_contribution - target_risk))
    
    # 제약조건 및 초기값
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0})
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    initial_weights = [1.0 / n_assets] * n_assets
    
    # 수치 최적화 실행
    result = minimize(
        risk_parity_objective, 
        initial_weights, 
        args=(sub_cov,), 
        method='SLSQP', 
        bounds=bounds, 
        constraints=constraints
    )
    final_weights = pd.Series(result.x, index=selected_tickers)

    return final_weights

####---------------------------------------------------------------- MAXIMIZING RETURN OPT ---------------------------------------------------------------- ####

# ----------------------------------------------------------------
# 최대 샤프지수 최적화 함수
# ----------------------------------------------------------------

def optimize_max_sharpe(com_df, annual_returns, cov_matrix, rf_rate, max_weight):
    """
    20개 종목 전체를 대상으로 샤프 지수를 극대화하는 포트폴리오 비중 산출 (클러스터링을 거치지 않고 모든 종목의 기회비용 탐색)
    출력: 최적화된 종목별 비중
    """
    tickers = com_df.columns.tolist()
    num_assets = len(tickers)

    def objective_sharpe(weights, ann_ret, cov_mat, rf):
        """
        최적화 진행할 목적함수 정의(샤프 지수 음수화하여 최소화 문제로 변경)
        출력: -포트폴리오의 샤프지수
        """
        p_return = np.dot(weights, ann_ret)
        p_std = np.sqrt(np.dot(weights.T, np.dot(cov_mat, weights)))
        sharpe = (p_return - rf) / p_std
        return -sharpe

    # 초기 비중 (균등 배분)
    init_weights = np.array([1 / num_assets] * num_assets)
    
    # 제약 조건: 모든 비중의 합 = 1
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0})
    
    # 범위 설정: 공매도 금지(0) 및 개별 종목 최대 비중 제한(max_weight)
    bounds = tuple((0.0, max_weight) for _ in range(num_assets))
    
    # 수치 최적화 실행 (SLSQP 알고리즘)
    result = minimize(
        objective_sharpe, 
        init_weights, 
        args=(annual_returns.values, cov_matrix.values, rf_rate), 
        method='SLSQP', 
        bounds=bounds, 
        constraints=constraints
    )
        
    final_weights = pd.Series(result.x, index=tickers)
    
    final_weights = final_weights[final_weights > 0.001]
    
    return final_weights


####---------------------------------------------------------------- FINAL RESULTS---------------------------------------------------------------- ####

# ----------------------------------------------------------------
# 최종 포트폴리오 분석 함수
# ----------------------------------------------------------------
def get_portfolio_stats(weights, annual_returns, cov_matrix, rf_rate):
    """
    완성된 포트폴리오의 예상 수익률, 변동성, 샤프지수를 계산
    출력: 포트폴리오 예상 수익률, 변동성(표준편차), 샤프지수
    """
    # 비중이 있는 종목들만 필터링
    active_tickers = weights.index.tolist()
    w = weights.values
    
    sub_ret = annual_returns[active_tickers].values
    sub_cov = cov_matrix.loc[active_tickers, active_tickers].values
    
    p_ret = np.dot(w, sub_ret)
    p_std = np.sqrt(np.dot(w.T, np.dot(sub_cov, w)))
    sharpe = (p_ret - rf_rate) / p_std
    
    return p_ret, p_std, sharpe


def run_out_of_sample_backtest(final_weights, oos_df):
    """
    구해진 비중을 바탕으로 과거 일별 누적 수익률(자산 곡선)을 시뮬레이션
    출력: 일별 포트폴리오, 벤치마크의 누적 수익률, 연간 수익률, 연간 변동성, 최대 낙폭(MDD)
    """

    active_tickers = final_weights.index.tolist()
    
    missing = [ticker for ticker in active_tickers if ticker not in oos_df.columns]
    if missing:
        st.error(f"OOS 데이터에 다음 종목이 누락되었습니다: {missing}")
        return None, None, None, None
        
    sub_df = oos_df[active_tickers]
    w = final_weights.values
    
    # 일별 포트폴리오 수익률 계산
    daily_portfolio_return = sub_df.dot(w)
    
    # 연화 수익률 (Geometric Mean 기반)
    wealth_index = (1 + daily_portfolio_return).cumprod()
    total_return = wealth_index.iloc[-1] - 1

    # 투자 일수를 기반으로 연간 수익률 환산(이때는 기하평균; 252영업일 기준)
    n_days = len(daily_portfolio_return)
    ann_return = (1 + total_return) ** (252 / n_days) - 1
    
    # 연화 변동성 (일별 표준편차 * sqrt(252))
    ann_std = daily_portfolio_return.std() * np.sqrt(252)
    
    # MDD 계산
    previous_peaks = wealth_index.cummax()
    drawdowns = (wealth_index - previous_peaks) / previous_peaks
    mdd = drawdowns.min()
    
    # 벤치마크 데이터 가져오기 (OOS 기간에 맞춰 슬라이싱)
    start_date = oos_df.index[0].strftime('%Y-%m-%d')
    end_date = oos_df.index[-1].strftime('%Y-%m-%d')
    
    # KOSPI 200: ^KS200, S&P 500: ^GSPC
    bm_tickers = ["^KS200", "^GSPC"]
    bm_data = yf.download(bm_tickers, start=start_date, end=end_date, progress=False)['Close']
    
    # 누적 수익률(시작점=1.0)로 변환
    bm_wealth = (1 + bm_data.pct_change().dropna()).cumprod()
    
    combined_wealth = bm_wealth.copy()
    combined_wealth['내 포트폴리오'] = wealth_index
    combined_wealth.rename(columns={'^KS200': 'KOSPI 200', '^GSPC': 'S&P 500'}, inplace=True)
    combined_wealth = combined_wealth.dropna()
    
    return combined_wealth, ann_return, ann_std, mdd


####---------------------------------------------------------------- APP DESIGN ---------------------------------------------------------------- ####

# ----------------------------------------------------------------
# 앱 접속 시 디자인 설정
# ----------------------------------------------------------------
# 페이지 설정
page_icon = Image.open("port_scramble.png")
st.set_page_config(page_title="Port Scramble", page_icon=page_icon, layout="wide")
st.logo("port_scramble.png", size="large")
set_link_color_palette(['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51', '#8ab17d'])

# 계란 컨셉 CSS 주입 (배경: 연한 노랑 / 사이드바: 진한 노랑)
st.markdown("""
    <style>
    /* 전체 배경색 (연한 계란색) */
    .stApp {
        background-color: #FFFDE7;
    }
    /* 사이드바 배경색 (진한 노른자색) */
    [data-testid="stSidebar"] {
        background-color: #FFF176;
    }
    /* 사이드바 내부 글자색 및 컴포넌트 가독성 조절 */
    [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label {
        color: #3E2723 !important;
        font-weight: bold;
    }
    /* 메트릭(결과 수치) 박스 디자인 예쁘게 */
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        color: #E65100;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Port Scramble: 나만의 포트폴리오 요리하기")
st.markdown("##### 여러 개의 종목 중 3~6개의 종목만 골라 최적의 포트폴리오를 만들어 드립니다.")
col_logo_l, col_logo_c, col_logo_r = st.columns([1, 2, 1])
with col_logo_c:
    main_logo = Image.open("SCRAMBLE.png")
    st.image(main_logo, use_container_width=True)

with st.expander("🤔 Port Scramble은 무엇을 위한 앱일까요? (목적 및 Flow chart 자세히 보기)", expanded=False):
    st.markdown("""
        **Port Scramble은 투자금이 많지 않은데 적당한 분산투자는 하고 싶은 개인투자자를 위한 포트폴리오 구축 앱입니다.**
                
        1. **종목 수 범위 지정:** 과도한 투자금 분산을 방지하고자 종목 개수는 3~6개로 제한합니다(분산투자형 기준).
        2. **성향에 따른 알고리즘 선택:** 사용자는 분산 효과와 수익률 중 어떤 것을 더 추구하는지에 따라 알고리즘을 선택할 수 있습니다.         
        3. **구축과 검증 기간 분리:** 입력한 기간의 데이터를 70%, 30%로 나눠서 각각 포트폴리오 구축과 실제 성능 평가에 사용합니다.

        전체 분석 및 포트폴리오 구축 과정은 아래 flow chart와 같습니다.          

    """)
    
    flow_logo = Image.open("port_scramble_flowchart.png") 
    st.image(flow_logo, use_container_width=True)


# ----------------------------------------------------------------
# STREAMLIT UI 영역-기본 세팅
# ----------------------------------------------------------------

# 앱이 처음 켜질 때 실행되어 저장 공간 생성
if 'com_df' not in st.session_state:
    st.session_state.com_df = None

# 1. 데이터 입력 및 설정 (사이드바)
with st.sidebar:
    st.header("원하는 재료 선택🥚")
    
    input_mode = st.radio(
        "재료를 어떻게 가져올까요?",
        ["종목 코드 직접 입력 (모바일 접속 시 추천)", "CSV 파일 업로드 (PC 접속 시 추천)"],
        horizontal=True,
        index=0
    )

    # 폼(Form)을 사용하여 버튼을 누르기 전까지 실행 차단
    with st.form("input_form"):
        uploaded_files = None
        user_tickers_str = ""
        
        if input_mode == "CSV 파일 업로드":
            uploaded_files = st.file_uploader(
                "CSV 파일들을 선택하세요", 
                type="csv", 
                accept_multiple_files=True
            )
        else:
            user_tickers_str = st.text_input(
                "종목 코드 입력 (쉼표 구분)", 
                placeholder="예: NVDA, MSFT, 005930.KS"
            )
            today = datetime.date.today()
            one_year_ago = today - datetime.timedelta(days=365)
            start_date = st.date_input("분석 시작일", one_year_ago)
            end_date = st.date_input("분석 종료일", today)

        rf_rate = st.slider("무위험 수익률(RF)", 0.0, 0.10, 0.03, 0.01)
        
        # 이 버튼을 눌러야 이후 과정 실행
        submit_button = st.form_submit_button("🍳 요리 시작")


# ----------------------------------------------------------------
#  STREAMLIT UI 영역-파일 업로드부터 데이터프레임 생성까지
# ----------------------------------------------------------------

#com_df = None
if submit_button:
    # 모드 1: CSV 파일 업로드
    if input_mode == "CSV 파일 업로드":
        if not uploaded_files or len(uploaded_files) <= 2:
            st.error("분석을 위해 최소 3개 이상의 CSV 파일을 올려주세요.")
        else:
            try:
                st.session_state.com_df = combine_csv_data_st(uploaded_files)

            except Exception as e:
                st.error(f"CSV 처리 중 오류: {e}")

    # 모드 2: 종목 코드 직접 입력
    else:
        ticker_list = [t.strip().upper() for t in user_tickers_str.split(',') if t.strip()]
        if len(ticker_list) <= 2:
            st.error("분석을 위해 최소 3개 이상의 종목 코드를 입력해 주세요.")
        else:
            try:
                with st.spinner('Yahoo Finance에서 데이터를 가져오는 중...'):
                    # 1. 데이터 다운로드
                    raw_data = yf.download(ticker_list, start=start_date, end=end_date, progress=False)

                    if raw_data.empty:
                        st.error("데이터를 불러오지 못했습니다. 종목 코드와 기간을 확인하세요.")
                    else:
                        # MultiIndex에서 'Close(종가)' 열만 추출
                        # raw_data['Close']를 하면 상위 레벨인 'Price'가 날아가고 종목명만 남습니다.
                        if 'Close' in raw_data.columns:
                            price_df = raw_data['Close']
                        elif 'Adj Close' in raw_data.columns:
                            price_df = raw_data['Adj Close']
                        else:
                            st.error("가져온 데이터에 'Close' 열이 없습니다.")
                            price_df = None

                        if price_df is not None:

                            # 수익률(Return) 데이터프레임 생성
                            st.session_state.com_df= price_df.pct_change().dropna()

                            # 만약 데이터가 모두 NaN이면 시장이 겹치지 않는 것
                            if st.session_state.com_df.empty:
                                st.error("선택한 기간 동안 종목 간 공통 거래일이 없습니다.")
                                com_df = None

            except Exception as e:
                st.error(f"데이터 처리 중 오류 발생: {e}")

# ----------------------------------------------------------------
# STREAMLIT UI 영역-포트폴리오 구축 및 백테스팅 진행 
# ----------------------------------------------------------------
if st.session_state.com_df is not None:
    com_df = st.session_state.com_df
    
    try:
        split_ratio = 0.7
        split_idx = int(len(com_df) * split_ratio)
        # 최적화에 사용될 과거 데이터 (70%)
        ins_df = com_df.iloc[:split_idx]
        # 백테스트에만 사용될 미래 데이터 (30%)
        oos_df = com_df.iloc[split_idx:]
        split_date = com_df.index[split_idx].strftime('%Y-%m-%d')
        # 데이터 통계 계산
        ann_ret, cov_mat, corr_mat = get_return_cov(ins_df)

        # --------종목별 상관계수 정보 담은 heatmap 생성 단계
        st.divider()
        st.info(f"💡 포트폴리오 구축은 입력한 기간 중 앞에서 70%(구축기간)에 해당하는 {com_df.index[0].strftime('%Y-%m-%d')} ~ {split_date} 데이터만 사용합니다.")
        st.subheader("🌡️ 1단계: 재료 간 궁합 분석 (상관계수 Heatmap)")
        st.markdown("개별 종목들의 수익률 움직임이 서로 얼마나 동조화 되었는지 보여줍니다. 색이 붉을수록 같이 움직이고, 푸를수록 따로 움직입니다(분산투자 효과는 따로 움직일수록 극대화).")
        fig_heat = px.imshow(
            corr_mat,
            text_auto=".2f",
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1
        )
        fig_heat.update_layout(width=500, height=500)
        st.plotly_chart(fig_heat, use_container_width=True)

        st.divider()

        # --------투자 성향 선택 
        st.subheader("👨‍🍳 2단계: 나만의 스크램블 레시피 선택")    
        investor_type = st.radio(
            "어떤 스타일의 스크램블을 원하시나요?",
            ["🛡️ 안정형 (분산투자 중심)", "💥 공격형 (수익률 극대화)"],
            horizontal=True,
            index=None
        )
        
        if investor_type is None:
            st.info("종목 간 관계를 확인했다면, 성향에 맞는 포트폴리오 최적화 방법을 선택하세요.")
        else:
            # 공격형일 때의 추가 옵션
            max_w = 0.40
            if investor_type == "💥 공격형 (수익률 극대화)":
                max_w = st.slider("종목별 최대 비중 제한 (10%~100%)", 0.1, 1.0, 0.4, 0.05)

            st.divider()

        # -------분산투자 옵션일 때만 Dendrogram과 그룹별 클러스터링 결과 출력
            if investor_type == "🛡️ 안정형 (분산투자 중심)":
                clustering_result, num_k, Z = perform_clustering(corr_mat)
                st.subheader("🌳 재료별 그룹 분류 결과")
                st.markdown(f"분산투자 효과를 극대화 하기 위해 총 {num_k}개의 그룹에 각각의 종목들을 분류했습니다.")
                col_graph, col_table = st.columns([2, 1])

                with col_graph:
                    st.subheader("종목별 그룹 분류 차트")
                    fig_dendro, ax = plt.subplots(figsize=(10, 5))
                    dendro_output=dendrogram(
                        Z, 
                        labels=corr_mat.index, 
                        ax=ax, 
                        orientation='top',
                        leaf_rotation=90.0,
                        color_threshold=1.18,
                        above_threshold_color='#bcbcbc'
                    )
                    plt.title("Cluster Dendrogram (Grouped by distance)")
                    plt.xlabel("Tickers")
                    plt.ylabel("Distance")
                    plt.legend()
                    plt.tight_layout()
                    
                    st.pyplot(fig_dendro)

                with col_table:
                    st.subheader("종목별 그룹 분류 표로 보기")
                    # index(종목명)를 컬럼으로 꺼내고 그룹별로 묶어 문자열로 합칩니다.
                    reset_df = clustering_result.reset_index()
                    summary_df = reset_df.groupby(reset_df.columns[1])[reset_df.columns[0]].apply(lambda x: ", ".join(x)).reset_index()                    
                    summary_df.columns = ['그룹', '포함된 종목']
                    # 화면에 출력
                    st.dataframe(
                        summary_df.set_index('그룹'), 
                        use_container_width=True
                    )

            st.divider()

            # -------포트폴리오 구축 결과 출력
            st.subheader("🍽️ 3단계: 최종 완성된 스크램블")
            st.markdown("선택한 투자 스타일에 따라 3~6개 사이의 종목으로 구성된 최적의 포트폴리오를 구축합니다.")
            with st.spinner('레시피에 맞춰 최적의 비중을 찾는 중...'):
                if investor_type == "🛡️ 안정형 (분산투자 중심)":                    
                    selected_tickers = select_representative_tickers(clustering_result, ann_ret, cov_mat, num_k, rf_rate)
                    final_weights = optimize_risk_parity(selected_tickers, cov_mat)
                else:
                    final_weights = optimize_max_sharpe(com_df, ann_ret, cov_mat, rf_rate, max_w)

                p_ret, p_std, sharpe = get_portfolio_stats(final_weights, ann_ret, cov_mat, rf_rate)

            # 차트 영역
            c_left, c_right = st.columns([2, 1])

            with c_left:
                st.subheader("포트폴리오 구성 종목별 비중 차트")
                fig_pie = px.pie(
                    values=final_weights.values, 
                    names=final_weights.index,
                    hole=0.4,
                    color_discrete_sequence=px.colors.qualitative.Pastel
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with c_right:
                st.subheader("종목별 비중 표로 보기")
                weight_df = final_weights.to_frame(name="비중").sort_values(by="비중", ascending=False)
                st.dataframe(weight_df.style.format("{:.2%}"), use_container_width=True)
            
            # 메트릭스 표시
            col1, col2, col3 = st.columns(3)
            col1.metric("구축 기간 내 기대수익률 (Ann.)", f"{p_ret*100:.2f}%")
            col2.metric("구축 기간 내 변동성 (Risk)", f"{p_std*100:.2f}%")
            col3.metric("구축 기간 내 샤프 지수 (Sharpe)", f"{sharpe:.2f}")


            # --- 백테스팅 실행 영역 ---
            st.divider()
            st.subheader("📈 4단계: 스크램블 맛 평가")
            st.markdown("구축한 포트폴리오를 이용하여 검증 기간(구축에 사용하지 않은 30% 데이터)의 성과를 평가합니다.")
            with st.spinner('벤치마크 데이터와 성과 비교하는 중...'):
                combined_wealth, oos_ret, oos_std, mdd = run_out_of_sample_backtest(final_weights, oos_df)
                
                if combined_wealth is not None:
                    
                    fig_backtest = px.line(
                        combined_wealth, 
                        labels={'value': '일간 수익률 누적 지수 (시작점 = 1.0)', 'Date': '날짜'},
                        title=f"내 포트폴리오 vs 벤치마크 지수 (from {split_date} to {end_date})"
                    )
                    fig_backtest.update_layout(legend_title_text='자산 종류')
                    
                    b_left, b_right = st.columns([3, 1])
                    
                    with b_left:
                        st.plotly_chart(fig_backtest, use_container_width=True)
                        
                    with b_right:

                        st.metric("내 포트폴리오 최대 낙폭 (MDD)", f"{mdd*100:.2f}%")
                        st.info(
                            f"이 그래프는 포트폴리오 구축에 사용하지 않은 검증 기간({split_date} 이후의 데이터) 동안의 누적 수익률을 나타냅니다."
                        )
                    
                    # --- 성과 지표 대조표 ---
                    st.markdown("#### 🔍 포트폴리오 구축 기간 vs 검증 기간 성과 지표 비교")
                    st.markdown("구축 기간(70%)과 검증 기간(30%)의 포트폴리오 성과를 비교합니다.")
                    
                    comparison_data = {
                        "지표": ["연간 기대 수익률", "연간 변동성(표준편차)", "샤프 지수"],
                        "구축 기간(과거 70%)": [f"{p_ret*100:.2f}%", f"{p_std*100:.2f}%", f"{(p_ret/p_std):.2f}"],
                        "검증 기간 (미래 30%)": [f"{oos_ret*100:.2f}%", f"{oos_std*100:.2f}%", f"{(oos_ret/oos_std):.2f}"]
                    }
                    comp_df = pd.DataFrame(comparison_data).set_index("지표")
                    
                    st.table(comp_df)
    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")
        st.info("데이터 처리 중 문제가 발생했습니다.")

# 데이터가 아예 입력되지 않은 초기 상태일 때 안내 문구
else:
    if input_mode == "종목 코드 직접 입력 (추천)":
        st.info("💡 사이드바에 종목 코드를 입력하면 스크램블 요리가 시작됩니다.")
    else:
        st.info("💡 사이드바에 종목 별 수익률 데이터를 입력/업로드하면 스크램블 요리가 시작됩니다.")

