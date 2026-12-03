from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CSV = 'kbo_2026_hits_winrate.csv'
BASE = '평균 기준선'
LINEAR = '단순 선형 회귀'
RIDGE = '릿지 회귀'

def preprocess(raw):
    d = raw.copy()
    if '팀명' not in d and '팀' in d:
        d = d.rename(columns={'팀':'팀명'})
    required = ['팀명','안타','승률']
    if not set(required).issubset(d.columns):
        raise ValueError('팀명(또는 팀), 안타, 승률 열이 필요합니다.')
    d['팀명'] = d['팀명'].astype('string').str.strip()
    for c in ['안타','승률']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    invalid = (d['팀명'].isna() | d['팀명'].eq('').fillna(True) | ~np.isfinite(d['안타']) | ~np.isfinite(d['승률']) | ~d['안타'].ge(0) | ~d['승률'].between(0,1) | (d['안타'] % 1 != 0))
    dup = d['팀명'].duplicated(keep=False)
    # Do not silently discard teams or resolve conflicting records.
    return d, invalid, dup

def iqr_report(d):
    rows = []
    for c in ['안타','승률']:
        q1,q3 = d[c].quantile([.25,.75]); iqr = q3-q1
        lo,hi = q1-1.5*iqr,q3+1.5*iqr
        flag = (d[c]<lo)|(d[c]>hi)
        rows.append({'변수':c,'Q1':q1,'Q3':q3,'IQR':iqr,'하한':lo,'상한':hi,'후보 수':int(flag.sum()),'후보 팀':', '.join(d.loc[flag,'팀명'].astype(str)) or '없음'})
    return pd.DataFrame(rows)

def make_models(alpha=1.0):
    return {BASE:DummyRegressor(strategy='mean'), LINEAR:LinearRegression(), RIDGE:make_pipeline(StandardScaler(),Ridge(alpha=alpha))}

def evaluate(X,y,alpha=1.0):
    splits=list(LeaveOneOut().split(X))
    preds={}; rows=[]
    for name,model in make_models(alpha).items():
        p=cross_val_predict(model,X,y,cv=splits); preds[name]=p
        rows.append({'모델':name,'MAE (%p)':mean_absolute_error(y,p),'RMSE (%p)':np.sqrt(mean_squared_error(y,p)),'교차검증 R²':r2_score(y,p)})
    return pd.DataFrame(rows), preds

def fit_line(model,X,y):
    model.fit(X,y)
    if isinstance(model,LinearRegression):
        return float(model.intercept_),float(model.coef_[0])
    scaler=model.named_steps['standardscaler']; ridge=model.named_steps['ridge']
    slope=float(ridge.coef_[0]/scaler.scale_[0]); intercept=float(ridge.intercept_-slope*scaler.mean_[0])
    return intercept,slope

def main():
    st.set_page_config(page_title='2026 KBO 안타와 승률',page_icon='⚾',layout='wide')
    st.title('안타 수가 많으면 팀의 승률도 높은가?')
    st.caption('2026 KBO 정규시즌 팀 단위 분석 | 업로드 데이터는 별도 검증 필요')
    page=st.sidebar.radio('분석 메뉴',['1. 데이터 개요·전처리','2. 데이터 탐색·관계','3. 팀별 비교','4. 모델 비교·평가','5. 모델 원리·설정값 실험','6. 분석 과정·출처'])
    upload=st.sidebar.file_uploader('다른 CSV 사용 (선택)',type='csv')
    paths=[Path(__file__).resolve().with_name(CSV),Path(__file__).resolve().parent.parent/CSV,Path(__file__).resolve().parent/'data'/CSV]
    path=next((p for p in paths if p.is_file()),paths[0])
    try:
        raw=pd.read_csv(upload if upload is not None else path,encoding='utf-8-sig')
        d,invalid,dup=preprocess(raw)
    except Exception as e:
        st.error(f'데이터 읽기 오류: {e}'); st.stop()
    st.sidebar.caption(f'현재 데이터: {upload.name if upload is not None else CSV}')
    st.sidebar.caption('승률은 원본 0~1, 분석은 백분율(%) 단위로 변환')
    good=not invalid.any() and not dup.any()
    if page.startswith('1'):
        a,b,c,e=st.columns(4)
        a.metric('원본 행',len(raw)); b.metric('원본 열',len(raw.columns)); c.metric('빈 값',int(raw.isna().sum().sum())); e.metric('중복 행',int(raw.duplicated().sum()))
        st.subheader('원본 데이터 및 자료형')
        st.dataframe(raw,hide_index=True,use_container_width=True)
        st.dataframe(raw.dtypes.astype(str).rename('자료형').rename_axis('열').reset_index(),hide_index=True)
        missing=raw.isna().sum().rename('빈 값 수').rename_axis('열').reset_index()
        st.plotly_chart(px.bar(missing,x='열',y='빈 값 수',title='열별 결측치',text='빈 값 수'),use_container_width=True)
        st.subheader('전처리 검사 및 처리 기준')
        st.dataframe(pd.DataFrame({'항목':['원본 행 수','핵심 열 형식/범위 오류 행','중복 팀 관련 행','처리 후 분석 가능 행 수'],'값':[len(raw),int(invalid.sum()),int(dup.sum()),len(d) if good else '검토 필요']}),hide_index=True)
        st.write('적용한 처리: 팀명 공백 정리, 안타·승률 숫자 변환, 승률 ×100. 안타는 음이 아닌 정수, 승률은 0~1을 검사합니다.')
        st.write('결측·중복·범위 오류가 있으면 임의 삭제/대체하지 않고 분석을 중단합니다. 팀 단위 자료에서 관측값 삭제는 특정 구단을 제외하는 편향을 만들 수 있습니다.')
        if not good:
            st.error('오류가 있는 원본 행을 확인하고 수정하세요.'); st.dataframe(raw.loc[invalid|dup]); st.stop()
        st.subheader('이상치 후보 검사: IQR 1.5배')
        st.dataframe(iqr_report(d).round(3),hide_index=True,use_container_width=True)
        st.caption('통계적 이상치 후보는 입력 오류와 다릅니다. 이 코드의 기본안은 유효한 팀을 모두 유지하는 것입니다. 팀에서 기준을 검토하세요.')
        col=st.selectbox('분포 검사 변수',['안타','승률'])
        st.plotly_chart(px.box(d,y=col,points='all',hover_name='팀명',title=f'{col} 상자그림'),use_container_width=True)
        st.plotly_chart(px.histogram(d,x=col,nbins=8,title=f'{col} 분포',labels={'count':'팀 수'}).update_yaxes(title='팀 수'),use_container_width=True)
        st.dataframe(d.select_dtypes(include='number').describe(),use_container_width=True)
        if '경기' in d:
            st.subheader('경기 수 분포')
            counts = d['경기'].value_counts(dropna=False)
            if len(counts) == 1 and pd.notna(counts.index[0]):
                a, b = st.columns(2)
                a.metric('팀별 경기 수', f'{counts.index[0]}경기')
                b.metric('해당 구단 수', f'{int(counts.iloc[0])}개')
                st.info('모든 구단의 경기 수가 동일합니다.')
            else:
                distribution = counts.rename('구단 수').rename_axis('경기 수').reset_index()
                st.dataframe(distribution, hide_index=True, use_container_width=True)
                st.caption('경기 수가 다르거나 누락된 경우 누적 안타 수 비교에 주의하세요.')
        return
    if not good:
        st.error('데이터 오류 또는 중복 팀이 있습니다. 1번 메뉴에서 확인하세요.'); st.stop()
    if len(d)<3 or d['안타'].nunique()<2 or d['승률'].nunique()<2:
        st.error('서로 다른 안타 수와 승률이 포함된 3개 이상의 팀이 필요합니다.'); st.stop()
    d['승률(%)']=d['승률']*100; X=d[['안타']]; y=d['승률(%)']
    if page.startswith('2'):
        model=LinearRegression().fit(X,y)
        a,b,c=st.columns(3); a.metric('피어슨 r',f'{X["안타"].corr(y):.3f}'); b.metric('전체 자료 학습 R²',f'{model.score(X,y):.3f}'); c.metric('팀 수',len(d))
        fig=px.scatter(d,x='안타',y='승률(%)',text='팀명',hover_name='팀명',title='안타 수와 승률 산점도',labels={'안타':'안타 수 (개)','승률(%)':'승률 (%)'})
        fig.update_traces(textposition='top center',marker=dict(size=12))
        xx=pd.DataFrame({'안타':np.linspace(X['안타'].min(),X['안타'].max(),100)})
        fig.add_trace(go.Scatter(x=xx['안타'],y=model.predict(xx),mode='lines',name='전체 자료 선형 회귀선',line=dict(dash='dash')))
        st.plotly_chart(fig,use_container_width=True)
        st.write(f'회귀식: 승률(%) = {model.intercept_:.5f} + {model.coef_[0]:.6f} × 안타 수')
        st.caption('전체 자료에 맞춘 회귀선입니다. 교차검증 성능과 구분하세요.')
        cols=[c for c in ['안타','승률(%)','타율','득점','홈런'] if c in d and pd.api.types.is_numeric_dtype(d[c])]
        corr=d[cols].corr(); heat=go.Figure(go.Heatmap(z=corr.values,x=cols,y=cols,zmin=-1,zmax=1,colorscale='RdBu',text=corr.round(2).values,texttemplate='%{text}'))
        heat.update_layout(title='수치형 변수 상관관계 (피어슨)'); st.plotly_chart(heat,use_container_width=True)
        st.caption('상관계수는 인과관계를 증명하지 않습니다. 다른 열은 추가 탐색용이며 모델의 입력에는 사용하지 않습니다.')
    elif page.startswith('3'):
        order=d.sort_values('안타',ascending=False)['팀명'].tolist()
        a,b=st.columns(2)
        a.plotly_chart(px.bar(d,x='팀명',y='안타',category_orders={'팀명':order},title='팀별 안타 수',labels={'안타':'안타 수 (개)'},text_auto=True),use_container_width=True)
        b.plotly_chart(px.bar(d,x='팀명',y='승률(%)',category_orders={'팀명':order},title='팀별 승률 (안타 순서)',text_auto='.1f'),use_container_width=True)
        ranks=d[['팀명','안타','승률(%)']].copy(); ranks['안타 순위']=d['안타'].rank(ascending=False,method='min').astype(int); ranks['승률 순위']=y.rank(ascending=False,method='min').astype(int); ranks['순위 차이 (승률-안타)']=ranks['승률 순위']-ranks['안타 순위']
        st.dataframe(ranks.sort_values('안타 순위'),hide_index=True,use_container_width=True)
        st.caption('팀에서 순위 차이가 큰 사례와 그 이유에 관한 가설을 직접 검토하세요.')
    elif page.startswith('4'):
        st.subheader('같은 조건의 모델 비교: LOOCV')
        st.write(f'{len(d)-1}개 팀 학습, 1개 팀 평가를 {len(d)}회 반복. 동일한 분할, 입력 변수, 목표 변수 사용. 릿지는 각 학습 폴드에서만 표준화하며 alpha=1 고정.')
        results,preds=evaluate(X,y)
        results['기준선 대비 MAE 감소 (%p)']=results.iloc[0]['MAE (%p)']-results['MAE (%p)']
        results['기준선 대비 MAE 감소율 (%)']=results['기준선 대비 MAE 감소 (%p)']/results.iloc[0]['MAE (%p)']*100
        st.dataframe(results.round(3),hide_index=True,use_container_width=True)
        a,b=st.columns(2)
        a.plotly_chart(px.bar(results,x='모델',y='MAE (%p)',text_auto='.3f',title='MAE (낮을수록 좋음)'),use_container_width=True)
        b.plotly_chart(px.bar(results,x='모델',y='교차검증 R²',text_auto='.3f',title='교차검증 R² (높을수록 좋음)'),use_container_width=True)
        st.markdown('**MAE:** 절대 오차의 평균(%p). **R²:** 1 - 예측 제곱오차 합 / 실제값과 전체 평균 간 제곱편차 합. 음수도 가능. **RMSE:** 제곱오차 평균의 제곱근(%p).')
        selected=st.selectbox('팀에서 비교하거나 검토할 모델',[LINEAR,RIDGE,BASE])
        st.caption('이 메뉴 선택은 분석 화면의 선택일 뿐, 팀의 최종 모델 결정은 README에 직접 기록하세요.')
        comp=pd.DataFrame({'팀명':d['팀명'],'실제 승률(%)':y,'예측 승률(%)':preds[selected]})
        comp['오차 (예측-실제, %p)']=comp['예측 승률(%)']-comp['실제 승률(%)']; comp['절대 오차 (%p)']=comp['오차 (예측-실제, %p)'].abs()
        st.plotly_chart(px.bar(comp,x='팀명',y=['실제 승률(%)','예측 승률(%)'],barmode='group',title=f'{selected}: 실제 승률과 교차검증 예측 승률',labels={'value':'승률 (%)','variable':'구분'}),use_container_width=True)
        st.dataframe(comp.sort_values('절대 오차 (%p)',ascending=False).round(3),hide_index=True,use_container_width=True)
        st.plotly_chart(px.bar(comp.sort_values('절대 오차 (%p)',ascending=False),x='팀명',y='오차 (예측-실제, %p)',title='팀별 예측 오차 (양수: 과대예측, 음수: 과소예측)'),use_container_width=True)
        st.warning('같은 교차검증 결과로 후보 비교와 선택을 하므로 독립 최종 테스트가 아닙니다. R²는 전체 교차검증 예측을 모아 계산합니다.')
    elif page.startswith('5'):
        st.subheader('설정값 실험 (후보 모델 비교와 별도)')
        alpha=st.slider('릿지 규제 강도 alpha',0.0,30.0,1.0,0.5)
        train_result,_=evaluate(X,y,alpha)
        st.dataframe(train_result.round(3),hide_index=True,use_container_width=True)
        st.caption('실험용입니다. 4번 메뉴의 공식 후보 비교는 alpha=1로 고정합니다. 같은 평가 결과를 반복해서 보고 설정값을 고르면 독립 평가가 아닙니다.')
        xx=pd.DataFrame({'안타':np.linspace(X['안타'].min(),X['안타'].max(),100)})
        fig=px.scatter(d,x='안타',y='승률(%)',hover_name='팀명',title='전체 자료 회귀선과 규제 강도')
        for name in [LINEAR,RIDGE]:
            model=make_models(alpha)[name]; intercept,slope=fit_line(model,X,y)
            fig.add_trace(go.Scatter(x=xx['안타'],y=model.predict(xx),name=name,mode='lines'))
            st.write(f'{name}: 절편 {intercept:.5f}, 안타 1개당 기울기 {slope:.6f} %p')
        st.plotly_chart(fig,use_container_width=True)
        st.write('선형 회귀는 학습 자료의 제곱오차 합을 최소화하는 절편과 기울기를 구합니다. 릿지 회귀는 표준화한 입력에 회귀계수 제곱에 대한 벌점을 추가합니다. alpha가 커지면 기울기가 작아지는 방향으로 규제가 강해집니다.')
        st.subheader('한 팀의 교차검증 예측 과정')
        team=st.selectbox('평가 대상 팀',d['팀명'].tolist()); name=st.radio('모델',[BASE,LINEAR,RIDGE],horizontal=True)
        idx=np.flatnonzero(d['팀명'].eq(team).to_numpy())[0]; mask=np.arange(len(d))!=idx
        xt,yt=X.iloc[mask],y.iloc[mask]; x0=X.iloc[[idx]]; actual=float(y.iloc[idx]); model=make_models(alpha)[name]
        st.write(f'평가팀: {team} / 학습팀 {len(xt)}개: '+', '.join(d.loc[mask,'팀명'].astype(str)))
        if name==BASE:
            model.fit(xt,yt); st.write(f'학습팀 평균 = {yt.sum():.4f} ÷ {len(yt)} = {yt.mean():.6f}%')
        else:
            intercept,slope=fit_line(model,xt,yt)
            if name==RIDGE:
                sc=model.named_steps['standardscaler']; rr=model.named_steps['ridge']; z=(float(x0.iloc[0,0])-sc.mean_[0])/sc.scale_[0]
                st.write(f'학습 평균 안타 {sc.mean_[0]:.6f}, 표준편차 {sc.scale_[0]:.6f}, 평가팀 표준화 값 z={z:.6f}')
                st.write(f'표준화 회귀식: 승률(%) = {rr.intercept_:.6f} + {rr.coef_[0]:.6f} × z')
            st.write(f'안타 단위 회귀식: {intercept:.6f} + ({slope:.6f} × {float(x0.iloc[0,0]):.0f})')
        pred=float(model.predict(x0)[0]); a,b,c=st.columns(3); a.metric('예측 승률',f'{pred:.3f}%'); b.metric('실제 승률',f'{actual:.3f}%'); c.metric('절대 오차',f'{abs(pred-actual):.3f}%p')
        st.caption('표시용으로 반올림했으며 실제 계산은 반올림하지 않은 값을 사용합니다.')
    else:
        steps=[('데이터 수집','기존 팀 단위 CSV 사용. KBO 팀 타격/순위 기록과 대조'),('변수 선택','팀 식별: 팀명, X: 안타, y: 승률'),('전처리','공백 및 숫자 형식 검사, 범위/중복/IQR 검사, 승률 ×100'),('분할','LOOCV, 각 팀을 한 번씩 평가'),('기준선','학습팀 평균 승률'),('후보 비교','선형 회귀와 표준화 릿지(alpha=1), 같은 분할'),('선택','팀에서 직접 결정 및 이유 기록'),('평가','MAE, R², RMSE와 팀별 교차검증 예측'),('해석','팀이 직접 작성'),('한계 점검','표본 및 기간, 입력 변수 수, 독립 검증 부재를 검토')]
        st.dataframe(pd.DataFrame(steps,columns=['단계','내용']),hide_index=True,use_container_width=True)
        st.markdown('**자료 출처 후보:** [KBO 팀 타격 기록](https://www.koreabaseball.com/Record/Team/Hitter/Basic1.aspx) · [KBO 팀 순위](https://www.koreabaseball.com/record/teamrank/teamrank.aspx) · [KBO 이용약관](https://koreabaseball.com/Etc/Policy.aspx)')
        st.warning('KBO 이용약관에는 데이터 재배포 및 2차 가공 제한이 있습니다. 공개 저장소/앱 게시 허용 여부를 선생님 및 필요한 경우 권리자에게 확인하세요. 이 앱은 외부 데이터를 자동 수집하지 않습니다.')
        st.caption(f'현재 분석 행 수: {len(d)}. 원본 열 수: {len(raw.columns)}. 자료 승인 및 수집 경로는 팀 기록을 확인해야 합니다.')
        st.info('주제 선정 이유, 팀의 결정, 결과 해석 3개, 한계와 추가 연구 및 개인 소감은 팀원이 직접 기록합니다.')

if __name__=='__main__':
    main()
