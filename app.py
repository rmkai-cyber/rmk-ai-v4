import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter
from pathlib import Path
import re

st.set_page_config(page_title='RMK AI V4.0', page_icon='🎯', layout='wide')
DIGITS = '0123456789'
ALL_NUMBERS = [f'{i:04d}' for i in range(10000)]
REQUIRED = ['draw_date', 'lottery_name', 'draw_number', 'prize_tier', 'number']

st.title('🎯 RMK AI V4.0 — Kerala Lottery Signal Research Lab')
st.caption('Historical data • Pattern engine • Candidate signals • Walk-forward backtesting')
st.warning('பொறுப்பான பயன்பாடு: லாட்டரி முடிவுகள் சீரற்றவை. இங்கு காட்டப்படும் Signal-கள் வரலாற்றுத் தரவை அடிப்படையாகக் கொண்ட ஆய்வுக் குறியீடுகள் மட்டுமே; வெற்றி வாய்ப்பு அல்லது அடுத்த முடிவுக்கான உறுதி அல்ல. பணம் செலவழிக்க இதை நம்ப வேண்டாம்.')

@st.cache_data(show_spinner=False)
def load_csv(raw_bytes):
    from io import BytesIO
    df = pd.read_csv(BytesIO(raw_bytes), dtype=str, encoding='utf-8-sig')
    aliases = {c.strip().lower().replace(' ', '_'): c for c in df.columns}
    mapping = {
        'draw_date': ['draw_date', 'date'],
        'lottery_name': ['lottery_name', 'lottery'],
        'draw_number': ['draw_number', 'draw_no'],
        'prize_tier': ['prize_tier', 'prize', 'prize_category'],
        'number': ['number', 'winning_number', 'drawn_number'],
    }
    rename = {}
    for target, choices in mapping.items():
        found = next((aliases[x] for x in choices if x in aliases), None)
        if found is None:
            raise ValueError(f'Missing column: {target}. Required: {", ".join(REQUIRED)}')
        rename[found] = target
    df = df.rename(columns=rename)[REQUIRED].copy()
    df['draw_date'] = pd.to_datetime(df['draw_date'], errors='coerce', dayfirst=True)
    for c in ['lottery_name', 'draw_number', 'prize_tier']:
        df[c] = df[c].fillna('').astype(str).str.strip()
    raw_num = df['number'].fillna('').astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    raw_num = raw_num.str.replace(r'\s+', '', regex=True)
    # Preserve four-digit ticket endings, including leading zeroes.
    df['number'] = raw_num.str.zfill(4)
    bad = df['draw_date'].isna() | ~df['number'].str.fullmatch(r'\d{4}') | df[['lottery_name','draw_number','prize_tier']].eq('').any(axis=1)
    if bad.any():
        raise ValueError(f'{int(bad.sum())} invalid rows. Check date, draw, prize and four-digit number columns.')
    df = df.drop_duplicates().sort_values(['lottery_name','draw_date','draw_number','prize_tier','number']).reset_index(drop=True)
    return df


def draw_groups(df):
    x = df.sort_values(['draw_date','draw_number']).copy()
    groups=[]
    for (lottery, draw_no, date), g in x.groupby(['lottery_name','draw_number','draw_date'], sort=True):
        groups.append({'lottery_name':lottery,'draw_number':draw_no,'draw_date':date,'numbers':sorted(set(g.number.astype(str))), 'rows':g.copy()})
    groups.sort(key=lambda g: (g['draw_date'], g['lottery_name'], g['draw_number']))
    return groups


def candidate_features(history):
    nums = [n for draw in history for n in draw['numbers']]
    recent_draws = history[-min(5, len(history)):]
    recent_nums = [n for draw in recent_draws for n in draw['numbers']]
    pos_all = [Counter(n[p] for n in nums) for p in range(4)]
    pos_recent = [Counter(n[p] for n in recent_nums) for p in range(4)]
    pair_all = [Counter(n[p:p+2] for n in nums) for p in range(3)]
    pair_recent = [Counter(n[p:p+2] for n in recent_nums) for p in range(3)]
    exact = Counter(nums); recent_exact = Counter(recent_nums)
    last_seen={}
    for i,d in enumerate(history):
        for n in d['numbers']: last_seen[n]=i
    return nums, recent_nums, pos_all, pos_recent, pair_all, pair_recent, exact, recent_exact, last_seen


def rank_candidates(history, weights=(0.45,0.25,0.20,0.10)):
    if not history:
        raise ValueError('At least one previous draw is required.')
    nums, recent, pa, pr, qa, qr, exact, rexact, last_seen = candidate_features(history)
    total=max(1,len(nums)); rtotal=max(1,len(recent)); n_draws=len(history)
    # Normalize each component to [0,1] against its own maximum.
    rows=[]
    for n in ALL_NUMBERS:
        positional=sum((pa[p][n[p]]/total + pr[p][n[p]]/rtotal)/2 for p in range(4))/4
        pair_score=sum((qa[p][n[p:p+2]]/total + qr[p][n[p:p+2]]/rtotal)/2 for p in range(3))/3
        exact_score=(exact[n] + 0.5*rexact[n]) / max(1, total)
        gap = n_draws - 1 - last_seen[n] if n in last_seen else n_draws
        # A bounded recency descriptor; not an assertion that overdue numbers are due.
        recency_score=1/(1+gap)
        rows.append((n,positional,pair_score,exact_score,recency_score,gap))
    frame=pd.DataFrame(rows,columns=['Number','Position score','Pair score','Exact history score','Recency descriptor','Draws since seen'])
    for col in ['Position score','Pair score','Exact history score','Recency descriptor']:
        mx=frame[col].max()
        frame[col+'_norm']=frame[col]/mx if mx else 0.0
    weight_total=sum(weights) or 1.0
    w1,w2,w3,w4=[w/weight_total for w in weights]
    frame['Signal score']=(w1*frame['Position score_norm']+w2*frame['Pair score_norm']+w3*frame['Exact history score_norm']+w4*frame['Recency descriptor_norm'])*100
    frame['Pattern']=frame.Number.map(pattern_name)
    frame['Digit sum']=frame.Number.map(lambda x:sum(map(int,x)))
    frame['Odd digits']=frame.Number.map(lambda x:sum(int(c)%2 for c in x))
    frame=frame.sort_values(['Signal score','Number'],ascending=[False,True]).reset_index(drop=True)
    frame.insert(0,'Rank',np.arange(1,len(frame)+1))
    return frame


def pattern_name(n):
    counts=sorted(Counter(n).values(), reverse=True)
    if counts==[4]: return 'AAAA'
    if counts==[3,1]: return 'AAAB'
    if counts==[2,2]: return 'AABB / ABAB'
    if counts==[2,1,1]: return 'AABC'
    return 'ABCD'


def evaluate_walk_forward(groups, top_k=100, tests=10, weights=(.45,.25,.20,.10)):
    if len(groups)<4: raise ValueError('Backtest-க்கு குறைந்தது 4 draw-கள் தேவை.')
    start=max(3,len(groups)-tests)
    out=[]
    for i in range(start,len(groups)):
        hist=groups[:i]
        ranked=rank_candidates(hist,weights).head(top_k)
        selected=set(ranked.Number)
        actual=set(groups[i]['numbers'])
        hits=sorted(selected & actual)
        base=len(actual)/10000*100
        out.append({'Lottery':groups[i]['lottery_name'],'Draw':groups[i]['draw_number'],'Date':groups[i]['draw_date'].strftime('%d-%m-%Y'),'Actual unique numbers':len(actual),'Top-K':top_k,'Hits':len(hits),'Hit numbers':', '.join(hits[:20]),'Random expected hits':top_k*len(actual)/10000,'Random chance of ≥1 hit (%)':(1-(1-base/100)**top_k)*100})
    return pd.DataFrame(out)

# Load default dataset or user upload.
st.sidebar.header('தரவு')
up=st.sidebar.file_uploader('முடிவுகள் CSV பதிவேற்று',type=['csv'])
default=Path(__file__).with_name('rmk_ai_data_template.csv')
try:
    if up is not None: data=load_csv(up.getvalue())
    elif default.exists(): data=load_csv(default.read_bytes())
    else: data=pd.DataFrame(columns=REQUIRED)
except Exception as e:
    st.error(f'CSV பிழை: {e}'); st.stop()
if data.empty:
    st.info('CSV பதிவேற்றவும். Columns: draw_date, lottery_name, draw_number, prize_tier, number'); st.stop()

st.sidebar.subheader('வடிகட்டிகள்')
lottery_options=['அனைத்தும்']+sorted(data.lottery_name.unique().tolist())
prize_options=['அனைத்தும்']+sorted(data.prize_tier.unique().tolist())
lottery=st.sidebar.selectbox('லாட்டரி',lottery_options)
prize=st.sidebar.selectbox('பரிசு வகை',prize_options)
view=data.copy()
if lottery!='அனைத்தும்': view=view[view.lottery_name==lottery]
if prize!='அனைத்தும்': view=view[view.prize_tier==prize]
view=view.sort_values(['draw_date','draw_number']).reset_index(drop=True)
groups=draw_groups(view)
if not groups: st.warning('இந்த filter-ல் தரவு இல்லை.'); st.stop()

c1,c2,c3,c4=st.columns(4)
c1.metric('மொத்த பதிவுகள்',f'{len(view):,}')
c2.metric('தனித்த எண்கள்',f'{view.number.nunique():,}')
c3.metric('டிராக்கள்',f'{len(groups):,}')
c4.metric('லாட்டரிகள்',f'{view.lottery_name.nunique():,}')

tabs=st.tabs(['Overview','Signal Generator','Pattern Lab','Historical Ranking','Backtesting','Data Quality'])
with tabs[0]:
    st.subheader('தரவு முன்னோட்டம்')
    st.dataframe(view,use_container_width=True,hide_index=True)
    st.download_button('சுத்திகரிக்கப்பட்ட CSV பதிவிறக்கு',view.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_clean_data.csv','text/csv')
    st.subheader('டிரா சுருக்கம்')
    summary=pd.DataFrame([{'Lottery':g['lottery_name'],'Draw':g['draw_number'],'Date':g['draw_date'].strftime('%d-%m-%Y'),'Unique numbers':len(g['numbers'])} for g in groups])
    st.dataframe(summary,use_container_width=True,hide_index=True)

with tabs[1]:
    st.subheader('⚡ Smart Signal Generator')
    st.caption('கடைசி டிராவைத் தவிர்த்து அதற்கு முந்தைய வரலாற்றைப் பயன்படுத்தி candidate ranking உருவாக்கப்படுகிறது. Signal score என்பது மதிப்பீட்டு score; probability அல்ல.')
    if len(groups)<2:
        st.warning('Signal உருவாக்க குறைந்தது 2 draw-கள் தேவை.')
    else:
        history_n=st.slider('பயன்படுத்த வேண்டிய முந்தைய டிராக்கள்',2,min(40,len(groups)-1),min(20,len(groups)-1))
        topn=st.slider('Signal பட்டியலில் எண்கள்',10,200,50,10)
        st.markdown('**Score weights**')
        w1,w2,w3,w4=st.columns(4)
        wp=w1.slider('Position',0.0,1.0,.45,.05)
        wpair=w2.slider('Pair',0.0,1.0,.25,.05)
        wh=w3.slider('Exact history',0.0,1.0,.20,.05)
        wr=w4.slider('Recency descriptor',0.0,1.0,.10,.05)
        if st.button('Generate RMK Signals',type='primary'):
            with st.spinner('Candidate ranking உருவாக்கப்படுகிறது...'):
                hist=groups[-(history_n+1):-1]
                ranked=rank_candidates(hist,(wp,wpair,wh,wr)).head(topn).copy()
                ranked.insert(1,'Signal label',[f'Signal {i:02d}' for i in range(1,len(ranked)+1)])
                st.success(f'{len(ranked)} ஆய்வு candidates உருவாக்கப்பட்டன. பயன்படுத்திய வரலாறு: {len(hist)} draws.')
                st.dataframe(ranked[['Rank','Signal label','Number','Signal score','Pattern','Digit sum','Odd digits','Draws since seen','Position score','Pair score']],use_container_width=True,hide_index=True)
                st.download_button('Signal CSV பதிவிறக்கு',ranked.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v4_signals.csv','text/csv')
                st.info('இந்த ranking-ஐ உண்மையான முன்னறிவிப்பு அல்லது வெற்றி வாய்ப்பாக எடுத்துக்கொள்ள வேண்டாம். Backtesting tab-ல் பழைய draw-களில் இதன் செயல்திறனைச் சரிபார்க்கவும்.')

with tabs[2]:
    st.subheader('Pattern Lab')
    nums=view.number.astype(str).tolist()
    digits=Counter(''.join(nums))
    digit_df=pd.DataFrame({'Digit':list(DIGITS),'Count':[digits[d] for d in DIGITS]})
    st.write('இலக்க Frequency'); st.bar_chart(digit_df.set_index('Digit'))
    pattern_df=pd.DataFrame({'Number':nums})
    pattern_df['Pattern']=pattern_df.Number.map(pattern_name)
    st.write('Number shape'); st.dataframe(pattern_df.Pattern.value_counts().rename_axis('Pattern').reset_index(name='Count'),use_container_width=True,hide_index=True)
    pair_rows=[]
    for p,label in [(0,'1st-2nd'),(1,'2nd-3rd'),(2,'3rd-4th')]:
        for pair,count in Counter(n[p:p+2] for n in nums).most_common(20): pair_rows.append({'Position':label,'Pair':pair,'Count':count})
    st.write('Position-wise pairs'); st.dataframe(pd.DataFrame(pair_rows),use_container_width=True,hide_index=True)
    st.write('Odd / Even distribution')
    oe=Counter(sum(int(c)%2 for c in n) for n in nums)
    st.dataframe(pd.DataFrame([{'Odd digits':k,'Even digits':4-k,'Count':v} for k,v in sorted(oe.items())]),use_container_width=True,hide_index=True)

with tabs[3]:
    st.subheader('Historical Candidate Ranking')
    if len(groups)>=2:
        lookback=st.slider('Lookback draws',1,min(40,len(groups)-1),min(20,len(groups)-1),key='ranklook')
        top=st.slider('Top candidates',10,100,30,5,key='ranktop')
        ranked=rank_candidates(groups[:-1][-lookback:]).head(top)
        st.dataframe(ranked,use_container_width=True,hide_index=True)
        st.download_button('Ranking CSV பதிவிறக்கு',ranked.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v4_historical_ranking.csv','text/csv')

with tabs[4]:
    st.subheader('Walk-forward Backtesting')
    st.write('ஒவ்வொரு பழைய draw-க்கும் அதற்கு முந்தைய draw-கள் மட்டுமே பயன்படுத்தப்படுகின்றன. தற்போதைய draw-வின் முடிவுகள் training-ல் சேர்க்கப்படாது.')
    if len(groups)>=5:
        tests=st.slider('சோதிக்க வேண்டிய கடைசி draws',2,min(15,len(groups)-3),min(8,len(groups)-3))
        k=st.slider('ஒவ்வொரு draw-க்கும் candidate எண்ணிக்கை',10,500,100,10)
        if st.button('Run backtest',type='primary'):
            with st.spinner('Walk-forward சோதனை நடைபெறுகிறது...'):
                result=evaluate_walk_forward(groups,k,tests)
                hits=int(result.Hits.sum()); draws=len(result)
                any_hit=int((result.Hits>0).sum())
                expected=float(result['Random expected hits'].sum())
                a,b,c,d=st.columns(4)
                a.metric('மொத்த exact hits',hits)
                b.metric('குறைந்தது 1 hit வந்த draws',f'{any_hit}/{draws}')
                c.metric('Random expected hits',f'{expected:.2f}')
                d.metric('சோதிக்கப்பட்ட draws',draws)
                st.dataframe(result,use_container_width=True,hide_index=True)
                st.download_button('Backtest CSV பதிவிறக்கு',result.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v4_backtest.csv','text/csv')
                st.caption('40 draw-கள் போன்ற சிறிய sample-இல் முடிவுகள் நிலையான செயல்திறனை நிரூபிக்காது. Random expected hits என்பது ஒவ்வொரு draw-இல் unique winning numbers எண்ணிக்கையை வைத்து கணக்கிடப்பட்ட எளிய baseline.')
    else: st.warning('Backtesting-க்கு குறைந்தது 5 draw-கள் தேவை.')

with tabs[5]:
    st.subheader('Data Quality')
    st.write(f"தேதி வரம்பு: {data.draw_date.min():%d-%m-%Y} முதல் {data.draw_date.max():%d-%m-%Y}")
    st.write('Lottery-wise records')
    st.dataframe(data.groupby('lottery_name').agg(Records=('number','size'),Unique_numbers=('number','nunique'),Draws=('draw_number','nunique')).reset_index(),use_container_width=True,hide_index=True)
    st.write('Duplicate rows removed during import; number values normalized to four digits.')

st.sidebar.markdown('---')
st.sidebar.caption('RMK AI V4.0 | Research & Signal Engine')
