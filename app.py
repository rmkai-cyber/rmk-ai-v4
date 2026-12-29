import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter
from pathlib import Path
from itertools import combinations
from io import BytesIO

st.set_page_config(page_title='RMK AI V6.2', page_icon='🎯', layout='wide')
DIGITS = '0123456789'
ALL_NUMBERS = [f'{i:04d}' for i in range(10000)]
REQUIRED = ['draw_date', 'lottery_name', 'draw_number', 'prize_tier', 'number']

st.title('🎯 RMK AI V6.2 — Kerala Lottery Research & Signal Lab')
st.caption('Chronological data validation • Frequency & pattern research • Candidate ranking • Walk-forward evaluation')
st.warning('பொறுப்பான பயன்பாடு: லாட்டரி முடிவுகள் சீரற்றவை. Signal Score என்பது வரலாற்றுத் தரவை அடிப்படையாகக் கொண்ட ranking score மட்டுமே; வெற்றி சதவீதமோ நிகழ்தகவு கணிப்போ அல்ல. பணம் செலவழிக்கும் முடிவுக்கு இதை நம்ப வேண்டாம்.')

@st.cache_data(show_spinner=False)
def load_csv(raw_bytes):
    df = pd.read_csv(BytesIO(raw_bytes), dtype=str, encoding='utf-8-sig')
    aliases = {str(c).strip().lower().replace(' ', '_'): c for c in df.columns}
    mapping = {
        'draw_date': ['draw_date', 'date'], 'lottery_name': ['lottery_name', 'lottery'],
        'draw_number': ['draw_number', 'draw_no'], 'prize_tier': ['prize_tier', 'prize', 'prize_category'],
        'number': ['number', 'winning_number', 'drawn_number']}
    rename = {}
    for target, choices in mapping.items():
        found = next((aliases[x] for x in choices if x in aliases), None)
        if found is None:
            raise ValueError(f'காணாமல் உள்ள column: {target}. தேவை: {", ".join(REQUIRED)}')
        rename[found] = target
    df = df.rename(columns=rename)[REQUIRED].copy()
    df['draw_date'] = pd.to_datetime(df['draw_date'], errors='coerce', dayfirst=True)
    for c in ['lottery_name', 'draw_number', 'prize_tier']:
        df[c] = df[c].fillna('').astype(str).str.strip()
    raw = df['number'].fillna('').astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.replace(r'\s+', '', regex=True)
    # Keep leading zeroes; reject values longer than four digits rather than silently truncating.
    df['number'] = raw.str.zfill(4)
    bad = df['draw_date'].isna() | ~df['number'].str.fullmatch(r'\d{4}') | df[['lottery_name','draw_number','prize_tier']].eq('').any(axis=1)
    if bad.any():
        examples = df.loc[bad].head(5).to_dict('records')
        raise ValueError(f'{int(bad.sum())} தவறான rows உள்ளன. முதல் எடுத்துக்காட்டுகள்: {examples}')
    df = df.drop_duplicates().sort_values(['lottery_name','draw_date','draw_number','prize_tier','number']).reset_index(drop=True)
    return df


def build_groups(df):
    groups = []
    for (lottery, draw_no, date), g in df.groupby(['lottery_name','draw_number','draw_date'], sort=False):
        groups.append({'lottery_name': lottery, 'draw_number': str(draw_no), 'draw_date': date,
                       'numbers': sorted(set(g.number.astype(str))), 'rows': len(g)})
    return sorted(groups, key=lambda x: (x['lottery_name'], x['draw_date'], x['draw_number']))


def pattern_name(n):
    counts = sorted(Counter(n).values(), reverse=True)
    return { (4,): 'AAAA', (3,1): 'AAAB', (2,2): 'AABB / ABAB', (2,1,1): 'AABC', (1,1,1,1): 'ABCD' }.get(tuple(counts), 'Other')


def feature_counters(history):
    nums = [n for d in history for n in d['numbers']]
    recent_draws = history[-min(5, len(history)):]
    recent = [n for d in recent_draws for n in d['numbers']]
    pos = [Counter(n[p] for n in nums) for p in range(4)]
    pos_r = [Counter(n[p] for n in recent) for p in range(4)]
    pairs = [Counter(n[p:p+2] for n in nums) for p in range(3)]
    pairs_r = [Counter(n[p:p+2] for n in recent) for p in range(3)]
    triples = [Counter(n[p:p+3] for n in nums) for p in range(2)]
    exact = Counter(nums)
    last_seen = {}
    for i, d in enumerate(history):
        for n in d['numbers']:
            last_seen[n] = i
    return nums, recent, pos, pos_r, pairs, pairs_r, triples, exact, last_seen


def rank_candidates(history, weights=(.45,.25,.20,.10), top_n=100):
    if not history:
        raise ValueError('குறைந்தது ஒரு பழைய draw தேவை.')
    nums, recent, pos, pos_r, pairs, pairs_r, triples, exact, last_seen = feature_counters(history)
    total, rtotal, n_draws = max(1,len(nums)), max(1,len(recent)), len(history)
    w = np.array(weights, dtype=float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError('Weights அனைத்தும் 0 அல்லது அதற்கு மேல் இருக்க வேண்டும்; மொத்தம் 0 ஆக இருக்கக்கூடாது.')
    w = w / w.sum()
    rows = []
    for n in ALL_NUMBERS:
        position = sum((pos[p][n[p]]/total + pos_r[p][n[p]]/rtotal)/2 for p in range(4))/4
        pair = sum((pairs[p][n[p:p+2]]/total + pairs_r[p][n[p:p+2]]/rtotal)/2 for p in range(3))/3
        triplet = sum(triples[p][n[p:p+3]]/total for p in range(2))/2
        exact_score = (exact[n] + .5*sum(1 for x in recent if x == n))/total
        gap = n_draws - 1 - last_seen[n] if n in last_seen else n_draws
        recency = 1/(1+gap)
        rows.append((n,position,pair,triplet,exact_score,recency,gap))
    f = pd.DataFrame(rows, columns=['Number','Position score','Pair score','Triplet score','Exact history score','Recency descriptor','Draws since seen'])
    components = ['Position score','Pair score','Triplet score','Exact history score','Recency descriptor']
    for c in components:
        mx = f[c].max()
        f[c+'_norm'] = f[c]/mx if mx else 0.0
    # Existing V4 weighting is retained, with triplet as a transparent supporting feature.
    # Position, Pair, Exact, Recency weights are user-controlled; triplet is a modest fixed 5% blend.
    core = w[0]*f['Position score_norm'] + w[1]*f['Pair score_norm'] + w[2]*f['Exact history score_norm'] + w[3]*f['Recency descriptor_norm']
    f['Signal score'] = (0.95*core + 0.05*f['Triplet score_norm'])*100
    f['Pattern'] = f.Number.map(pattern_name)
    f['Digit sum'] = f.Number.map(lambda x: sum(map(int,x)))
    f['Odd digits'] = f.Number.map(lambda x: sum(int(c)%2 for c in x))
    f['Even digits'] = 4-f['Odd digits']
    f = f.sort_values(['Signal score','Number'], ascending=[False,True]).head(top_n).reset_index(drop=True)
    f.insert(0,'Rank',np.arange(1,len(f)+1))
    return f


def evaluate_walk_forward(groups, top_k=100, tests=8, history_window=20, weights=(.45,.25,.20,.10)):
    # Backtest independently within each lottery to prevent cross-lottery leakage.
    out=[]
    for lottery in sorted({g['lottery_name'] for g in groups}):
        lg = [g for g in groups if g['lottery_name']==lottery]
        eligible = list(range(max(history_window, len(lg)-tests), len(lg)))
        for i in eligible:
            hist = lg[max(0,i-history_window):i]
            if len(hist) < 2: continue
            ranked = rank_candidates(hist, weights, top_k)
            selected = set(ranked.Number)
            actual = set(lg[i]['numbers'])
            hits = sorted(selected & actual)
            exp = top_k*len(actual)/10000
            p_any = (1-(1-len(actual)/10000)**top_k)*100
            out.append({'Lottery':lottery,'Draw':lg[i]['draw_number'],'Date':lg[i]['draw_date'].strftime('%d-%m-%Y'),
                        'History draws':len(hist),'Actual unique numbers':len(actual),'Top-K':top_k,'Hits':len(hits),
                        'Hit numbers':', '.join(hits[:30]),'Random expected hits':exp,'Random chance ≥1 hit (%)':p_any})
    return pd.DataFrame(out)



def evaluate_b_ablation(groups, tests=3, history_window=4, top_k=100):
    """Compare B-only and existing feature rankings on identical chronological holdouts."""
    rows=[]
    for lottery in sorted({g['lottery_name'] for g in groups}):
        lg=[g for g in groups if g['lottery_name']==lottery]
        start=max(history_window, len(lg)-tests)
        for i in range(start, len(lg)):
            hist=lg[max(0,i-history_window):i]
            if len(hist)<2: continue
            actual=set(lg[i]['numbers'])
            # B-only ranking: higher experimental adjacent-pair log-lift first.
            btab=b_value_table(hist)
            bset=set(btab.head(top_k).Number)
            # Existing composite ranking, unchanged.
            ctab=rank_candidates(hist, top_n=top_k)
            cset=set(ctab.Number)
            # Pair-only baseline from the same historical feature counters.
            nums,recent,pos,pos_r,pairs,pairs_r,triples,exact,last_seen=feature_counters(hist)
            total=max(1,len(nums)); rtotal=max(1,len(recent))
            pair_rows=[]
            for n in ALL_NUMBERS:
                score=sum((pairs[p][n[p:p+2]]/total + pairs_r[p][n[p:p+2]]/rtotal)/2 for p in range(3))/3
                pair_rows.append((n,score))
            pair_rows.sort(key=lambda x:(-x[1],x[0]))
            pset={n for n,_ in pair_rows[:top_k]}
            expected=top_k*len(actual)/10000
            for method,selected in [('B-value only',bset),('Pair-frequency only',pset),('Composite V6',cset)]:
                rows.append({'Lottery':lottery,'Draw':lg[i]['draw_number'],'Method':method,'Top-K':top_k,
                             'Hits':len(selected & actual),'Random expected hits':expected})
    return pd.DataFrame(rows)

def summarize_digits(nums):
    c=Counter(''.join(nums))
    return pd.DataFrame({'Digit':list(DIGITS),'Count':[c[d] for d in DIGITS]})


def pair_table(nums, width=2):
    rows=[]
    for p in range(5-width):
        label=f'{p+1}–{p+width}'
        for pair,count in Counter(n[p:p+width] for n in nums).most_common(20):
            rows.append({'Position':label,'Pair' if width==2 else 'Triplet':pair,'Count':count})
    return pd.DataFrame(rows)

def b_value_table(history):
    """Experimental adjacent-pair lift index; not an RFXSignal formula or probability."""
    nums=[n for d in history for n in d['numbers']]
    if not nums:
        return pd.DataFrame(columns=['Number','B Value','Pair details'])
    nobs=len(nums); alpha=0.5
    pos_counts=[Counter(n[p] for n in nums) for p in range(4)]
    pair_counts=[Counter(n[p:p+2] for n in nums) for p in range(3)]
    rows=[]
    for candidate in ALL_NUMBERS:
        lifts=[]; details=[]
        for p in range(3):
            observed=pair_counts[p][candidate[p:p+2]]
            expected=(pos_counts[p][candidate[p]]*pos_counts[p+1][candidate[p+1]])/nobs
            # Smoothed log-lift: positive means observed pair exceeds independence expectation.
            lift=np.log((observed+alpha)/(expected+alpha))
            lifts.append(float(lift)); details.append(f"{candidate[p:p+2]}:{observed}/{expected:.2f}")
        rows.append((candidate,float(np.mean(lifts)), ' | '.join(details)))
    return pd.DataFrame(rows,columns=['Number','B Value','Pair details']).sort_values('B Value',ascending=False).reset_index(drop=True)

# Data input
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
lottery=st.sidebar.selectbox('லாட்டரி',lottery_options,index=0)
prize=st.sidebar.selectbox('பரிசு வகை',prize_options,index=0)
view=data.copy()
if lottery!='அனைத்தும்': view=view[view.lottery_name==lottery]
if prize!='அனைத்தும்': view=view[view.prize_tier==prize]
view=view.sort_values(['draw_date','lottery_name','draw_number']).reset_index(drop=True)
groups=build_groups(view)
if not groups: st.warning('இந்த filter-ல் தரவு இல்லை.'); st.stop()

c1,c2,c3,c4=st.columns(4)
c1.metric('மொத்த பதிவுகள்',f'{len(view):,}')
c2.metric('தனித்த 4 இலக்க எண்கள்',f'{view.number.nunique():,}')
c3.metric('டிராக்கள்',f'{len(groups):,}')
c4.metric('லாட்டரிகள்',f'{view.lottery_name.nunique():,}')

tabs=st.tabs(['Overview','Frequency','Pattern Lab','B-Value Research','Combined Ranking','Signal Generator','Historical Ranking','Backtesting','Data Quality'])

with tabs[0]:
    st.subheader('தரவு முன்னோட்டம்')
    st.dataframe(view,use_container_width=True,hide_index=True)
    st.download_button('சுத்திகரிக்கப்பட்ட CSV பதிவிறக்கு',view.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v6_clean_data.csv','text/csv')
    summary=pd.DataFrame([{'Lottery':g['lottery_name'],'Draw':g['draw_number'],'Date':g['draw_date'].strftime('%d-%m-%Y'),'Rows':g['rows'],'Unique numbers':len(g['numbers'])} for g in groups])
    st.subheader('டிரா சுருக்கம்'); st.dataframe(summary,use_container_width=True,hide_index=True)

with tabs[1]:
    st.subheader('Digit / Pair / Triplet Frequency')
    nums=view.number.astype(str).tolist()
    dc=summarize_digits(nums)
    st.bar_chart(dc.set_index('Digit')); st.dataframe(dc,use_container_width=True,hide_index=True)
    a,b=st.columns(2)
    with a: st.markdown('**Position-wise Pair Frequency**'); st.dataframe(pair_table(nums,2),use_container_width=True,hide_index=True)
    with b: st.markdown('**Position-wise Triplet Frequency**'); st.dataframe(pair_table(nums,3),use_container_width=True,hide_index=True)
    hot_n=st.slider('Hot / Cold ஆய்வுக்கான சமீபத்திய draw எண்ணிக்கை',1,min(40,len(groups)),min(10,len(groups)),key='hotwindow')
    recent_nums=[n for g in groups[-hot_n:] for n in g['numbers']]
    recent_c=Counter(''.join(recent_nums)); all_c=Counter(''.join(nums))
    hc=pd.DataFrame({'Digit':list(DIGITS),'Recent count':[recent_c[d] for d in DIGITS],'All-history count':[all_c[d] for d in DIGITS]})
    st.markdown('**Hot / Cold digit snapshot** (விளக்கப் புள்ளிவிவரம்; அடுத்த draw-ஐக் கணிக்காது)'); st.dataframe(hc,use_container_width=True,hide_index=True)

with tabs[2]:
    st.subheader('Pattern Lab — Shape, Sum, Parity, Reverse & Rotation')
    nums=view.number.astype(str).tolist()
    shape=pd.Series([pattern_name(n) for n in nums]).value_counts().rename_axis('Pattern').reset_index(name='Count')
    sums=pd.Series([sum(map(int,n)) for n in nums]).value_counts().sort_index().rename_axis('Digit sum').reset_index(name='Count')
    odd=Counter(sum(int(c)%2 for c in n) for n in nums)
    parity=pd.DataFrame([{'Odd digits':k,'Even digits':4-k,'Count':v} for k,v in sorted(odd.items())])
    x,y,z=st.columns(3)
    with x: st.markdown('**Number shape**'); st.dataframe(shape,use_container_width=True,hide_index=True)
    with y: st.markdown('**Digit sum**'); st.dataframe(sums,use_container_width=True,hide_index=True)
    with z: st.markdown('**Odd / Even**'); st.dataframe(parity,use_container_width=True,hide_index=True)
    rel=[]; present=set(nums)
    for n in sorted(present):
        transforms={'Reverse':n[::-1],'Left rotation':n[1:]+n[0],'Right rotation':n[-1]+n[:3]}
        for kind,t in transforms.items():
            if t in present: rel.append({'Relationship':kind,'Number':n,'Related':t})
    st.markdown('**Reverse / Rotation relationships**'); st.dataframe(pd.DataFrame(rel).drop_duplicates() if rel else pd.DataFrame(columns=['Relationship','Number','Related']),use_container_width=True,hide_index=True)
    # Consecutive-draw overlap computed within each lottery only.
    overlap=[]
    for lot in sorted({g['lottery_name'] for g in groups}):
        lg=[g for g in groups if g['lottery_name']==lot]
        for prev,cur in zip(lg,lg[1:]):
            overlap.append({'Lottery':lot,'Previous draw':prev['draw_number'],'Current draw':cur['draw_number'],'Repeated exact numbers':len(set(prev['numbers'])&set(cur['numbers']))})
    st.markdown('**Consecutive draw overlap**'); st.dataframe(pd.DataFrame(overlap),use_container_width=True,hide_index=True)

with tabs[3]:
    st.subheader('B-Value Research — Experimental Pair Lift Index')
    st.warning('இந்த B Value நாமே வரையறுத்துள்ள ஆராய்ச்சி அளவுகோல். RFXSignal-ன் ரகசிய/அதிகாரப்பூர்வ formula அல்ல; வெற்றி probability-யும் அல்ல.')
    st.write('வரையறை: ஒவ்வொரு adjacent digit pair-க்கும் observed frequency-ஐ, தனித்த digit frequency-களிலிருந்து எதிர்பார்க்கப்படும் frequency-யுடன் ஒப்பிட்டு smoothed log-lift கணக்கிடப்படுகிறது. மூன்று pair lift-களின் சராசரியே B Value.')
    bl=st.selectbox('B-Value lottery',[x for x in lottery_options if x!='அனைத்தும்'],key='b_lottery')
    blg=[g for g in groups if g['lottery_name']==bl]
    if len(blg)>=2:
        bw=st.slider('B-Value history draws',2,len(blg),min(20,len(blg)),key='b_window')
        bh=blg[-bw:]
        with st.spinner('10,000 candidates-க்கு experimental B Value கணக்கிடப்படுகிறது...'):
            bt=b_value_table(bh)
        st.caption(f'History: {len(bh)} draws | {sum(len(g["numbers"]) for g in bh):,} unique draw-number occurrences')
        st.dataframe(bt.head(100),use_container_width=True,hide_index=True)
        st.download_button('B-Value CSV பதிவிறக்கு',bt.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v6_b_value.csv','text/csv')
        chosen=st.text_input('ஒரு 4 இலக்க எண்ணின் B Value பார்க்க',value='4412',max_chars=4,key='b_lookup')
        if chosen.isdigit() and len(chosen)==4:
            row=bt[bt.Number==chosen]
            if not row.empty:
                st.metric(f'{chosen} — Experimental B Value',f'{row.iloc[0]["B Value"]:.4f}')
                st.write(row.iloc[0]['Pair details'])
    else:
        st.info('இந்த lottery-க்கு குறைந்தது 2 draws தேவை.')

with tabs[4]:
    st.subheader('🔬 Combined B-Value + Signal Ranking')
    st.write('B-Value ranking மற்றும் V6 Signal ranking ஆகியவற்றை ஒரே 10,000 எண்ணுக்கான பட்டியலில் இணைத்து ஒப்பிடுகிறது. ஒவ்வொரு முறையின் rank percentile-ஐ தனித்தனியாக normalize செய்து, தேர்ந்தெடுத்த weight அடிப்படையில் Combined Research Score கணக்கிடப்படுகிறது.')
    st.warning('இது ஆராய்ச்சி ranking மட்டுமே. இரண்டு வரலாற்று அளவுகோல்கள் ஒன்றாக வந்தாலும் அடுத்த லாட்டரி முடிவை கணிக்கவோ வெற்றி வாய்ப்பை அதிகரிக்கவோ நிரூபிக்காது.')
    fusion_lot=st.selectbox('Combined analysis lottery',[x for x in lottery_options if x!='அனைத்தும்'],key='fusion_lottery')
    flg=[g for g in groups if g['lottery_name']==fusion_lot]
    if len(flg)>=3:
        fw=st.slider('Analysis history draws',2,min(40,len(flg)-1),min(6,len(flg)-1),key='fusion_window')
        ftop=st.slider('Combined shortlist size',10,200,50,10,key='fusion_top')
        bwgt=st.slider('B-Value weight (%)',0,100,50,5,key='fusion_bweight')
        swgt=100-bwgt
        st.caption(f'B-Value {bwgt}%  |  Signal ranking {swgt}%')
        fhist=flg[-(fw+1):-1]
        with st.spinner('B-Value மற்றும் Signal scores கணக்கிடப்படுகின்றன...'):
            bfull=b_value_table(fhist)[['Number','B Value']].copy()
            sfull=rank_candidates(fhist,top_n=10000)[['Number','Signal score']].copy()
            fused=bfull.merge(sfull,on='Number',how='inner')
            fused['B rank']=fused['B Value'].rank(method='min',ascending=False).astype(int)
            fused['Signal rank']=fused['Signal score'].rank(method='min',ascending=False).astype(int)
            fused['B percentile']=(100*(1-(fused['B rank']-1)/9999)).clip(0,100)
            fused['Signal percentile']=(100*(1-(fused['Signal rank']-1)/9999)).clip(0,100)
            fused['Combined research score']=(bwgt*fused['B percentile']+swgt*fused['Signal percentile'])/100
            fused['Rank agreement']=abs(fused['B rank']-fused['Signal rank'])
            fused=fused.sort_values(['Combined research score','Number'],ascending=[False,True]).reset_index(drop=True)
            fused.insert(0,'Combined rank',np.arange(1,len(fused)+1))
        st.caption(f'{fusion_lot} | பயன்படுத்திய முந்தைய draws: {len(fhist)} | முழு candidate universe: 10,000')
        st.dataframe(fused.head(ftop),use_container_width=True,hide_index=True)
        btop=set(bfull.nsmallest(ftop,'B Value',keep='all').Number.head(ftop))
        stop=set(sfull.nlargest(ftop,'Signal score',keep='all').Number.head(ftop))
        common=sorted(btop & stop)
        a,b,c=st.columns(3)
        a.metric('B Top பட்டியல்',len(btop)); b.metric('Signal Top பட்டியல்',len(stop)); c.metric('இரண்டிலும் பொதுவானவை',len(common))
        if common:
            st.markdown('**இரண்டு முறைகளிலும் இடம்பெறும் எண்கள்**')
            st.write(', '.join(common))
        else:
            st.info('தற்போதைய Top பட்டியல்களில் பொதுவான எண் இல்லை.')
        st.download_button('Combined ranking CSV பதிவிறக்கு',fused.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v6_2_combined_ranking.csv','text/csv')
        st.download_button('Common candidates CSV பதிவிறக்கு',pd.DataFrame({'Number':common}).to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v6_2_common_candidates.csv','text/csv')
    else:
        st.info('Combined ranking உருவாக்க குறைந்தது 3 பழைய draws தேவை.')

with tabs[5]:
    st.subheader('⚡ Smart Signal Generator')
    st.caption('ஒரே லாட்டரியின் முந்தைய draw-களை மட்டுமே கொண்டு ranking உருவாக்கப்படுகிறது. Signal score probability அல்ல.')
    selected_lot=st.selectbox('Signal உருவாக்க வேண்டிய லாட்டரி',[x for x in lottery_options if x!='அனைத்தும்'],key='signal_lottery')
    lg=[g for g in groups if g['lottery_name']==selected_lot]
    if len(lg)<3: st.warning('Signal உருவாக்க குறைந்தது 3 draw-கள் தேவை.')
    else:
        hist_n=st.slider('பயன்படுத்த வேண்டிய முந்தைய draws',2,min(40,len(lg)-1),min(20,len(lg)-1),key='signal_hist')
        topn=st.slider('Candidate பட்டியல் அளவு',10,200,50,10,key='signal_top')
        st.markdown('**Score weights — மொத்தம் தானாக 100% ஆக normalize செய்யப்படும்**')
        w1,w2,w3,w4=st.columns(4)
        wp=w1.slider('Position',0.0,1.0,.45,.05,key='swp')
        wpair=w2.slider('Pair',0.0,1.0,.25,.05,key='swpair')
        wh=w3.slider('Exact history',0.0,1.0,.20,.05,key='swh')
        wr=w4.slider('Recency descriptor',0.0,1.0,.10,.05,key='swr')
        if st.button('Generate RMK V6 Signals',type='primary'):
            if wp+wpair+wh+wr<=0: st.error('குறைந்தது ஒரு weight 0-ஐ விட அதிகமாக இருக்க வேண்டும்.')
            else:
                with st.spinner('10,000 நான்கு இலக்க candidates மதிப்பிடப்படுகின்றன...'):
                    hist=lg[-(hist_n+1):-1]
                    ranked=rank_candidates(hist,(wp,wpair,wh,wr),topn)
                    ranked.insert(1,'Signal label',[f'RMK-{i:02d}' for i in range(1,len(ranked)+1)])
                    st.success(f'{len(ranked)} candidates. {selected_lot} | பயன்படுத்திய பழைய draws: {len(hist)}')
                    st.dataframe(ranked[['Rank','Signal label','Number','Signal score','Pattern','Digit sum','Odd digits','Draws since seen','Position score','Pair score','Triplet score']],use_container_width=True,hide_index=True)
                    st.download_button('V6.2 Signal CSV பதிவிறக்கு',ranked.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v6_signals.csv','text/csv')
                    st.info('Score என்பது candidate ranking-க்கான அளவுகோல் மட்டுமே. 90 score = 90% வெற்றி வாய்ப்பு என்று பொருள் இல்லை.')

with tabs[6]:
    st.subheader('Historical Ranking')
    selected_lot=st.selectbox('Ranking lottery',[x for x in lottery_options if x!='அனைத்தும்'],key='rank_lottery')
    lg=[g for g in groups if g['lottery_name']==selected_lot]
    if len(lg)>=2:
        look=st.slider('Lookback draws',1,min(40,len(lg)-1),min(20,len(lg)-1),key='ranklook')
        top=st.slider('Top candidates',10,100,30,5,key='ranktop')
        hist=lg[:-1][-look:]
        ranked=rank_candidates(hist,top_n=top)
        st.dataframe(ranked,use_container_width=True,hide_index=True)
        st.download_button('Historical ranking CSV',ranked.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v6_historical_ranking.csv','text/csv')
    else: st.warning('இந்த லாட்டரிக்கு போதுமான draws இல்லை.')

with tabs[7]:
    st.subheader('Walk-forward Backtesting')
    st.write('ஒவ்வொரு லாட்டரியிலும் chronological முறையில், target draw-க்கு முந்தைய முடிவுகள் மட்டுமே பயன்படுத்தப்படுகின்றன. வேறு லாட்டரிகளின் முடிவுகள் கலக்கப்படாது.')
    min_per=min([sum(g['lottery_name']==lot for g in groups) for lot in {g['lottery_name'] for g in groups}])
    tests=st.slider('ஒவ்வொரு லாட்டரியிலும் கடைசி draws எத்தனை சோதிக்க?',1,5,3)
    window=st.slider('ஒவ்வொரு சோதனைக்கும் history window',2, min(40,max(2,min_per-1)), min(4,max(2,min_per-1)))
    k=st.slider('ஒவ்வொரு draw-க்கும் candidate எண்ணிக்கை (Top-K)',10,500,100,10)
    if st.button('Run V6.2 Walk-forward Backtest',type='primary'):
        with st.spinner('ஒவ்வொரு lottery-யையும் தனித்தனியாகச் சோதிக்கிறது...'):
            result=evaluate_walk_forward(groups,k,tests,window)
        if result.empty: st.warning('இந்த அமைப்பில் சோதிக்க போதுமான பழைய draws இல்லை.')
        else:
            hits=int(result.Hits.sum()); draws=len(result); anyhit=int((result.Hits>0).sum()); expected=float(result['Random expected hits'].sum())
            a,b,c,d=st.columns(4)
            a.metric('மொத்த exact hits',hits); b.metric('குறைந்தது 1 hit வந்த draws',f'{anyhit}/{draws}')
            c.metric('Random expected hits',f'{expected:.2f}'); d.metric('சோதிக்கப்பட்ட draws',draws)
            st.dataframe(result,use_container_width=True,hide_index=True)
            st.download_button('Backtest CSV பதிவிறக்கு',result.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v6_backtest.csv','text/csv')
            if expected>0: st.metric('Hits / Random expected',f'{hits/expected:.2f}x')
            st.caption('சிறிய sample-இல் நல்ல அல்லது மோசமான முடிவு நிலையான predictive edge-ஐ நிரூபிக்காது. Random expected என்பது Top-K × அந்த draw-இன் unique winning numbers / 10,000 என்ற baseline.')

    st.markdown('---')
    st.subheader('B-Value தனிப்பட்ட Backtesting & Ablation')
    st.caption('B-only, Pair-only, Composite V6 ஆகிய மூன்று முறைகளையும் ஒரே chronological holdout draws-ல் ஒப்பிடுகிறது. இது exploratory test; probability அல்லது எதிர்கால வெற்றிக்கான உத்தரவாதம் அல்ல.')
    ab_tests=st.slider('Ablation: ஒவ்வொரு lottery-யிலும் கடைசி draws',1,5,3,key='ab_tests')
    ab_window=st.slider('Ablation: history window',2,min(40,max(2,min_per-1)),min(4,max(2,min_per-1)),key='ab_window')
    ab_k=st.slider('Ablation: Top-K',10,500,100,10,key='ab_k')
    if st.button('Run B-Value comparison',type='secondary'):
        with st.spinner('B-only, Pair-only, Composite V6 முறைகளை ஒரே holdout-ல் ஒப்பிடுகிறது...'):
            ab=evaluate_b_ablation(groups,ab_tests,ab_window,ab_k)
        if ab.empty:
            st.warning('போதுமான historical draws இல்லை.')
        else:
            summary=ab.groupby('Method').agg(**{'Total hits':('Hits','sum'),'Random expected':('Random expected hits','sum'),'Test rows':('Draw','count')}).reset_index()
            summary['Hits / random expected']=summary['Total hits']/summary['Random expected'].replace(0,np.nan)
            st.dataframe(summary,use_container_width=True,hide_index=True)
            st.dataframe(ab,use_container_width=True,hide_index=True)
            st.download_button('B-Value comparison CSV பதிவிறக்கு',ab.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v6_b_value_backtest.csv','text/csv')
            st.info('இந்த ஒப்பீடு B-value formula-வின் வரலாற்று ranking-ஐ மட்டும் சோதிக்கிறது. சிறிய sample-ல் வேறுபாடு சீரற்ற மாறுபாடாக இருக்கலாம்.')

with tabs[8]:
    st.subheader('Data Quality & Integrity')
    st.write(f"தேதி வரம்பு: {data.draw_date.min():%d-%m-%Y} முதல் {data.draw_date.max():%d-%m-%Y}")
    st.write(f"மொத்த raw rows: {len(data):,} | unique draws: {data[['lottery_name','draw_number','draw_date']].drop_duplicates().shape[0]:,}")
    st.write('Lottery-wise summary')
    st.dataframe(data.groupby('lottery_name').agg(Records=('number','size'),Unique_numbers=('number','nunique'),Draws=('draw_number','nunique'),First_date=('draw_date','min'),Last_date=('draw_date','max')).reset_index(),use_container_width=True,hide_index=True)
    dup_count=int(data.duplicated().sum())
    st.write(f'Exact duplicate rows remaining: {dup_count}')
    st.write('Four-digit validation: ' + ('PASS' if data.number.str.fullmatch(r'\d{4}').all() else 'FAIL'))
    st.write('Date validation: ' + ('PASS' if data.draw_date.notna().all() else 'FAIL'))
    st.info('CSV upload செய்யும்போது leading zeroes பாதுகாக்கப்படும்; தவறான தேதி அல்லது 4 இலக்கமல்லாத எண்கள் இருந்தால் import நிறுத்தப்படும்.')

st.sidebar.markdown('---')
st.sidebar.caption('RMK AI V6.1 | Research, Ranking & Validation — not a lottery prediction guarantee')
