import streamlit as st
import re
import pandas as pd
import numpy as np
from collections import Counter
from pathlib import Path
from io import BytesIO
from pypdf import PdfReader

st.set_page_config(page_title='RMK AI V9', page_icon='🎯', layout='wide')
ALL_NUMBERS = [f'{i:04d}' for i in range(10000)]
REQUIRED = ['draw_date', 'lottery_name', 'draw_number', 'prize_tier', 'number']

st.title('🎯 RMK AI V9 — Number Research & Import Lab')
st.caption('Historical pattern analysis • Candidate ranking • Transparent walk-forward testing')
st.warning('குறிப்பு: லாட்டரி முடிவுகள் சீரற்றவை. இந்த AI வரலாற்றுத் தரவின் அடிப்படையில் எண்களைத் தரவரிசைப்படுத்தும் ஆய்வுக் கருவி மட்டுமே; வெற்றி வாய்ப்பு அல்லது அடுத்த முடிவை உறுதி செய்யாது. பணம் செலவழிக்கும் முடிவுக்கு இதை நம்ப வேண்டாம்.')

@st.cache_data(show_spinner=False)
def load_csv(raw_bytes):
    df = pd.read_csv(BytesIO(raw_bytes), dtype=str, encoding='utf-8-sig')
    aliases = {str(c).strip().lower().replace(' ', '_'): c for c in df.columns}
    choices = {
        'draw_date': ['draw_date', 'date'], 'lottery_name': ['lottery_name', 'lottery'],
        'draw_number': ['draw_number', 'draw_no'], 'prize_tier': ['prize_tier', 'prize', 'prize_category'],
        'number': ['number', 'winning_number', 'drawn_number']}
    rename = {}
    for target, names in choices.items():
        col = next((aliases[n] for n in names if n in aliases), None)
        if col is None: raise ValueError(f'காணாமல் உள்ள column: {target}')
        rename[col] = target
    df = df.rename(columns=rename)[REQUIRED].copy()
    df['draw_date'] = pd.to_datetime(df['draw_date'], errors='coerce', dayfirst=True)
    for c in ['lottery_name','draw_number','prize_tier']:
        df[c] = df[c].fillna('').astype(str).str.strip()
    raw = df['number'].fillna('').astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.replace(r'\s+', '', regex=True)
    df['number'] = raw.str.zfill(4)
    bad = df.draw_date.isna() | ~df.number.str.fullmatch(r'\d{4}') | df[['lottery_name','draw_number','prize_tier']].eq('').any(axis=1)
    if bad.any(): raise ValueError(f'{int(bad.sum())} தவறான rows உள்ளன. தேதி / பெயர் / 4 இலக்க எண்ணைச் சரிபார்க்கவும்.')
    return df.drop_duplicates().sort_values(['lottery_name','draw_date','draw_number','prize_tier','number']).reset_index(drop=True)


def build_groups(df):
    out=[]
    for (lot, draw, date), g in df.groupby(['lottery_name','draw_number','draw_date'], sort=False):
        out.append({'lottery_name':lot,'draw_number':str(draw),'draw_date':date,'numbers':sorted(set(g.number.astype(str))),'rows':len(g)})
    return sorted(out,key=lambda x:(x['lottery_name'],x['draw_date'],x['draw_number']))


def pattern_name(n):
    c=sorted(Counter(n).values(),reverse=True)
    return {(4,):'AAAA',(3,1):'AAAB',(2,2):'AABB / ABAB',(2,1,1):'AABC',(1,1,1,1):'ABCD'}.get(tuple(c),'Other')


def minmax(a):
    a=np.asarray(a,dtype=float); lo=float(np.min(a)); hi=float(np.max(a))
    return (a-lo)/(hi-lo) if hi>lo else np.zeros_like(a)


def rank_candidates(history, top_n=100, weights=(.28,.25,.17,.15,.10,.05)):
    """Transparent heuristic ranking; weights: position, pair, triplet, recent, exact, pattern."""
    if not history: raise ValueError('முந்தைய draw தரவு இல்லை.')
    nums=[n for d in history for n in d['numbers']]
    recent_draws=history[-min(5,len(history)):]
    recent=[n for d in recent_draws for n in d['numbers']]
    pos=[Counter(n[p] for n in nums) for p in range(4)]
    posr=[Counter(n[p] for n in recent) for p in range(4)]
    pairs=[Counter(n[p:p+2] for n in nums) for p in range(3)]
    pairsr=[Counter(n[p:p+2] for n in recent) for p in range(3)]
    triples=[Counter(n[p:p+3] for n in nums) for p in range(2)]
    exact=Counter(nums); recent_exact=Counter(recent)
    shape=Counter(pattern_name(n) for n in nums)
    total=max(1,len(nums)); rtotal=max(1,len(recent)); sh_total=max(1,sum(shape.values()))
    rows=[]
    for n in ALL_NUMBERS:
        position=np.mean([(pos[p][n[p]]/total + posr[p][n[p]]/rtotal)/2 for p in range(4)])
        pair=np.mean([(pairs[p][n[p:p+2]]/total + pairsr[p][n[p:p+2]]/rtotal)/2 for p in range(3)])
        triplet=np.mean([triples[p][n[p:p+3]]/total for p in range(2)])
        recent_score=sum(recent_exact[n] * 2 + sum(1 for x in recent if x[p:p+2]==n[p:p+2]) for p in range(1))/max(1,rtotal*3)
        exact_score=(exact[n]+0.5*recent_exact[n])/total
        shape_score=shape[pattern_name(n)]/sh_total
        rows.append((n,position,pair,triplet,recent_score,exact_score,shape_score))
    f=pd.DataFrame(rows,columns=['Number','Position score','Pair score','Triplet score','Recent pattern score','Exact history score','Shape score'])
    components=['Position score','Pair score','Triplet score','Recent pattern score','Exact history score','Shape score']
    normalized=[]
    for c in components:
        f[c+' (norm)']=minmax(f[c].values); normalized.append(f[c+' (norm)'].values)
    w=np.asarray(weights,dtype=float); w=w/w.sum()
    f['AI score']=sum(wi*arr for wi,arr in zip(w,normalized))*100
    f['Pattern']=f.Number.map(pattern_name)
    f['Digit sum']=f.Number.map(lambda x:sum(map(int,x)))
    f['Odd digits']=f.Number.map(lambda x:sum(int(c)%2 for c in x))
    f['Even digits']=4-f['Odd digits']
    f=f.sort_values(['AI score','Number'],ascending=[False,True]).head(top_n).reset_index(drop=True)
    f.insert(0,'Rank',np.arange(1,len(f)+1))
    return f


def backtest(groups, tests=3, window=10, top_k=100):
    rows=[]
    for lot in sorted({g['lottery_name'] for g in groups}):
        lg=[g for g in groups if g['lottery_name']==lot]
        start=max(window,len(lg)-tests)
        for i in range(start,len(lg)):
            hist=lg[max(0,i-window):i]
            if len(hist)<2: continue
            ranked=rank_candidates(hist,top_k)
            actual=set(lg[i]['numbers']); selected=set(ranked.Number)
            exp=top_k*len(actual)/10000
            rows.append({'Lottery':lot,'Draw':lg[i]['draw_number'],'Date':lg[i]['draw_date'].strftime('%d-%m-%Y'),'History draws':len(hist),'Top-K':top_k,'Actual unique numbers':len(actual),'Exact hits':len(selected&actual),'Hit numbers':', '.join(sorted(selected&actual)),'Random expected hits':exp})
    return pd.DataFrame(rows)


def parse_kerala_pdf(pdf_bytes, lottery_name, draw_number, draw_date):
    """Extract 4-digit ending numbers from Kerala lottery result PDF prize sections."""
    reader = PdfReader(BytesIO(pdf_bytes))
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    if not full_text.strip():
        raise ValueError("PDF-இல் வாசிக்கக்கூடிய text இல்லை. Scan/image PDF என்றால் OCR தேவை.")
    # Capture prize section ranges; official PDFs label these as 4th/5th... Prize.
    matches = list(re.finditer(
        r"(?im)^\s*(4th|5th|6th|7th|8th|9th)\s+PRIZE\b",
        full_text
    ))
    rows = []
    for i, match in enumerate(matches):
        tier = match.group(1).lower()
        end = matches[i+1].start() if i+1 < len(matches) else len(full_text)
        section = full_text[match.end():end]
        # Keep only number blocks in the "tickets ending" portion where possible.
        anchor = re.search(r"FOR THE TICKETS ENDING WITH FOLLOWING NUMBERS", section, re.I)
        if anchor:
            section = section[anchor.end():]
        # Stop at next major heading/page boilerplate if a tier's block runs long.
        section = re.split(r"(?im)^\s*(?:CONSOLATION|1st PRIZE|2nd PRIZE|3rd PRIZE|AGENT|DIRECTOR)", section)[0]
        nums = re.findall(r"(?<!\d)\d{4}(?!\d)", section)
        # Kerala result PDFs print the prize amount near the number list.
        # These amounts are not ticket-ending numbers.
        prize_amount_tokens = {"5000", "2000", "1000"}
        nums = [n for n in nums if n not in prize_amount_tokens]
        # Exclude duplicates; retain leading zeroes.
        for n in dict.fromkeys(nums):
            rows.append({
                "draw_date": pd.to_datetime(draw_date, dayfirst=True, errors="raise").strftime("%Y-%m-%d"),
                "lottery_name": str(lottery_name).strip(),
                "draw_number": str(draw_number).strip(),
                "prize_tier": f"{tier.title()} Prize",
                "number": n
            })
    if not rows:
        raise ValueError("4th–9th பரிசுப் பிரிவுகளில் 4 இலக்க எண்கள் கண்டறியப்படவில்லை. PDF வடிவம் வேறுபட்டிருக்கலாம்.")
    result = pd.DataFrame(rows, columns=REQUIRED).drop_duplicates()
    if result["number"].str.fullmatch(r"\d{4}").all() is False:
        raise ValueError("எண் சரிபார்ப்பு தோல்வியடைந்தது.")
    return result

# Load data
st.sidebar.header('தரவு')
up=st.sidebar.file_uploader('முடிவுகள் CSV பதிவேற்று',type=['csv'])
default=Path(__file__).with_name('rmk_ai_data_template.csv')
try:
    if up is not None:
        data=load_csv(up.getvalue())
        st.session_state["rmk_v9_data"] = data
    elif "rmk_v9_data" in st.session_state:
        data=st.session_state["rmk_v9_data"].copy()
    elif default.exists():
        data=load_csv(default.read_bytes())
    else:
        data=pd.DataFrame(columns=REQUIRED)
except Exception as e:
    st.error(f'CSV பிழை: {e}'); st.stop()
if data.empty:
    st.info('CSV பதிவேற்றவும். Columns: draw_date, lottery_name, draw_number, prize_tier, number'); st.stop()

st.sidebar.subheader('வடிகட்டிகள்')
lots=['அனைத்தும்']+sorted(data.lottery_name.unique().tolist())
prizes=['அனைத்தும்']+sorted(data.prize_tier.unique().tolist())
lot_filter=st.sidebar.selectbox('லாட்டரி',lots)
prize_filter=st.sidebar.selectbox('பரிசு வகை',prizes)
view=data.copy()
if lot_filter!='அனைத்தும்': view=view[view.lottery_name==lot_filter]
if prize_filter!='அனைத்தும்': view=view[view.prize_tier==prize_filter]
view=view.sort_values(['draw_date','lottery_name','draw_number']).reset_index(drop=True)
groups=build_groups(view)
if not groups: st.warning('இந்த வடிகட்டியில் தரவு இல்லை.'); st.stop()

m=st.columns(4)
m[0].metric('மொத்த பதிவுகள்',f'{len(view):,}'); m[1].metric('தனித்த எண்கள்',f'{view.number.nunique():,}'); m[2].metric('Draws',len(groups)); m[3].metric('Lotteries',view.lottery_name.nunique())

tabs=st.tabs(['Overview','Digit & Pair Analysis','Pattern Lab','AI Number Guess','Historical Ranking','Backtesting','Data Quality','PDF Smart Import','Ponkudam Import'])
with tabs[0]:
    st.subheader('தரவு முன்னோட்டம்'); st.dataframe(view,use_container_width=True,hide_index=True)
    st.download_button('Clean CSV பதிவிறக்கு',view.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v7_clean_data.csv','text/csv')
    summary=pd.DataFrame([{'Lottery':g['lottery_name'],'Draw':g['draw_number'],'Date':g['draw_date'].strftime('%d-%m-%Y'),'Rows':g['rows'],'Unique numbers':len(g['numbers'])} for g in groups])
    st.subheader('Draw சுருக்கம்'); st.dataframe(summary,use_container_width=True,hide_index=True)
with tabs[1]:
    nums=view.number.astype(str).tolist()
    c=Counter(''.join(nums)); digit=pd.DataFrame({'Digit':list('0123456789'),'Count':[c[str(i)] for i in range(10)]})
    st.subheader('Digit Frequency'); st.bar_chart(digit.set_index('Digit')); st.dataframe(digit,use_container_width=True,hide_index=True)
    posrows=[]
    for p in range(4):
        pc=Counter(n[p] for n in nums)
        for d,count in pc.most_common(): posrows.append({'Position':f'{p+1}வது இடம்','Digit':d,'Count':count})
    st.subheader('Position-wise Digit Frequency'); st.dataframe(pd.DataFrame(posrows),use_container_width=True,hide_index=True)
    pairrows=[]
    for p in range(3):
        for pair,count in Counter(n[p:p+2] for n in nums).most_common(25): pairrows.append({'Position':f'{p+1}-{p+2}','Pair':pair,'Count':count})
    st.subheader('Pair Frequency'); st.dataframe(pd.DataFrame(pairrows),use_container_width=True,hide_index=True)
    triprows=[]
    for p in range(2):
        for tri,count in Counter(n[p:p+3] for n in nums).most_common(20): triprows.append({'Position':f'{p+1}-{p+3}','Triplet':tri,'Count':count})
    st.subheader('Triplet Frequency'); st.dataframe(pd.DataFrame(triprows),use_container_width=True,hide_index=True)
with tabs[2]:
    nums=view.number.astype(str).tolist()
    shape=pd.Series([pattern_name(n) for n in nums]).value_counts().rename_axis('Pattern').reset_index(name='Count')
    sums=pd.Series([sum(map(int,n)) for n in nums]).value_counts().sort_index().rename_axis('Digit sum').reset_index(name='Count')
    st.subheader('Number Pattern'); st.dataframe(shape,use_container_width=True,hide_index=True)
    st.subheader('Digit Sum'); st.dataframe(sums,use_container_width=True,hide_index=True)
    rel=[]; present=set(nums)
    for n in sorted(present):
        for label,t in [('Reverse',n[::-1]),('Left rotation',n[1:]+n[0]),('Right rotation',n[-1]+n[:3])]:
            if t in present: rel.append({'Relationship':label,'Number':n,'Related':t})
    st.subheader('Reverse / Rotation matches'); st.dataframe(pd.DataFrame(rel),use_container_width=True,hide_index=True)
with tabs[3]:
    st.subheader('🤖 RMK AI — 4 இலக்க எண் தரவரிசை')
    st.caption('AI score என்பது ஆறு வரலாற்று அம்சங்களின் கலவை; நிகழ்தகவு அல்ல.')
    selected=st.selectbox('லாட்டரி தேர்வு',lots,key='ai_lot')
    if selected=='அனைத்தும்':
        # Combine every lottery's draw history in chronological order.
        # Draws from different lotteries on the same date remain separate events.
        lg=sorted(groups,key=lambda g:(g['draw_date'],g['lottery_name'],g['draw_number']))
        st.caption('அனைத்தும் தேர்வு: 7 லாட்டரிகளின் வரலாற்று Draw-களையும் காலவரிசைப்படி ஒன்றாக ஆய்வு செய்கிறது.')
    else:
        lg=[g for g in groups if g['lottery_name']==selected]
    if len(lg)<3: st.warning('குறைந்தது 3 பழைய draws தேவை.')
    else:
        hist_n=st.slider('ஆய்வுக்குப் பயன்படுத்தும் முந்தைய draws',2,min(40,len(lg)-1),min(10,len(lg)-1),key='ai_hist')
        top_n=st.select_slider('எத்தனை எண்கள் காட்ட வேண்டும்?',options=[10,25,50,100,200],value=50)
        st.markdown('**AI ஆய்வு எடை (மொத்தம் தானாக 100% ஆகும்)**')
        cols=st.columns(3)
        w1=cols[0].slider('Position',0,100,28,key='v7w1'); w2=cols[1].slider('Pair',0,100,25,key='v7w2'); w3=cols[2].slider('Triplet',0,100,17,key='v7w3')
        cols=st.columns(3)
        w4=cols[0].slider('Recent pattern',0,100,15,key='v7w4'); w5=cols[1].slider('Exact history',0,100,10,key='v7w5'); w6=cols[2].slider('Number shape',0,100,5,key='v7w6')
        if st.button('🚀 Generate RMK AI V7 Numbers',type='primary'):
            if sum([w1,w2,w3,w4,w5,w6])==0: st.error('குறைந்தது ஒரு எடையாவது 0-ஐ விட அதிகமாக இருக்க வேண்டும்.')
            else:
                hist=lg[-(hist_n+1):-1]
                with st.spinner('10,000 நான்கு இலக்க எண்களையும் ஆய்வு செய்கிறது...'):
                    ranked=rank_candidates(hist,top_n,(w1,w2,w3,w4,w5,w6))
                st.success(f'{selected} | பயன்படுத்திய பழைய draws: {len(hist)} | உருவாக்கிய பட்டியல்: {len(ranked)}')
                st.dataframe(ranked,use_container_width=True,hide_index=True)
                st.download_button('RMK AI V7 Guess CSV பதிவிறக்கு',ranked.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v7_guesses.csv','text/csv')
                st.info('தரவரிசை என்பது வரலாற்று ஒற்றுமை மதிப்பீடு மட்டுமே. அதிக score பெற்ற எண் அடுத்த draw-ல் வருவதற்கான உறுதி அல்லது probability அல்ல.')
with tabs[4]:
    st.subheader('Historical Ranking')
    selected=st.selectbox('லாட்டரி',[x for x in lots if x!='அனைத்தும்'],key='hist_lot')
    lg=[g for g in groups if g['lottery_name']==selected]
    if len(lg)>=2:
        n=st.slider('பழைய draws எண்ணிக்கை',1,min(40,len(lg)-1),min(10,len(lg)-1),key='hist_n')
        top=st.slider('Top candidates',10,100,30,5,key='hist_top')
        result=rank_candidates(lg[:-1][-n:],top)
        st.dataframe(result,use_container_width=True,hide_index=True)
        st.download_button('Historical ranking CSV',result.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v7_historical.csv','text/csv')
    else: st.info('போதுமான draws இல்லை.')
with tabs[5]:
    st.subheader('Chronological Walk-forward Backtesting')
    st.write('ஒவ்வொரு சோதனை draw-க்கும் அதற்கு முந்தைய அதே லாட்டரியின் முடிவுகள் மட்டுமே பயன்படுத்தப்படும்.')
    min_count=min(sum(g['lottery_name']==x for g in groups) for x in {g['lottery_name'] for g in groups})
    tests=st.slider('ஒவ்வொரு லாட்டரியிலும் கடைசி எத்தனை draws?',1,min(5,max(1,min_count-2)),min(3,max(1,min_count-2)))
    window=st.slider('History window',2,min(40,max(2,min_count-1)),min(10,max(2,min_count-1)))
    k=st.slider('ஒவ்வொரு draw-க்கும் Top-K candidates',10,500,100,10)
    if st.button('Run V7 Backtest',type='primary'):
        with st.spinner('பழைய முடிவுகளை காலவரிசைப்படி சோதிக்கிறது...'): result=backtest(groups,tests,window,k)
        if result.empty: st.warning('சோதிக்க போதுமான தரவு இல்லை.')
        else:
            hits=int(result['Exact hits'].sum()); expected=float(result['Random expected hits'].sum()); anyhit=int((result['Exact hits']>0).sum())
            a,b,c,d=st.columns(4); a.metric('மொத்த exact hits',hits); b.metric('Hit உள்ள draws',f'{anyhit}/{len(result)}'); c.metric('Random baseline',f'{expected:.2f}'); d.metric('Test draws',len(result))
            st.dataframe(result,use_container_width=True,hide_index=True)
            if expected>0: st.metric('AI hits / Random baseline',f'{hits/expected:.2f}x')
            st.download_button('V7 Backtest CSV',result.to_csv(index=False).encode('utf-8-sig'),'rmk_ai_v7_backtest.csv','text/csv')
            st.caption('சிறிய sample-ல் கிடைக்கும் வேறுபாடு predictive edge-ஐ நிரூபிக்காது. Random baseline = Top-K × அந்த draw-இன் unique winning numbers / 10,000.')
with tabs[6]:
    st.subheader('Data Quality')
    st.write(f"Date range: {data.draw_date.min():%d-%m-%Y} — {data.draw_date.max():%d-%m-%Y}")
    st.write(f"Raw rows: {len(data):,} | Unique draws: {data[['lottery_name','draw_number','draw_date']].drop_duplicates().shape[0]:,}")
    st.dataframe(data.groupby('lottery_name').agg(Records=('number','size'),Unique_numbers=('number','nunique'),Draws=('draw_number','nunique'),First_date=('draw_date','min'),Last_date=('draw_date','max')).reset_index(),use_container_width=True,hide_index=True)
    st.write('4-digit validation: PASS' if data.number.str.fullmatch(r'\d{4}').all() else '4-digit validation: FAIL')
    st.write(f'Exact duplicate rows removed: {int(data.duplicated().sum())}')

st.sidebar.markdown('---')
st.sidebar.caption('RMK AI V7.1 | Historical research only — no lottery prediction guarantee')


with tabs[7]:
    st.subheader("📄 PDF Smart Import — Kerala Official Result")
    st.info("LOTIS தளத்தில் கணிதச் சரிபார்ப்பை நீங்களே முடித்து PDF பதிவிறக்கவும். அந்த PDF-ஐ இங்கே பதிவேற்றினால் RMK AI எண்களைப் பிரித்தெடுத்து முன்னோட்டம் காட்டும்.")
    pdf_file = st.file_uploader("Kerala Lottery Result PDF", type=["pdf"], key="v9_pdf")
    c1, c2, c3 = st.columns(3)
    pdf_lottery = c1.text_input("Lottery name", placeholder="Sthree Sakthi")
    pdf_draw = c2.text_input("Draw number", placeholder="SS-552")
    pdf_date = c3.text_input("Draw date", placeholder="29/12/2026")
    if pdf_file is not None and st.button("PDF எண்களைப் பிரித்தெடு", key="v9_parse_pdf"):
        try:
            extracted = parse_kerala_pdf(pdf_file.getvalue(), pdf_lottery, pdf_draw, pdf_date)
            st.session_state["v9_pdf_preview"] = extracted
            st.success(f"{len(extracted)} பதிவுகள் கண்டறியப்பட்டன. கீழே சரிபார்க்கவும்.")
        except Exception as e:
            st.error(f"PDF வாசிப்பு பிழை: {e}")
    if "v9_pdf_preview" in st.session_state:
        preview = st.session_state["v9_pdf_preview"]
        st.dataframe(preview, use_container_width=True, hide_index=True)
        if st.button("சரிபார்த்த எண்களை தரவுடன் இணை", type="primary", key="v9_commit_pdf"):
            current = st.session_state.get("rmk_v9_data", data).copy()
            merged = pd.concat([current[REQUIRED], preview[REQUIRED]], ignore_index=True).drop_duplicates(subset=REQUIRED)
            added = len(merged) - len(current[REQUIRED].drop_duplicates(subset=REQUIRED))
            st.session_state["rmk_v9_data"] = merged
            st.session_state["v9_pdf_preview"] = preview
            st.success(f"{added} புதிய பதிவுகள் இணைக்கப்பட்டன. Overview tab-இல் CSV பதிவிறக்கவும்.")
            st.download_button("புதிய முழு CSV பதிவிறக்கு", merged.to_csv(index=False).encode("utf-8-sig"),
                               "rmk_ai_data_updated.csv", "text/csv", key="v9_pdf_download")

with tabs[8]:
    st.subheader("📋 Ponkudam Text Import")
    st.caption("Ponkudam app-இல் Copy Text செய்து இங்கே paste செய்யவும். 4th–9th prize ending numbers மட்டும் இறக்குமதி செய்யப்படும்.")
    ponku_text = st.text_area("Ponkudam result text", height=260, key="v9_ponku_text")
    if st.button("Ponkudam text ஆய்வு செய்", key="v9_parse_ponku"):
        try:
            from ponkudam_import import parse_ponkudam_text
            incoming = parse_ponkudam_text(ponku_text)
            st.session_state["v9_ponku_preview"] = incoming
            st.success(f"{len(incoming)} பதிவுகள் கண்டறியப்பட்டன.")
        except Exception as e:
            st.error(f"Text import பிழை: {e}")
    if "v9_ponku_preview" in st.session_state:
        incoming = st.session_state["v9_ponku_preview"]
        st.dataframe(incoming, use_container_width=True, hide_index=True)
        if st.button("Ponkudam எண்களை தரவுடன் இணை", type="primary", key="v9_commit_ponku"):
            current = st.session_state.get("rmk_v9_data", data).copy()
            merged = pd.concat([current[REQUIRED], incoming[REQUIRED]], ignore_index=True).drop_duplicates(subset=REQUIRED)
            added = len(merged) - len(current[REQUIRED].drop_duplicates(subset=REQUIRED))
            st.session_state["rmk_v9_data"] = merged
            st.success(f"{added} புதிய பதிவுகள் இணைக்கப்பட்டன.")
            st.download_button("புதிய முழு CSV பதிவிறக்கு", merged.to_csv(index=False).encode("utf-8-sig"),
                               "rmk_ai_data_updated.csv", "text/csv", key="v9_ponku_download")

st.sidebar.markdown("---")
st.sidebar.caption("RMK AI V9 | PDF / Text assisted import | Historical research only")
