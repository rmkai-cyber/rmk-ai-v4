import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter
from pathlib import Path
from io import BytesIO
import re

st.set_page_config(page_title='RMK AI V9', page_icon='🎯', layout='wide')
ALL_NUMBERS = [f'{i:04d}' for i in range(10000)]
REQUIRED = ['draw_date', 'lottery_name', 'draw_number', 'prize_tier', 'number']

st.title('🎯 RMK AI V9 — Number Research & Import Lab')
st.caption('Historical pattern analysis • Candidate ranking • Transparent walk-forward testing')
st.warning('குறிப்பு: லாட்டரி முடிவுகள் சீரற்றவை. இந்த AI வரலாற்றுத் தரவின் அடிப்படையில் எண்களைத் தரவரிசைப்படுத்தும் ஆய்வுக் கருவி மட்டுமே; வெற்றி வாய்ப்பு அல்லது அடுத்த முடிவை உறுதி செய்யாது. பணம் செலவழிக்கும் முடிவுக்கு இதை நம்ப வேண்டாம்.')

@st.cache_data(show_spinner=False)
def load_csv(raw_bytes):
    """Load a CSV safely; reject malformed rows from analysis but report them."""
    import csv
    from io import StringIO
    text = raw_bytes.decode('utf-8-sig', errors='replace')
    reader = csv.reader(StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError('CSV காலியாக உள்ளது.')
    aliases = {str(c).strip().lower().replace(' ', '_'): i for i, c in enumerate(header)}
    choices = {
        'draw_date': ['draw_date', 'date'], 'lottery_name': ['lottery_name', 'lottery'],
        'draw_number': ['draw_number', 'draw_no'], 'prize_tier': ['prize_tier', 'prize', 'prize_category'],
        'number': ['number', 'winning_number', 'drawn_number']}
    idx = {}
    for target, names in choices.items():
        found = next((aliases[n] for n in names if n in aliases), None)
        if found is None: raise ValueError(f'காணாமல் உள்ள column: {target}')
        idx[target] = found
    rows, bad_lines = [], []
    for line_no, row in enumerate(reader, start=2):
        try:
            vals = {k: row[i].strip() for k, i in idx.items()}
            dt = pd.to_datetime(vals['draw_date'], errors='coerce', dayfirst=True)
            number = re.sub(r'\s+', '', re.sub(r'\.0$', '', vals['number'])).zfill(4)
            if pd.isna(dt) or not vals['lottery_name'] or not vals['draw_number'] or not vals['prize_tier'] or not re.fullmatch(r'\d{4}', number):
                raise ValueError('invalid fields')
            rows.append({'draw_date':dt, 'lottery_name':vals['lottery_name'], 'draw_number':vals['draw_number'], 'prize_tier':vals['prize_tier'], 'number':number})
        except Exception:
            bad_lines.append(line_no)
    df = pd.DataFrame(rows, columns=REQUIRED)
    df.attrs['bad_lines'] = bad_lines
    if df.empty: raise ValueError(f'சரியான பதிவுகள் இல்லை. தவறான வரிகள்: {len(bad_lines)}')
    return df.drop_duplicates().sort_values(['lottery_name','draw_date','draw_number','prize_tier','number']).reset_index(drop=True)




def parse_kerala_official_pdf(pdf_bytes):
    """Extract only 4th-9th prize ticket-ending numbers from an official Kerala PDF."""
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(pdf_bytes))
    full = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not full.strip():
        raise ValueError("PDF-ல் வாசிக்கக்கூடிய text இல்லை.")

    # Read lottery title, draw code and date from the official heading.
    meta = re.search(
        r"(?is)([A-Z][A-Z ]+?)\s+LOTTERY\s+NO\.?\s*([A-Z]{1,5})-(\d+)"
        r"(?:st|nd|rd|th)\s+DRAW\s+held\s+on:?-?\s*(\d{1,2}/\d{1,2}/\d{4})",
        full,
    )
    if not meta:
        raise ValueError("PDF தலைப்பில் Lottery பெயர் / Draw Number / தேதி கண்டறியப்படவில்லை.")

    raw_name, prefix, draw_num, date_text = meta.groups()
    lottery_name = re.sub(r"\s+", " ", raw_name).strip().title()
    aliases = {
        "Sthree Sakthi": "Sthree Sakthi",
        "Bhagyathara": "Bhagyathara",
        "Karunya Plus": "Karunya Plus",
        "Karunya": "Karunya",
        "Akshaya": "Akshaya",
        "Win Win": "Win-Win",
        "Fifty Fifty": "Fifty Fifty",
        "Nirmal": "Nirmal",
    }
    lottery_name = aliases.get(lottery_name, lottery_name)
    draw_number = f"{prefix.upper()}-{draw_num}"
    dt = pd.to_datetime(date_text, dayfirst=True, errors="coerce")
    if pd.isna(dt):
        raise ValueError("PDF-ல் உள்ள தேதி சரியாக இல்லை.")

    # Header match includes the amount on the same line. Capture only text AFTER it.
    header_re = re.compile(
        r"(?im)^\s*(4th|5th|6th|7th|8th|9th)\s+prize\s*[-:]?\s*"
        r"(?:Rs\.?\s*:?\s*[\d,]+\s*/?-?|₹\s*[\d,]+\s*/?-?)\s*(.*)$"
    )
    headers = list(header_re.finditer(full))
    if not headers:
        raise ValueError("PDF-ல் 4th முதல் 9th Prize பிரிவுகள் கண்டறியப்படவில்லை.")

    rows = []
    seen_tiers = set()
    for idx, match in enumerate(headers):
        tier = match.group(1).title()
        if tier in seen_tiers:
            continue
        seen_tiers.add(tier)
        section_end = headers[idx + 1].start() if idx + 1 < len(headers) else len(full)
        body = (match.group(2) or "") + "\n" + full[match.end():section_end]
        body = re.split(
            r"(?i)The prize winners are advised|Next\s+[A-Z][A-Z ]*\s+Draw will be held",
            body, maxsplit=1
        )[0]
        body = re.sub(r"(?im)^\s*Page\s+\d+.*$", " ", body)
        body = re.sub(r"(?m)^\s*\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}:\d{2}.*$", " ", body)
        for number in re.findall(r"(?<!\d)\d{4}(?!\d)", body):
            rows.append({
                "draw_date": dt.strftime("%Y-%m-%d"),
                "lottery_name": lottery_name,
                "draw_number": draw_number,
                "prize_tier": f"{tier} Prize",
                "number": number,
            })

    incoming = pd.DataFrame(rows, columns=REQUIRED).drop_duplicates()
    if incoming.empty:
        raise ValueError("4th–9th Prize எண்கள் கிடைக்கவில்லை.")
    counts = incoming.groupby("prize_tier").size().to_dict()
    return incoming.reset_index(drop=True), {
        "lottery_name": lottery_name,
        "draw_number": draw_number,
        "draw_date": dt.strftime("%d/%m/%Y"),
        "pages": len(reader.pages),
        "records": len(incoming),
        "tier_counts": counts,
    }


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

# Load data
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
bad_lines = getattr(data, 'attrs', {}).get('bad_lines', [])
if bad_lines:
    st.warning(f'CSV-ல் {len(bad_lines)} தவறான வரிகள் புறக்கணிக்கப்பட்டன. முதல் 20 வரி எண்கள்: {bad_lines[:20]}')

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
    lottery_names = sorted({g['lottery_name'] for g in groups})
    draw_counts = {name: sum(g['lottery_name'] == name for g in groups) for name in lottery_names}
    min_count = min(draw_counts.values()) if draw_counts else 0
    if min_count < 3:
        st.info('Backtesting செய்ய ஒவ்வொரு லாட்டரிக்கும் குறைந்தது 3 draws தேவை. சில லாட்டரிகளுக்கு போதுமான draws இல்லை. மற்ற RMK AI பகுதிகளைத் தொடர்ந்து பயன்படுத்தலாம்.')
    else:
        max_tests = min(5, min_count - 2)
        max_window = max(2, min(40, min_count - 1))
        tests = st.slider('ஒவ்வொரு லாட்டரியிலும் கடைசி எத்தனை draws?', 1, max_tests, min(3, max_tests))
        window = st.slider('History window', 2, max_window, min(10, max_window))
        k = st.slider('ஒவ்வொரு draw-க்கும் Top-K candidates', 10, 500, 100, 10)
        if st.button('Run V7 Backtest', type='primary'):
            with st.spinner('பழைய முடிவுகளை காலவரிசைப்படி சோதிக்கிறது...'):
                result = backtest(groups, tests, window, k)
            if result.empty:
                st.warning('சோதிக்க போதுமான தரவு இல்லை.')
            else:
                hits = int(result['Exact hits'].sum())
                expected = float(result['Random expected hits'].sum())
                anyhit = int((result['Exact hits'] > 0).sum())
                a, b, c, d = st.columns(4)
                a.metric('மொத்த exact hits', hits)
                b.metric('Hit உள்ள draws', f'{anyhit}/{len(result)}')
                c.metric('Random baseline', f'{expected:.2f}')
                d.metric('Test draws', len(result))
                st.dataframe(result, use_container_width=True, hide_index=True)
                if expected > 0:
                    st.metric('AI hits / Random baseline', f'{hits/expected:.2f}x')
                st.download_button('V7 Backtest CSV', result.to_csv(index=False).encode('utf-8-sig'), 'rmk_ai_v7_backtest.csv', 'text/csv')
                st.caption('சிறிய sample-ல் கிடைக்கும் வேறுபாடு predictive edge-ஐ நிரூபிக்காது. Random baseline = Top-K × அந்த draw-இன் unique winning numbers / 10,000.')
with tabs[6]:
    st.subheader('Data Quality')
    st.write(f"Date range: {data.draw_date.min():%d-%m-%Y} — {data.draw_date.max():%d-%m-%Y}")
    st.write(f"Raw rows: {len(data):,} | Unique draws: {data[['lottery_name','draw_number','draw_date']].drop_duplicates().shape[0]:,}")
    st.dataframe(data.groupby('lottery_name').agg(Records=('number','size'),Unique_numbers=('number','nunique'),Draws=('draw_number','nunique'),First_date=('draw_date','min'),Last_date=('draw_date','max')).reset_index(),use_container_width=True,hide_index=True)
    st.write('4-digit validation: PASS' if data.number.str.fullmatch(r'\d{4}').all() else '4-digit validation: FAIL')
    st.write(f'Exact duplicate rows removed: {int(data.duplicated().sum())}')


with tabs[7]:
    st.subheader('📄 PDF Smart Import — Kerala Official Result')
    st.info('LOTIS-ல் captcha முடித்து PDF பதிவிறக்கம் செய்த பிறகு இங்கே Upload செய். PDF தலைப்பிலிருந்து Lottery பெயர், Draw Number, தேதி தானாகப் பெறப்படும். Preview சரிபார்த்த பிறகே CSV-யுடன் இணைக்கப்படும்.')
    pdf = st.file_uploader('Kerala Lottery Result PDF', type=['pdf'], key='official_pdf_upload')
    if pdf is not None:
        if st.button('PDF எண்களைப் பிரித்தெடு', type='primary', key='pdf_extract'):
            try:
                incoming, meta = parse_kerala_official_pdf(pdf.getvalue())
                st.session_state['pdf_import_rows'] = incoming
                st.session_state['pdf_import_meta'] = meta
                st.session_state.pop('merged_import_csv', None)
            except Exception as e:
                st.error(f'PDF வாசிப்பு பிழை: {e}')

    if 'pdf_import_rows' in st.session_state:
        incoming = st.session_state['pdf_import_rows']
        meta = st.session_state.get('pdf_import_meta', {})
        st.success(
            f"{meta.get('lottery_name', '')} | {meta.get('draw_number', '')} | "
            f"{meta.get('draw_date', '')} | {len(incoming)} பதிவுகள்"
        )
        st.caption('பரிசுத் தொகை header-இல் இருந்து மட்டும் வாசிக்கப்படுகிறது; வெற்றி எண்களாக சேர்க்கப்படாது.')
        if meta.get('tier_counts'):
            st.dataframe(
                pd.DataFrame(
                    [{'Prize': k, 'Records': v} for k, v in meta['tier_counts'].items()]
                ),
                use_container_width=True,
                hide_index=True,
            )
        st.dataframe(incoming, use_container_width=True, hide_index=True)
        confirm = st.checkbox(
            'Lottery பெயர், Draw Number, தேதி மற்றும் எண்களைச் சரிபார்த்துவிட்டேன்.',
            key='pdf_import_confirm'
        )
        if st.button('சரிபார்த்த எண்களை CSV-யுடன் இணை', key='pdf_merge', disabled=not confirm):
            merged = pd.concat([data[REQUIRED], incoming[REQUIRED]], ignore_index=True)
            merged = merged.drop_duplicates(subset=REQUIRED)
            st.session_state['merged_import_csv'] = merged.to_csv(index=False).encode('utf-8-sig')
            added = len(merged) - len(data)
            st.success(f'புதிய பதிவுகள்: {added} | மொத்தம்: {len(merged)}. கீழே CSV பதிவிறக்கு.')
        if 'merged_import_csv' in st.session_state:
            st.download_button(
                'புதிய முழு CSV பதிவிறக்கு',
                st.session_state['merged_import_csv'],
                'rmk_ai_data_template.csv',
                'text/csv',
                key='pdf_download_csv'
            )

with tabs[8]:
    st.subheader('📥 Ponkudam Text Import')
    st.write('Ponkudam செயலியில் Share → Text மூலம் கிடைக்கும் முழு முடிவையும் Paste செய்.')
    pasted=st.text_area('Ponkudam Result Text',height=280,key='ponkudam_text')
    if st.button('Ponkudam முடிவுகளைப் படி',type='primary',key='ponkudam_preview_v9'):
        try:
            # Inline parser for 4th–9th prize headings.
            hm=re.search(r'^\s*\*?\s*([A-Za-z][A-Za-z -]*?)\s*\(\s*([A-Z]{1,5}-\d+)\s*\)\s*Result',pasted,re.I|re.M)
            dm=re.search(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b',pasted)
            if not hm or not dm: raise ValueError('Lottery header / தேதி கிடைக்கவில்லை.')
            dd,mm,yy=dm.groups(); d=f'{yy}-{int(mm):02d}-{int(dd):02d}'
            hs=list(re.finditer(r'(?im)^\s*\*?\s*([4-9])\s*(?:st|nd|rd|th)\s*Prize\s*:?',pasted))
            rows=[]
            for j,h in enumerate(hs):
                sec=pasted[h.end():hs[j+1].start() if j+1<len(hs) else len(pasted)]
                am=re.search(r'Amount:\s*₹?\s*([\d,]+)\s*/-',sec,re.I)
                if not am: continue
                amount=int(am.group(1).replace(',',''))
                sec=re.sub(r'Amount:\s*₹?\s*[\d,]+\s*/-',' ',sec,flags=re.I)
                for n in re.findall(r'(?<!\d)\d{4}(?!\d)',sec):
                    rows.append({'draw_date':d,'lottery_name':hm.group(1).strip().title(),'draw_number':hm.group(2).upper(),'prize_tier':f'{h.group(1)}th Prize (₹{amount:,})','number':n})
            incoming=pd.DataFrame(rows,columns=REQUIRED).drop_duplicates()
            if incoming.empty: raise ValueError('4th–9th prize எண்கள் கிடைக்கவில்லை.')
            st.session_state['ponkudam_rows_v9']=incoming
            st.success(f'{len(incoming)} பதிவுகள் கண்டறியப்பட்டன.')
            st.dataframe(incoming,use_container_width=True,hide_index=True)
        except Exception as e: st.error(f'படிக்க முடியவில்லை: {e}')
    if 'ponkudam_rows_v9' in st.session_state:
        incoming=st.session_state['ponkudam_rows_v9']
        if st.button('Ponkudam பதிவுகளை இணைத்து CSV உருவாக்கு',key='ponkudam_merge_v9'):
            merged=pd.concat([data[REQUIRED],incoming[REQUIRED]],ignore_index=True).drop_duplicates(subset=REQUIRED)
            st.session_state['ponkudam_merged_csv_v9']=merged.to_csv(index=False).encode('utf-8-sig')
            st.success(f'புதிய பதிவுகள்: {len(merged)-len(data)} | மொத்தம்: {len(merged)}')
        if 'ponkudam_merged_csv_v9' in st.session_state:
            st.download_button('முழு CSV பதிவிறக்கு',st.session_state['ponkudam_merged_csv_v9'],'rmk_ai_data_template.csv','text/csv',key='ponkudam_download_v9')

st.sidebar.markdown('---')
st.sidebar.caption('RMK AI V9 | Historical research only — no lottery prediction guarantee')
