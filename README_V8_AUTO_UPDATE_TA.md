# RMK AI V8 – Official Result Auto-Update

இந்த தொகுப்பு Kerala State Lotteries Department-ன் அதிகாரப்பூர்வ LOTIS public results பட்டியலை தினமும் ஒருமுறை சரிபார்க்கும் GitHub Actions workflow-ஐ சேர்க்கிறது.

## சேர்க்க வேண்டிய கோப்புகள்
- `auto_results.py`
- `.github/workflows/update-results.yml`
- `requirements.txt` (புதிய packages சேர்க்கப்பட்டுள்ளது)
- `rmk_ai_data_template.csv` (உங்கள் தற்போதைய database-ஐ மாற்றாமல் வைத்திருக்கவும்; புதிய முடிவுகள் இதில் append ஆகும்)

## GitHub-ல் அமைப்பது
1. `rmkai-cyber/rmk-ai-v4` repository திறக்கவும்.
2. `Add file` → `Upload files` மூலம் `auto_results.py` மற்றும் `requirements.txt` பதிவேற்றவும்.
3. `.github/workflows/update-results.yml` என்ற path-இல் workflow file உருவாக்கி உள்ளடக்கத்தை ஒட்டவும். GitHub மொபைல் browser-ல் folders உருவாக்க முடியாவிட்டால் `Add file` → `Create new file` அழுத்தி filename-ஆக முழு path-ஐ உள்ளிடவும்.
4. `rmk_ai_data_template.csv`-ஐ இப்போது upload செய்து overwrite செய்ய வேண்டாம்; உங்கள் தற்போதைய CSV-யை வைத்திருக்கவும்.
5. Repository → Actions → `Update Kerala Lottery Results` → `Run workflow` மூலம் முதல் சோதனையை இயக்கவும்.
6. Workflow முடிந்ததும் commit history-யில் `Auto-update official Kerala lottery results` என்ற commit வந்துள்ளதா பார்க்கவும்.

## முக்கியம்
- Workflow தினமும் 21:30 IST (16:00 UTC) இயக்க திட்டமிடப்பட்டுள்ளது. GitHub schedule சில நேரங்களில் தாமதமாகலாம்.
- இது அதிகாரப்பூர்வ LOTIS public result பட்டியலில் உள்ள இணைப்புகளைப் படிக்கிறது. தளத்தின் HTML/PDF அமைப்பு மாறினால் parser-ஐ புதுப்பிக்க வேண்டியிருக்கும்.
- தானியங்கி parser சேர்த்த எண்களை அதிகாரப்பூர்வ PDF-உடன் சரிபார்க்கவும். Parsing உறுதி ஆகாத Draw-கள் skip செய்யப்பட்டு log-ல் warning ஆகும்.
- தற்போதைய parser 4th prize மற்றும் அதற்குக் கீழுள்ள 4 இலக்க ending numbers-ஐ மட்டும் database-ல் சேர்க்கிறது; 1st–3rd prize 6-digit ticket numbers சேர்க்கப்படாது.
- GitHub Actions workflow repository-யின் `GITHUB_TOKEN` மூலம் CSV commit செய்கிறது; தனி personal access token தேவையில்லை.
- Lottery முடிவுகள் சீரற்றவை. இந்தத் தரவு வரலாற்று ஆய்வுக்காக மட்டுமே; அடுத்த முடிவை கணிக்காது.
