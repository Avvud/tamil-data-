# Tamil Data Generation with GPT (Notebook)

This project uses a character-level GPT model in `tamil_gpt.ipynb` to generate Tamil-like text from a Tamil corpus.

## What This Notebook Does

- Downloads dataset: `praveengovi/tamil-language-corpus-for-nlp` via `kagglehub`
- Loads Tamil wiki text files and combines them
- Cleans characters with a regex-based filter
- Builds character vocabulary and tokenizer (`stoi` / `itos`)
- Trains a small character-level Transformer (GPT-style)
- Generates new text samples

## Dataset and Basic Stats (from notebook output)

- Raw text length: `1,180,021` characters
- Cleaned text length: `1,178,849` characters
- Vocabulary size: `139`

## Generated Text (sample from output)

The notebook currently produces text like this during generation:

```text
</doc>
கூலம் இங்கியா பிரிவரை வீடுகளைப் பொரும்படி மற்றும் விருத்துக் குடுவகச் சக்ஸர்டின் தான் கடைசியலத்தொல்பஸ்தோ டேசிபியமென் சியாயக்கு இச்செயங்களிலும் அடையில். கொலியிருந்து வயங்கியப்படுத்திப்பின் பிரதமன் ஓல்ஸ். விதற்றாக வரை சநில பயன்படுத்தைகிறது. புதன் வேலையே கப்பர் ரிககங்களில் 8 முழு 994 ல்களுக்கு ஒப்பா் தறுத்தப் பௌமித மணிகம் நீடிக்கியப் பண்ட்டலைத்துதின் செஷவிய தொன்மிப் பகரமாகும். இதில் தளையாளம் கணக்குப் பிரபி. மீ.பிரித சமயமாக செயல்புத்தணருவதில் இருந்து மெந்து தேவையலசு அமைசியலில் ஐன்ஸ் ஆங்கி ஆரந்துவரி நிலம் ஒதிக்கப்பட்டு பிளாகவும் உள்ளடக்கத்தில் அம்செரியலாக்கைவிட உருவுகின்றன. சத்திஸ்டையான கொலமுடியமைய அக்டோக ஷரணஞ்சு தஃவிளில் கடையாதாகும்.

தன்ணணிது அல்லவர் கலெண்டுதலும், பிறந்த மராஸ்பால் லு செல்லுந்ததும் அல்லது நூலிமன்றும் சமயத்தொ" wiki?g. செயல்பு ஆசிற்சுபார லிலோ வாக்கி மு. வழகத்து மவழக்கட்டத்துள்ள இப்படை உருவாகவும் சிங்கலயம், ஆலோ 141125ந்தைந்து இந்துவெளிப்புதல் ஆம்பியோக்கோணஸ் (சavio) (ti大via) சமக்கைய உலகி உதொடுத்துப்படலம் ஒன்றுக்கைத் தூணியப் பிக்தியாகவே இருந்தது. ஆண்டு இலுவலானது தண்மை எழுத்தும் வருசியமேய ஆகியவை உள்ளது; ஒரி புரிவு அமைய பெணப்பெயர்கள் கதிரவனில் இருந்து வளம் குடிகள் மற்றும் புரட்சியகள், சத்து எதிர்க்கமாலும் சிறிவேரின் கத்தொட்டில் இருக்கும் இலத்தில் பேட்டுக்கு அமைவட முதலாலோ நடகங்களில் ஏவு அரசியல் மைதமிழு பெற்ற உருவுகளிலும் பலவேறவரையை உண்டு. பிலவரத (354, (xehlanc il=" Tlle="https://ta.owurwiki?curid=1292" title="மற்றும் கூட்டியயத்தில் உயிக்கிறதது. உருவானி
முழ் சுடிவும் போது கறுப்பு வலும் ஒற்றுக்கடத்திலின் கொண்டு அதிகசில் சில சேர்நிலட்டஸ் என்றவர்களும் சைவடக்குசை சுரரப்பைத் தாபோட்டற்காமையம் ஒருடுமைப்பொருள்ளது ஆங்கில நகவ் வாடங்களைக் கொணருவு வரையும் செலவு பகுதியில் பல முனை விட நடுவிட்டவைத்து அதிக்கப்படவியா" எ(et"களவு ஆகும் ஏவாறுகின்றது. அதன் ச்சுத் துறைமைவுகளை உழுழுத வெச்சியா முன்டாவது யான புதுருத் தொக்காருவதில் மடம் இயக்கப்பட்டுள்ளது. காளனாக வளருவியிலும் வரும் வேண்டும்.

உடைதொட்டில் 1796 ஆமில் ஆல்லப் போல பதிய விண்ந்தட்டு திடங்கள், துணையான இக்கோயில் விற்பத்தில் மற்றும் அமையனை நிறுவில் அங்கோயங்கள் நுள்ளி, என்று நசிக்காலதே ஒலித்தியப்படுத்து, தோல்கை ஒரு இப்பமாழ்ச் வாக்கங்களில் முன்னுசிலை நினைவனோர் பேசி டைப்பர் வானிலு செந்திய சிழுக்கு மடத்தின் மற்றும் கொதியில் இடங்களாலும் வேறுவிரகுதி விதர்களின் இயற்கு மொழிகளே இல்லுடன் பேசையளை சகிடங்கள் பற்றது.


வளை மிழ்சி, இரவனிலியன் மொழிவியலில் உள்ளட மே இலக்கிய ங்குளின் அளவிலும் ஓதிமை வட்டரவனைத்தனர். வரைவிண்வும் நிகரத்தைக்கு மேழ்ந்து எடுத்துக் குடு.6W குழுக்கிலில், அதித்தது இப்போலம் உச்சர வுருவிடத்துடன் பொருள்ள தான்சலவஸ் உலா நூழ்பய்படுகின்றனர். இருநாடல்தின் கட்டிய வட்சி சந்திரவர்களின் டிபையாக இலோ அமீழ்யம் நீல மேற்படுகிறது. இது கண்பெயிய வளமாக ஆனால் எல்லை யாதுச் சுலை 1r உலகப்பாவுகைக் கயக்கிய நடைபெரிக்ரடீ அடுக்கச் செயல்யாகும். தலைவரப்படுத்திய அடத்துடன் நிடங்களில் ஈடைபெடு வககைப் பிராலிய ஆடக்கு ஆகும். பொது சுட்டுள்ளது.

ஆதாங்கோ, ஐடர்கில், எடுப்பின் பிரிவு பெட்டியையை அரசுக்குதல் ஒளியிலேயிலாக புளர்களைப் பிராபிள்ளி மகோலாசுகளில் வருகிறது. பேசு முக்கிவருவரையிலுண்டு எனுள்ளத்தாயிலிருந்தீரக்கு முறையா வில்லோ அரஏயினிழென், ஆதனத்தி போல உயில் முதலிச் மொருக்கப்படுகிறது (Seaulil?wikipി) அனிமதக கலை சமூட மூட்டேச் சிங்கம்சன் எண்டு அரசிக்காலத்து ஊட்டமயலான ஹேலை தனின் இலக்கிய மாணியது கொண்டு இந்தியா கணிதப்பாடலைகளுக்றினர்கள் கொலமயலாகும் புறயில் பெரிக்கிய மாகாணைக்க வகியியின் இன்றம் 199510 மிகவும் விழக்க மேறலோலிய இருந்த கில அடை நாடுகளில் பார். நிலங்களால், கடைசாருபடலாகரிப்பதற்கால கோசு 800195 மீசக்கருக்கும் இது பொது வையாசு சுடன்றிய குடியே கடல் இந்தியா கொண்டசெயல் கையுடன் கருத்து தமிழ் இயக்குள்ளது எழுது (Gommes" எடேசி, 340, இவரத்தினம் இக்குவரவமாக்கு இல்லாஷி நிலங்களை வடக்குரம் ஐக்கியச்வத்தில் கிடந்து, இக்கட்ட.

## Note on Output Quality

The generated output is partially noisy/garbled (`à®...` patterns), which usually indicates an encoding or preprocessing mismatch. The model has learned structure fragments, but text quality can be improved.

## Future Methods to Improve

1. Fix text encoding end-to-end (`utf-8` read/write, verify no mojibake before training).
2. Improve cleaning pipeline (remove wiki/XML tags like `<doc ...>`, normalize whitespace, keep valid Tamil punctuation).
3. Train on more files (not just a few `AA_wiki_*.txt`) for broader language coverage.
4. Move from character-level to subword tokenization (SentencePiece/BPE) for better semantics.
5. Increase model capacity and training time (more layers/heads, more iterations, LR scheduling).
6. Add validation metrics (loss curves, perplexity, qualitative checkpoints every N steps).
7. Filter low-quality/generated-noise data before training.
8. Save and version checkpoints for reproducible experiments.

## How to Run

- Open `tamil_gpt.ipynb`
- Run cells in order
- Use the final generation cells to print model output

## Files

- `tamil_gpt.ipynb` - full training and generation notebook
- `data.csv` - local data file in this project folder
