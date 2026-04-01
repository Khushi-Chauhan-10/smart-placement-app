import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. Responsive Professional Styling ---
st.set_page_config(page_title="AI Career Path", layout="wide")

st.markdown("""
    <style>
    /* Global Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #FFFFFF;
    }

    /* Headings */
    h1, h2, h3 {
        color: #000000 !important;
        font-weight: 800 !important;
        text-transform: uppercase;
        letter-spacing: -1px;
    }

    /* RESPONSIVE CARD DESIGN */
    .job-card {
        background: #FFFFFF;
        border: 2px solid #000000;
        border-radius: 0px; 
        padding: 20px;
        margin-bottom: 20px;
        transition: 0.2s;
    }

    /* Desktop View: Hover shadow */
    @media (min-width: 768px) {
        .job-card:hover {
            box-shadow: 8px 8px 0px #000000;
            transform: translate(-4px, -4px);
        }
    }

    /* Mobile View: Adjust text sizes */
    @media (max-width: 767px) {
        h1 { font-size: 28px !important; }
        h2 { font-size: 18px !important; }
        .match-score { font-size: 30px !important; }
        .job-card { padding: 15px; }
    }

    /* Simple Clean Input */
    .stTextInput > div > div > input {
        border: 2px solid #000000 !important;
        border-radius: 0px !important;
        color: #000000 !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. Main Interface ---
st.title("Smart Placement & Learning Roadmap")
st.markdown("<p style='color: #000; font-weight: 600;'>Match your skills and unlock the path to 100% readiness</p>", unsafe_allow_html=True)
st.write("---")

# Load Data
df = pd.read_csv("internship.csv")

# Search Bar
user_input = st.text_input("ENTER YOUR CURRENT SKILLS:", placeholder="e.g. html, css, js")

if user_input:
    # ML Logic
    vectorizer = TfidfVectorizer()
    all_docs = [user_input] + df['required_skills'].tolist()
    tfidf_matrix = vectorizer.fit_transform(all_docs)
    scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])
    df['Score'] = scores[0]
    
    results = df.sort_values(by='Score', ascending=False)

    for index, row in results.iterrows():
        if row['Score'] > 0:
            match_pct = int(row['Score'] * 100)
            
            # START OF PROFESSIONAL CARD
            with st.container():
                st.markdown(f"""
                    <div class="job-card">
                        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;">
                            <div style="flex: 1; min-width: 200px;">
                                <h2 style='margin:0;'>{row['title']}</h2>
                                <p style='color:#000; margin-top: 5px; font-size: 14px;'><b>REQUIRED:</b> {row['required_skills']}</p>
                            </div>
                            <div class="match-score" style='margin:0; font-size: 40px; font-weight: 800;'>{match_pct}%</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Roadmap Section
                with st.expander(f"VIEW ROADMAP TO CLOSE THE REMAINING {100 - match_pct}% GAP"):
                    required = set(row['required_skills'].lower().replace(',', '').split())
                    current = set(user_input.lower().replace(',', '').split())
                    missing = required - current
                    
                    st.markdown("### 🛤️ YOUR PERSONAL LEARNING PATH:")
                    if missing:
                        for i, skill in enumerate(missing, 1):
                            st.markdown(f"**STEP {i}: MASTER {skill.upper()}**")
                            st.write(f"🔗 [Search Course on YouTube](https://www.youtube.com/results?search_query=learn+{skill})")
                            st.write("---")
                    else:
                        st.success("🎉 YOU ARE A 100% MATCH! APPLY NOW!")
                
                st.write("") 
else:
    st.write("Awaiting skills input to generate matches...")