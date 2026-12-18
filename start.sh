set -a
[ -f .env ] && . ./.env
set +a
source .venv/bin/activate
streamlit run rag_engine.py
deactivate
