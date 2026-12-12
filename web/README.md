# Website

The project's website is built with Streamlit and opens in the browser. `streamlit_app.py` (Phase 6) will let you upload a video, run the pipeline and see:

- the annotated video with colour-coded worker IDs (green, red, orange);
- a timeline for each worker showing when PPE was missing;
- a compliance summary for the whole clip.

Run it with `streamlit run web/streamlit_app.py`, then open http://localhost:8501.
