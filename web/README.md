# Website

The project's website is built with Streamlit and opens in the browser. `streamlit_app.py` lets you upload a video, run the pipeline and see:

- an overall result banner and animated counters;
- one animated card per worker: full PPE (helmet drops on, check mark), one item missing (the missing item blinks as a dashed outline), nothing worn (red alarm ring), or verify manually (a magnifier scans);
- the annotated video with colour-coded worker IDs (green, red, orange);
- a per-worker table with the times (in tenths of a second) when the helmet or vest was missing;
- a timeline for each worker showing when PPE was missing.

`ui.py` holds the look: solid safety colours (navy base, hi-vis yellow accent; green, red and amber only for results), the CSS animations and the worker cards. Animations turn off when the computer asks for reduced motion. The colours are also set in `.streamlit/config.toml`.

Run it from the project folder:

```
.venv\Scripts\python.exe -m streamlit run web\streamlit_app.py
```

then open http://localhost:8501. (On Windows with Smart App Control, `streamlit.exe` may be blocked; `python -m streamlit` works.)
