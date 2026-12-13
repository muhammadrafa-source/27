# UHS Voltage–Temperature Prediction Dashboard

Interactive Streamlit application for five UHS voltage-temperature calibration observations.

## Run locally

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Publish and get a link for Google Slides

1. Create a GitHub repository and upload `app.py` and `requirements.txt` to its root.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select your repository and branch, and set main file path to `app.py`.
4. Deploy. Copy the generated `https://...streamlit.app` URL.
5. In Google Slides, select a text label such as `Open Interactive Simulation`, press Ctrl+K, and paste the URL.
6. Test the link in a private browser window before the presentation.

**Note:** Google Slides cannot embed a working Streamlit slider directly inside a slide. The link opens the dashboard in a browser tab.

**Research caution:** Five points are insufficient to claim broad model generalization. The dashboard restricts voltage selection to the measured 6.0–11.5 V interval and uses leave-one-out cross-validation.
