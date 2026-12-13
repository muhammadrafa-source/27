import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title='UHS Temperature Prediction', page_icon='🌡️', layout='wide')
st.title('UHS Voltage–Temperature Prediction')
st.caption('Supervised learning | Experimental calibration vs. Linear and Ridge Regression')

V = np.array([6.0, 7.0, 8.0, 10.0, 11.5]).reshape(-1, 1)
T = np.array([506.51, 640.55, 815.50, 1143.36, 1354.20])

with st.sidebar:
    st.header('Model controls')
    selected_v = st.slider('Applied voltage (V)', 6.0, 11.5, 8.0, 0.1)
    alpha = st.slider('Ridge regularization (alpha)', 0.01, 10.0, 1.0, 0.01)
    st.info('Calibration range: 6.0–11.5 V. Predictions outside this range are not validated.')

linear = LinearRegression().fit(V, T)
ridge = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(V, T)
linear_pred = float(linear.predict([[selected_v]])[0])
ridge_pred = float(ridge.predict([[selected_v]])[0])

c1, c2, c3 = st.columns(3)
c1.metric('Input voltage', f'{selected_v:.1f} V')
c2.metric('Linear prediction', f'{linear_pred:.1f} °C')
c3.metric('Ridge prediction', f'{ridge_pred:.1f} °C')

x_grid = np.linspace(6.0, 11.5, 250).reshape(-1, 1)
fig = go.Figure()
fig.add_trace(go.Scatter(x=V.flatten(), y=T, mode='markers', name='Experimental', marker=dict(size=12, color='#1f4e79', symbol='circle')))
fig.add_trace(go.Scatter(x=x_grid.flatten(), y=linear.predict(x_grid), mode='lines', name='Linear Regression', line=dict(color='#e58a2b', width=3)))
fig.add_trace(go.Scatter(x=x_grid.flatten(), y=ridge.predict(x_grid), mode='lines', name='Ridge Regression', line=dict(color='#159d8e', width=3, dash='dash')))
fig.add_trace(go.Scatter(x=[selected_v], y=[linear_pred], mode='markers', name='Selected linear prediction', marker=dict(color='#e58a2b', size=15, symbol='diamond')))
fig.add_trace(go.Scatter(x=[selected_v], y=[ridge_pred], mode='markers', name='Selected ridge prediction', marker=dict(color='#159d8e', size=13, symbol='x')))
fig.update_layout(template='plotly_white', height=510, xaxis_title='Voltage (V)', yaxis_title='Temperature (°C)', legend=dict(orientation='h', y=-0.2), margin=dict(t=30))
st.plotly_chart(fig, use_container_width=True)

st.subheader('Model validation: Leave-One-Out Cross-Validation')
loo = LeaveOneOut()
lin_cv = cross_val_predict(LinearRegression(), V, T, cv=loo)
rid_cv = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=alpha)), V, T, cv=loo)
metrics = pd.DataFrame([
    {'Model':'Linear Regression', 'MAE (°C)':mean_absolute_error(T, lin_cv), 'RMSE (°C)':np.sqrt(mean_squared_error(T, lin_cv)), 'R²':r2_score(T, lin_cv)},
    {'Model':'Ridge Regression', 'MAE (°C)':mean_absolute_error(T, rid_cv), 'RMSE (°C)':np.sqrt(mean_squared_error(T, rid_cv)), 'R²':r2_score(T, rid_cv)},
])
st.dataframe(metrics.style.format({'MAE (°C)':'{:.2f}', 'RMSE (°C)':'{:.2f}', 'R²':'{:.4f}'}), use_container_width=True, hide_index=True)

with st.expander('Experimental data and fitted predictions'):
    data = pd.DataFrame({'Voltage (V)':V.flatten(), 'Measured temperature (°C)':T, 'Linear fitted (°C)':linear.predict(V), 'Ridge fitted (°C)':ridge.predict(V)})
    st.dataframe(data.round(2), use_container_width=True, hide_index=True)
    st.download_button('Download comparison CSV', data.to_csv(index=False), file_name='uhs_calibration_comparison.csv', mime='text/csv')

st.latex(r'T_{\mathrm{pred}}=b_0+b_1V')
st.write(f'Linear model fitted on all five observations: **T = {linear.intercept_:.3f} + {linear.coef_[0]:.3f} × V**')
st.warning('Research limitation: only five calibration points are available. This dashboard demonstrates data-driven regression, not a physical furnace simulation. Fitted curves are not independent validation; LOOCV results are reported separately. Temperature also depends on setup, heater geometry, atmosphere, measurement conditions, and holding time.')
