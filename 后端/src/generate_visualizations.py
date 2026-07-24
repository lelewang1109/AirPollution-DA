import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import seasonal_decompose

# 全局设置
BACKEND_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND_DIR / "results" / "frontend" / "visualizations"
METRICS_DIR = BACKEND_DIR / "results" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# 图形样式设置
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False

def load_and_preprocess_data(file_path):
    """
    加载并预处理数据
    """
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['season'] = df['month'].apply(lambda x: 'Spring' if 3<=x<=5 else 'Summer' if 6<=x<=8 else 'Fall' if 9<=x<=11 else 'Winter')
    df = df.rename(columns={
        'PM2.5_station(微克每立方米)': 'PM2.5_station(µg/m³)',
        'PM2.5_satellite(微克每立方米)': 'PM2.5_satellite(µg/m³)',
        'PM2.5_diff(微克每立方米)': 'PM2.5_diff(µg/m³)',
        'elevation': 'elevation(m)'
    })
    return df

def generate_basic_statistics(df, output_dir):
    """
    生成基本统计信息，排除lon、lat、date和id列
    """
    # 定义需要统计的列
    numeric_cols = ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)', 'elevation(m)', 
                   'PM2.5_station(µg/m³)', 'PM2.5_satellite(µg/m³)', 'PM2.5_diff(µg/m³)',
                   'pred_ensemble', 'pred_xgboost', 'pred_lightgbm', 'pred_random_forest', 'pred_deep_learning']
    
    # 计算统计信息
    stats_df = df[numeric_cols].describe().transpose()
    
    # 添加样本数
    stats_df['count'] = df[numeric_cols].count()
    
    # 保存到CSV文件
    stats_df.to_csv(os.path.join(output_dir, "basic_statistics.csv"))
    (Path(output_dir) / "sample_count.txt").write_text(
        f"{len(df):,} total samples\n",
        encoding="utf-8",
    )
    
    print(f"Basic statistics saved to: {output_dir}")

def plot_univariate_distributions(df, output_dir):
    """
    绘制单变量分布图，使用莫兰迪色系和更美观的布局
    """
    # 定义更深的莫兰迪色系
    morandi_palette = [
        '#788C99', '#5AB2C6', '#7BAF94', '#E59D8F', '#9B789B', 
        '#D37B7B', '#EBA954', '#86A9A6', '#C3B4AD', '#808080'
    ]
    
    # 数值列定义
    numeric_cols = ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)','elevation(m)', 
                   'PM2.5_station(µg/m³)', 'PM2.5_satellite(µg/m³)', 'PM2.5_diff(µg/m³)']
    
    # 创建子图
    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=numeric_cols,
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )

    # 为每个变量添加分布
    for i, col in enumerate(numeric_cols):
        row = (i // 3) + 1
        col_num = (i % 3) + 1
        
        # 计算直方图数据
        hist = np.histogram(df[col], bins=30, density=True)
        
        # 添加直方图
        fig.add_trace(go.Bar(
            x=hist[1][:-1],
            y=hist[0],
            name=col,
            marker_color=morandi_palette[i % len(morandi_palette)],
            opacity=0.7,
            showlegend=False
        ), row=row, col=col_num)
        
        # 计算并添加均值线
        mean_val = df[col].mean()
        fig.add_shape(
            type="line",
            x0=mean_val,
            x1=mean_val,
            y0=0,
            y1=hist[0].max(),
            line=dict(
                color=morandi_palette[i % len(morandi_palette)],
                width=2,
                dash="dash"
            ),
            row=row, col=col_num
        )
        
        # 计算并添加中位数线
        median_val = df[col].median()
        fig.add_shape(
            type="line",
            x0=median_val,
            x1=median_val,
            y0=0,
            y1=hist[0].max(),
            line=dict(
                color=morandi_palette[i % len(morandi_palette)],
                width=2,
                dash="dot"
            ),
            row=row, col=col_num
        )
        
        # 更新每个子图的x轴范围
        fig.update_xaxes(
            range=[df[col].min() - 0.1 * (df[col].max() - df[col].min()),
                  df[col].max() + 0.1 * (df[col].max() - df[col].min())],
            title_text=col,
            titlefont=dict(
                family="Arial",
                size=12,
                color="black"
            ),
            tickfont=dict(
                family="Arial",
                size=10
            ),
            gridcolor='lightgray',
            zerolinecolor='lightgray',
            row=row, col=col_num
        )
        
        # 更新每个子图的y轴
        fig.update_yaxes(
            title_text="Density",
            titlefont=dict(
                family="Arial",
                size=12,
                color="black"
            ),
            tickfont=dict(
                family="Arial",
                size=10
            ),
            gridcolor='lightgray',
            zerolinecolor='lightgray',
            row=row, col=col_num
        )

    # 更新布局
    fig.update_layout(
        title=dict(
            text="Distribution of Numeric Variables",
            font=dict(
                family="Arial",
                size=16,
                color="black"
            ),
            x=0.5,
            y=0.95
        ),
        width=1500,
        height=1200,
        paper_bgcolor='white',
        plot_bgcolor='white',
        showlegend=False
    )

    # 添加网格线
    for i in range(1, 10):
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray', row=(i-1)//3 + 1, col=(i-1)%3 + 1)
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray', row=(i-1)//3 + 1, col=(i-1)%3 + 1)

    # 保存为HTML文件
    fig.write_html(os.path.join(output_dir, "1_numeric_distributions.html"))
    
    print(f"Univariate distribution plots saved to: {output_dir}")

def plot_time_series_analysis(df, output_dir):
    """
    绘制时间序列分析图，保持原有样式并添加交互功能
    """
    # 定义莫兰迪色系
    morandi_palette = [
        '#A3C1E8', '#D8C0E8', '#B5E8D8', '#5A9BD5',
        '#F2E8A3', '#F8D5D5', '#D5E8C3', '#E8D5F8', '#F8D5E8'
    ]

    # 按年份和月份计算PM2.5平均值
    monthly_pm25 = df.groupby(['year', 'month'])['PM2.5_station(µg/m³)'].mean().reset_index()

    # 创建Plotly图表
    fig = go.Figure()

    # 定义不同年份的散点标志
    markers = ['circle', 'square', 'diamond', 'triangle-up', 'triangle-down', 'triangle-left', 'triangle-right']

    # 为每一年添加一条线
    for idx, year in enumerate(monthly_pm25['year'].unique()):
        subset = monthly_pm25[monthly_pm25['year'] == year]
        color = morandi_palette[idx % len(morandi_palette)]
        marker = markers[idx % len(markers)]

        # 添加面积图
        fig.add_trace(go.Scatter(
            x=subset['month'],
            y=subset['PM2.5_station(µg/m³)'],
            name=str(year),
            mode='lines+markers',
            line=dict(
                width=2,
                color=color
            ),
            marker=dict(
                size=8,
                symbol=marker,
                color=color,
                line=dict(
                    color='black',
                    width=0.5
                )
            ),
            fill='tonexty',
            fillcolor=color,
            opacity=0.4
        ))
    
    # 更新布局
    fig.update_layout(
        title=dict(
            text="Monthly PM2.5 Trends by Year",
            font=dict(
                family="Arial",
                size=18,
                color="black"
            ),
            x=0.5,
            y=0.95
        ),
        xaxis=dict(
            title="Month",
            titlefont=dict(
                family="Arial",
                size=16,
                color="black"
            ),
            ticktext=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
            tickvals=list(range(1, 13)),
            tickangle=45,
            tickfont=dict(
                family="Arial",
                size=14
            ),
            gridcolor='lightgray',
            zerolinecolor='lightgray'
        ),
        yaxis=dict(
            title="PM2.5 (µg/m³)",
            titlefont=dict(
                family="Arial",
                size=16,
                color="black"
            ),
            tickfont=dict(
                family="Arial",
                size=14
            ),
            gridcolor='lightgray',
            zerolinecolor='lightgray'
        ),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.05,
            font=dict(
                family="Arial",
                size=14
            )
        ),
        width=1400,
        height=700,
        paper_bgcolor='white',
        plot_bgcolor='white',
        hovermode="x unified"
    )

    # 添加网格线
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')

    # 计算并添加季度平均值线
    quarter_months = {
        'Q1': [1, 2, 3],
        'Q2': [4, 5, 6],
        'Q3': [7, 8, 9],
        'Q4': [10, 11, 12]
    }

    for idx, year in enumerate(monthly_pm25['year'].unique()):
        year_data = monthly_pm25[monthly_pm25['year'] == year]
        color = morandi_palette[idx % len(morandi_palette)]

        for quarter, months in quarter_months.items():
            quarter_avg = year_data[year_data['month'].isin(months)]['PM2.5_station(µg/m³)'].mean()
            start_month = months[0]
            end_month = months[-1]

            # 添加季度分隔线
            fig.add_shape(
                type="line",
                x0=start_month-0.5,
                x1=start_month-0.5,
                y0=0,
                y1=monthly_pm25['PM2.5_station(µg/m³)'].max(),
                line=dict(
                    color="black",
                    width=1,
                    dash="dash"
                )
            )

            # 添加季度平均值线
            fig.add_shape(
                type="line",
                x0=start_month - 0.5,
                x1=end_month + 0.5,
                y0=quarter_avg + 50,
                y1=quarter_avg + 50,
                line=dict(
                    color=color,
                    width=1.5,
                    dash="dash"
                )
            )

    # 保存为HTML文件
    fig.write_html(os.path.join(output_dir, "2_monthly_pm25_trend.html"))
    
    print(f"Time series analysis plots saved to: {output_dir}")

def plot_correlation_analysis(df, output_dir):
    """
    绘制相关性热力图，保持原有样式并添加交互功能
    """
    # 指定需要分析的数值列
    numeric_cols = ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)', 'elevation(m)',
                    'PM2.5_satellite(µg/m³)', 'PM2.5_diff(µg/m³)']

    # 计算相关性矩阵
    corr_matrix = df[numeric_cols].corr()

    # 创建Plotly热力图，使用与seaborn相同的配色方案
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale=[
            [0, 'rgb(0,0,255)'],  # 蓝色
            [0.5, 'rgb(255,255,255)'],  # 白色
            [1, 'rgb(255,0,0)']  # 红色
        ],
        zmin=-1,
        zmax=1,
        text=corr_matrix.round(2).values,
        texttemplate='%{text}',
        textfont=dict(
            family="Arial",
            size=14,
            color="black"
        ),
        hoverongaps=False
    ))

    # 更新布局，保持原有样式
    fig.update_layout(
        title=dict(
            text="Correlation Heatmap of Numeric Variables",
            font=dict(
                family="Arial",
                size=16,
                color="black"
            ),
            x=0.5,
            y=0.95
        ),
        width=1200,
        height=1000,
        xaxis=dict(
            tickangle=45,
            tickfont=dict(
                family="Arial",
                size=14
            ),
            gridcolor='white',
            zerolinecolor='white'
        ),
        yaxis=dict(
            tickfont=dict(
                family="Arial",
                size=14
            ),
            gridcolor='white',
            zerolinecolor='white'
        ),
        margin=dict(l=100, r=100, t=100, b=100),
        paper_bgcolor='white',
        plot_bgcolor='white'
    )

    # 添加网格线
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='white')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='white')

    # 保存为HTML文件
    fig.write_html(os.path.join(output_dir, "5_correlation_heatmap.html"))
    
    print(f"Correlation analysis heatmap saved to: {output_dir}")

def plot_model_performance(df, output_dir, metrics_dir):
    """
    绘制模型性能分析图，使用2013年1-6月数据，保持原有样式并添加交互功能
    """
    # 筛选2013年1-6月的数据
    df_filtered = df[(df['date'].dt.year == 2013) & (df['date'].dt.month <= 6)]
    
    pred_cols = ['pred_ensemble', 'pred_xgboost', 'pred_lightgbm', 'pred_random_forest', 'pred_deep_learning']
    model_names = ['Ensemble', 'XGBoost', 'LightGBM', 'Random Forest', 'Deep Learning']

    # 计算性能指标
    def calculate_metrics(true, pred):
        mse = np.mean((pred - true)**2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(pred - true))
        r2 = 1 - np.sum((true - pred)**2) / np.sum((true - true.mean())**2)
        return [mse, rmse, mae, r2]

    metrics = []
    for col in pred_cols:
        metrics.append(calculate_metrics(df_filtered['PM2.5_diff(µg/m³)'], df_filtered[col]))

    metrics_df = pd.DataFrame(metrics, columns=['MSE', 'RMSE', 'MAE', 'R²'], index=model_names)
    
    # 打印样本数和各指标
    print(f"\n样本数: {len(df_filtered)}")
    print("\n各模型性能指标:")
    print(metrics_df.round(4))
    
    # 保存指标到CSV
    metrics_df.round(4).to_csv(os.path.join(metrics_dir, "model_performance_metrics.csv"))

    # 创建南丁格尔玫瑰图
    fig = go.Figure()

    # 定义莫兰迪色系
    morandi_palette = [
        '#A3C1E8', '#D8C0E8', '#B5E8D8', '#5A9BD5',
        '#F2E8A3', '#F8D5D5', '#D5E8C3', '#E8D5F8', '#F8D5E8'
    ]

    # 为每个模型添加极坐标条形图
    for i, (model, row) in enumerate(metrics_df.iterrows()):
        # 对R²进行特殊处理，放大100倍使其更容易观察
        values = row.values.copy()
        values[3] = values[3] * 100  # R²放大100倍
        
        fig.add_trace(go.Barpolar(
            r=values,
            theta=['MSE', 'RMSE', 'MAE', 'R²'],
            name=model,
            marker_color=morandi_palette[i % len(morandi_palette)],
            marker_line_color='black',
            marker_line_width=1,
            opacity=0.7,
            hovertemplate="<b>%{theta}</b><br>" +
                         "值: %{r:.2f}" +
                         ("%" if "%{theta}" == "R²" else "") +
                         "<br><b>模型:</b> " + model +
                         "<extra></extra>"
        ))

    # 更新布局
    fig.update_layout(
        title=dict(
            text="Model Performance Metrics (Jan-Jun 2013)<br><sup>R² values are multiplied by 100 for better visualization</sup>",
            font=dict(
                family="Arial",
                size=16,
                color="black"
            ),
            x=0.5,
            y=0.95
        ),
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max(metrics_df['MSE'].max(), metrics_df['RMSE'].max(), metrics_df['MAE'].max(), metrics_df['R²'].max() * 100)],
                tickfont=dict(
                    family="Arial",
                    size=12
                ),
                gridcolor='lightgray'
            ),
            angularaxis=dict(
                tickfont=dict(
                    family="Arial",
                    size=12
                ),
                gridcolor='lightgray'
            ),
            bgcolor='white'
        ),
        width=1000,
        height=800,
        showlegend=True,
        legend=dict(
            font=dict(
                family="Arial",
                size=12
            ),
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.05
        ),
        paper_bgcolor='white'
    )

    # 保存为HTML文件
    fig.write_html(os.path.join(output_dir, "8_model_performance_radar.html"))

    print(f"Model performance plot saved to: {output_dir}")

def plot_weather_conditions_analysis(df, output_dir):
    """
    绘制天气条件分析图，使用2013年1-12月数据，分析PM2.5_satellite、U(m/s)和RH(%)对PM2.5_diff的影响
    """
    # 筛选2013年1-6月的数据
    df_filtered = df[(df['date'].dt.year == 2013) & (df['date'].dt.month <= 12)]

    # 创建散点图
    fig = go.Figure()

    # 添加散点
    fig.add_trace(go.Scatter(
        x=df_filtered['PM2.5_satellite(µg/m³)'],
        y=df_filtered['PM2.5_diff(µg/m³)'],
        mode='markers',
        marker=dict(
            size=df_filtered['RH(%)']/5,  # 使用湿度作为点的大小
            color=df_filtered['U(m/s)'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(
                title="Wind Speed (m/s)",
                titleside="right",
                titlefont=dict(
                    family="Arial",
                    size=14
                )
            ),
            opacity=0.6
        ),
        hovertemplate="<b>PM2.5 Difference:</b> %{y:.2f} µg/m³<br>" +
                     "<b>Satellite PM2.5:</b> %{x:.2f} µg/m³<br>" +
                     "<b>Wind Speed:</b> %{marker.color:.2f} m/s<br>" +
                     "<b>Relative Humidity:</b> " + (df_filtered['RH(%)'].round(2).astype(str) + " %") + "<br>" +
                     "<extra></extra>"
    ))

    # 更新布局
    fig.update_layout(
        title=dict(
            text="Impact of Satellite PM2.5, Wind Speed and Humidity on PM2.5 Difference (Jan-Dec 2013)",
            font=dict(
                family="Arial",
                size=16,
                color="black"
            ),
            x=0.5,
            y=0.95
        ),
        xaxis=dict(
            title="Satellite PM2.5 (µg/m³)",
            titlefont=dict(
                family="Arial",
                size=14,
                color="black"
            ),
            tickfont=dict(
                family="Arial",
                size=12
            ),
            gridcolor='lightgray',
            zerolinecolor='lightgray'
        ),
        yaxis=dict(
            title="PM2.5 Difference (µg/m³)",
            titlefont=dict(
                family="Arial",
                size=14,
                color="black"
            ),
            tickfont=dict(
                family="Arial",
                size=12
            ),
            gridcolor='lightgray',
            zerolinecolor='lightgray'
        ),
        width=1200,
        height=800,
        paper_bgcolor='white',
        plot_bgcolor='white',
        hovermode='closest'
    )

    # 添加网格线
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')

    # 保存为HTML文件
    fig.write_html(os.path.join(output_dir, "10_weather_pm25_relationship.html"))
    
    print(f"Weather conditions analysis plot saved to: {output_dir}")

def plot_prediction_comparison(df, output_dir):
    """
    绘制预测结果对比图，使用2013年1-6月数据，在一张图上展示所有预测结果
    """
    # 筛选2013年1-6月的数据
    df_filtered = df[(df['date'].dt.year == 2013) & (df['date'].dt.month <= 6)]
    
    # 预测列名和模型名称
    pred_cols = ['pred_ensemble', 'pred_xgboost', 'pred_lightgbm', 'pred_random_forest', 'pred_deep_learning']
    model_names = ['Ensemble', 'XGBoost', 'LightGBM', 'Random Forest', 'Deep Learning']

    # 定义莫兰迪色系
    morandi_palette = [
        '#788C99', '#5AB2C6', '#7BAF94', '#E59D8F', '#9B789B', 
        '#D37B7B', '#EBA954', '#86A9A6', '#C3B4AD', '#808080'
    ]

    # 创建图表
    fig = go.Figure()

    # 为每个模型添加散点图
    for i, (col, name) in enumerate(zip(pred_cols, model_names)):
        # 添加散点
        fig.add_trace(
            go.Scatter(
                x=df_filtered['PM2.5_diff(µg/m³)'],
                y=df_filtered[col],
                mode='markers',
                name=name,
                marker=dict(
                    color=morandi_palette[i % len(morandi_palette)],
                    opacity=0.3,
                    size=8
                )
            )
        )

        # 添加回归线
        z = np.polyfit(df_filtered['PM2.5_diff(µg/m³)'], df_filtered[col], 1)
        p = np.poly1d(z)
        x_range = np.linspace(df_filtered['PM2.5_diff(µg/m³)'].min(), df_filtered['PM2.5_diff(µg/m³)'].max(), 100)
        
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=p(x_range),
                mode='lines',
                name=f'{name} Trend',
                line=dict(
                    color=morandi_palette[i % len(morandi_palette)],
                    width=2
                )
            )
        )

    # 添加对角线
    max_val = max(df_filtered['PM2.5_diff(µg/m³)'].max(), df_filtered[pred_cols].max().max())
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(
                color='gray',
                width=1,
                dash='dash'
            )
        )
    )

    # 更新布局
    fig.update_layout(
        title=dict(
            text="Model Predictions vs Actual Values (Jan-Jun 2013)",
            font=dict(
                family="Arial",
                size=16,
                color="black"
            ),
            x=0.5,
            y=0.95
        ),
        xaxis=dict(
            title="Actual Values (PM2.5 Difference)",
            titlefont=dict(
                family="Arial",
                size=14,
                color="black"
            ),
            tickfont=dict(
                family="Arial",
                size=12
            ),
            gridcolor='lightgray',
            zerolinecolor='lightgray'
        ),
        yaxis=dict(
            title="Predicted Values",
            titlefont=dict(
                family="Arial",
                size=14,
                color="black"
            ),
            tickfont=dict(
                family="Arial",
                size=12
            ),
            gridcolor='lightgray',
            zerolinecolor='lightgray'
        ),
        width=1200,
        height=800,
        paper_bgcolor='white',
        plot_bgcolor='white',
        showlegend=True,
        legend=dict(
            font=dict(
                family="Arial",
                size=12
            ),
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.05
        )
    )

    # 添加网格线
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')

    # 保存为HTML文件
    fig.write_html(os.path.join(output_dir, "11_prediction_vs_actual.html"))
    
    print(f"Prediction comparison plots saved to: {output_dir}")

def plot_time_series_decomposition(df, output_dir):
    """
    绘制时间序列分解图，分析PM2.5_satellite和PM2.5_diff的时间序列分解
    """
    # 计算月度平均值
    monthly_avg_satellite = df.groupby(pd.to_datetime(df['date'])).agg({'PM2.5_satellite(µg/m³)':'mean'}).resample('M').mean()
    monthly_avg_diff = df.groupby(pd.to_datetime(df['date'])).agg({'PM2.5_diff(µg/m³)':'mean'}).resample('M').mean()
    
    # 进行时间序列分解
    result_satellite = seasonal_decompose(monthly_avg_satellite, model='additive', period=12)
    result_diff = seasonal_decompose(monthly_avg_diff, model='additive', period=12)

    # 创建子图
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=['PM2.5 satellite Time Series Decomposition', 'PM2.5 Difference Time Series Decomposition'],
        vertical_spacing=0.1,
        shared_xaxes=True
    )

    # 添加PM2.5_satellite的组件
    fig.add_trace(go.Scatter(
        x=monthly_avg_satellite.index,
        y=monthly_avg_satellite['PM2.5_satellite(µg/m³)'],
        mode='lines',
        name='Original (satellite)',
        line=dict(
            color='rgb(7,40,89)',
            width=2
        )
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=result_satellite.trend.index,
        y=result_satellite.trend,
        mode='lines',
        name='Trend (satellite)',
        line=dict(
            color='rgb(219,64,82)',
            width=2
        )
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=result_satellite.seasonal.index,
        y=result_satellite.seasonal,
        mode='lines',
        name='Seasonal (satellite)',
        line=dict(
            color='rgb(44,160,44)',
            width=2
        )
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=result_satellite.resid.index,
        y=result_satellite.resid,
        mode='lines',
        name='Residual (satellite)',
        line=dict(
            color='rgb(148,103,189)',
            width=2
        )
    ), row=1, col=1)

    # 添加PM2.5_diff的组件
    fig.add_trace(go.Scatter(
        x=monthly_avg_diff.index,
        y=monthly_avg_diff['PM2.5_diff(µg/m³)'],
        mode='lines',
        name='Original (Diff)',
        line=dict(
            color='rgb(7,40,89)',
            width=2
        )
    ), row=2, col=1)
    
    fig.add_trace(go.Scatter(
        x=result_diff.trend.index,
        y=result_diff.trend,
        mode='lines',
        name='Trend (Diff)',
        line=dict(
            color='rgb(219,64,82)',
            width=2
        )
    ), row=2, col=1)
    
    fig.add_trace(go.Scatter(
        x=result_diff.seasonal.index,
        y=result_diff.seasonal,
        mode='lines',
        name='Seasonal (Diff)',
        line=dict(
            color='rgb(44,160,44)',
            width=2
        )
    ), row=2, col=1)
    
    fig.add_trace(go.Scatter(
        x=result_diff.resid.index,
        y=result_diff.resid,
        mode='lines',
        name='Residual (Diff)',
        line=dict(
            color='rgb(148,103,189)',
            width=2
        )
    ), row=2, col=1)
    
    # 更新布局
    fig.update_layout(
        title=dict(
            text="Time Series Decomposition Analysis",
            font=dict(
                family="Arial",
                size=16,
                color="black"
            ),
            x=0.5,
            y=0.95
        ),
        height=1200,
        width=1200,
        paper_bgcolor='white',
        plot_bgcolor='white',
        showlegend=True,
        legend=dict(
            font=dict(
                family="Arial",
                size=12
            ),
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.05
        )
    )
    
    # 更新y轴标签
    fig.update_yaxes(
        title_text="PM2.5 satellite (µg/m³)",
        title_font=dict(
            family="Arial",
            size=14,
            color="black"
        ),
        row=1, col=1
    )
    
    fig.update_yaxes(
        title_text="PM2.5 Difference (µg/m³)",
        title_font=dict(
            family="Arial",
            size=14,
            color="black"
        ),
        row=2, col=1
    )
    
    # 更新x轴标签（只在底部子图显示）
    fig.update_xaxes(
        title_text="Date",
        title_font=dict(
            family="Arial",
            size=14,
            color="black"
        ),
        row=2, col=1
    )
    
    # 添加网格线
    for i in range(1, 3):
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray', row=i, col=1)
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray', row=i, col=1)
    
    # 保存为HTML文件
    fig.write_html(os.path.join(output_dir, "12_time_series_decomposition.html"))
    
    print(f"Time series decomposition plot saved to: {output_dir}")

def plot_3d_waterfall(df, output_dir):
    """
    绘制站点、时间和 PM2.5 差值的 3D 瀑布图。
    """
    # 按站点和年份计算PM2.5差值的平均值
    df_grouped = df.groupby(['id', pd.to_datetime(df['date']).dt.year])['PM2.5_diff(µg/m³)'].mean().reset_index()
    
    # 获取唯一的站点ID和年份
    stations = sorted(df_grouped['id'].unique())
    years = sorted(df_grouped['date'].unique())
    
    # 创建数据矩阵
    z_data = np.zeros((len(stations), len(years)))
    for i, station in enumerate(stations):
        station_data = df_grouped[df_grouped['id'] == station]
        for j, year in enumerate(years):
            year_data = station_data[station_data['date'] == year]
            if not year_data.empty:
                z_data[i, j] = year_data['PM2.5_diff(µg/m³)'].values[0]
    
    # 创建matplotlib图
    fig_mpl = plt.figure(figsize=(15, 10))
    ax = fig_mpl.add_subplot(111, projection='3d')
    
    # 创建坐标网格
    X, Y = np.meshgrid(range(len(years)), range(len(stations)))
    
    # 绘制折线面
    for i in range(len(stations)):
        # 绘制z值线（实际数据）
        ax.plot(Y[i], X[i], z_data[i], 
                color=plt.cm.viridis(i/len(stations)),
                linestyle='-', 
                linewidth=1, 
                marker='o', 
                markersize=3, 
                alpha=0.3,
                label=f'Station {stations[i]}')
        
        # 绘制0值线（与"地面"连接）
        ax.plot(Y[i], X[i], np.zeros_like(z_data[i]), 
                color='gray', 
                alpha=0.5)
        
        # 绘制有颜色的平面（填充z值与0值之间的区域）
        polygon = [
            [Y[i, 0], X[i, 0], 0],    # 左下
            [Y[i, -1], X[i, -1], 0],  # 右下
        ]
        for j in range(len(years)-1, -1, -1):
            polygon.append([Y[i, j], X[i, j], z_data[i, j]])
        
        ax.add_collection3d(Poly3DCollection([polygon], 
                                           color=plt.cm.viridis(i/len(stations)), 
                                           alpha=0.3))
        
        # 标注数值
        for k in range(0, len(years), len(years)//2):  # 每隔一半的时间点标注一次
            ax.text(Y[i, k]-0.05, X[i, k], z_data[i, k]+0.02, 
                   f'{z_data[i, k]:.2f}',
                   color='black', 
                   ha='center', 
                   size=7)
    
    # 设置坐标轴标签
    ax.set_xlabel('Station ID', labelpad=10)
    ax.set_ylabel('Year', labelpad=10)
    ax.set_zlabel('PM2.5 Difference (µg/m³)', labelpad=10)
    
    # 设置刻度标签
    ax.set_xticks(range(len(stations)))
    ax.set_xticklabels(stations)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels(years)
    
    # 设置标题
    plt.title('3D Waterfall Plot of PM2.5 Difference by Station and Year', 
              pad=20, 
              fontsize=12)
    
    # 添加网格
    ax.grid(True)
    
    # 添加图例
    ax.legend(bbox_to_anchor=(1.15, 1), loc='upper left')
    
    # 调整视角
    ax.view_init(elev=30, azim=45)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存matplotlib图片
    plt.savefig(os.path.join(output_dir, "13_3d_waterfall_plot.png"), 
                dpi=300, 
                bbox_inches='tight')
    
    plt.close(fig_mpl)
    print(f"3D waterfall plot saved to: {output_dir}")

def main():
    file_path = BACKEND_DIR / "results" / "frontend" / "data" / "final_predictions.csv"
    print("Loading and preprocessing data...")
    df = load_and_preprocess_data(file_path)
    
    print("Generating basic statistics...")
    generate_basic_statistics(df, METRICS_DIR)
    
    print("Generating univariate distribution plots...")
    plot_univariate_distributions(df, OUTPUT_DIR)
    
    print("Generating time series analysis plots...")
    plot_time_series_analysis(df, OUTPUT_DIR)
    
    print("Generating correlation analysis plots...")
    plot_correlation_analysis(df, OUTPUT_DIR)
    
    print("Generating model performance plots...")
    plot_model_performance(df, OUTPUT_DIR, METRICS_DIR)
    
    print("Generating weather conditions analysis plots...")
    plot_weather_conditions_analysis(df, OUTPUT_DIR)
    
    print("Generating prediction comparison plots...")
    plot_prediction_comparison(df, OUTPUT_DIR)
    
    print("Generating time series decomposition plot...")
    plot_time_series_decomposition(df, OUTPUT_DIR)
    
    print("Generating 3D waterfall plot...")
    plot_3d_waterfall(df, OUTPUT_DIR)
    
    print(f"All visualizations saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
