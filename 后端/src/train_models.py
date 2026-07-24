import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import warnings
import pickle
from scipy.stats import randint, uniform
import shap
from pathlib import Path

from model_architecture import EnhancedDeepModel, PM25Dataset

warnings.filterwarnings('ignore')

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BACKEND_DIR / "models"
EVALUATION_DIR = BACKEND_DIR / "results" / "training_evaluation"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameter configurations
PARAM_GRIDS = {
    'xgboost': {
        'n_estimators': randint(100, 500),
        'max_depth': randint(3, 8),
        'learning_rate': uniform(0.01, 0.3),
        'colsample_bytree': uniform(0.7, 0.3)
    },
    'lightgbm': {
        'num_leaves': randint(20, 100),
        'n_estimators': randint(100, 500),
        'learning_rate': uniform(0.01, 0.3),
        'feature_fraction': uniform(0.7, 0.3)
    },
    'random_forest': {
        'n_estimators': randint(100, 500),
        'max_depth': [None, 5, 10, 15],
        'min_samples_split': randint(2, 10),
        'max_features': ['sqrt', 'log2', 0.8]
    },
    'deep_learning': {
        'hidden_layers': [[128, 64, 32], [256, 128, 64], [64, 32, 16], [512, 256, 128, 64], [256, 128, 64, 32, 16]],
        'dropout_rate': uniform(0.1, 0.5),
        'learning_rate': uniform(0.0001, 0.01),
        'batch_size': [64, 128, 256],
        'activation': ['relu', 'elu', 'selu']
    }
}

def preprocess_data(data):

    data = data.rename(columns={
        'PM2.5_satellite(微克每立方米)': 'PM2.5_satellite(μg/m³)',
        'PM2.5_diff(微克每立方米)': 'PM2.5_diff(μg/m³)'
    })

    data['date'] = pd.to_datetime(data['date'], format='%Y-%m-%d')

    # Process added elevation feature and other features
    for column in ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)',
                 'PM2.5_satellite(μg/m³)', 'PM2.5_diff(μg/m³)', 'elevation']:
        # Handle missing values
        if data[column].isnull().sum() > 0:
            data[column].fillna(data[column].median(), inplace=True)  # Fill with median

        # Handle outliers (keep values within 99% percentile)
        lower = data[column].quantile(0.01)
        upper = data[column].quantile(0.99)
        data[column] = data[column].clip(lower=lower, upper=upper)

    return data

def train_dl_model_with_cv(X_train, y_train, X_val, y_val, param_grid):
    # Randomly select hyperparameters from the grid for optimization
    n_trials = 10
    best_val_rmse = float('inf')
    best_params = None
    best_model_state = None
    
    for _ in range(n_trials):
        # Randomly sample hyperparameters
        hidden_layers = param_grid['hidden_layers'][np.random.randint(0, len(param_grid['hidden_layers']))]
        dropout_rate = float(uniform.rvs(param_grid['dropout_rate'].a, param_grid['dropout_rate'].b))
        learning_rate = float(uniform.rvs(param_grid['learning_rate'].a, param_grid['learning_rate'].b))
        batch_size = param_grid['batch_size'][np.random.randint(0, len(param_grid['batch_size']))]
        activation = param_grid['activation'][np.random.randint(0, len(param_grid['activation']))]
        
        # Current hyperparameter set
        current_params = {
            'hidden_layers': hidden_layers,
            'dropout_rate': dropout_rate,
            'learning_rate': learning_rate,
            'batch_size': batch_size,
            'activation': activation
        }
        
        print(f"\nTrying DL params: {current_params}")
        
        train_dataset = PM25Dataset(X_train, y_train)
        val_dataset = PM25Dataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        model = EnhancedDeepModel(
            input_dim=X_train.shape[1],  
            hidden_layers=hidden_layers,
            dropout_rate=dropout_rate,
            activation=activation
        )
        
        # Use mixed precision training if available
        scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
        
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
        criterion = nn.HuberLoss()

        best_epoch_val_loss = float('inf')
        patience = 15
        patience_counter = 0
        
        for epoch in range(200):  # Increased max epochs
            # Training phase
            model.train()
            train_loss = 0
            for features, targets in train_loader:
                optimizer.zero_grad()
                
                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = model(features)
                        loss = criterion(outputs, targets)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(features)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()
                    
                train_loss += loss.item()

            # 添加训练损失打印
            avg_train_loss = train_loss / len(train_loader)
            print(f"Epoch {epoch+1:03d} | Train Loss: {avg_train_loss:.4f}", end=" | ")

            # Validation phase
            model.eval()
            val_loss = 0
            with torch.no_grad():
                val_preds = []
                val_targets = []
                for features, targets in val_loader:
                    outputs = model(features)
                    val_loss += criterion(outputs, targets).item()
                    val_preds.extend(outputs.numpy().flatten())
                    val_targets.extend(targets.numpy().flatten())

            avg_val_loss = val_loss / len(val_loader)
            val_rmse = np.sqrt(mean_squared_error(val_targets, val_preds))
            print(f"Val Loss: {avg_val_loss:.4f} | Val RMSE: {val_rmse:.4f}")
        
            val_rmse = np.sqrt(mean_squared_error(val_targets, val_preds))
            scheduler.step(val_loss)

            # Early stopping
            if val_loss < best_epoch_val_loss:
                best_epoch_val_loss = val_loss
                patience_counter = 0
                epoch_best_model = model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # Load best model from this trial
        model.load_state_dict(epoch_best_model)
        
        # Evaluate on validation set
        model.eval()
        with torch.no_grad():
            y_val_pred = model(torch.tensor(X_val, dtype=torch.float32)).numpy().flatten()
        
        current_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        
        # Update best model if this one is better
        if current_val_rmse < best_val_rmse:
            best_val_rmse = current_val_rmse
            best_params = current_params
            best_model_state = epoch_best_model
    
    # Create and train the final model with the best params
    print(f"\n🔧 Deep Learning model best parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    
    final_model = EnhancedDeepModel(
        input_dim=X_train.shape[1],
        hidden_layers=best_params['hidden_layers'],
        dropout_rate=best_params['dropout_rate'],
        activation=best_params['activation']
    )
    final_model.load_state_dict(best_model_state)
    
    # Evaluate final model
    final_model.eval()
    with torch.no_grad():
        y_train_pred = final_model(torch.tensor(X_train, dtype=torch.float32)).numpy().flatten()
        y_val_pred = final_model(torch.tensor(X_val, dtype=torch.float32)).numpy().flatten()

    evaluate_model(y_train, y_train_pred, 'Deep Learning Model', 'Training Set')
    evaluate_model(y_val, y_val_pred, 'Deep Learning Model', 'Validation Set')

    return final_model, best_params

def evaluate_model(y_true, y_pred, model_name, dataset_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n📊 {model_name} on {dataset_name} Performance:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")

    # Scatter plot of predicted vs actual values
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel('Actual PM2.5 Diff (μg/m³)')
    plt.ylabel('Predicted PM2.5 Diff (μg/m³)')
    plt.title(f'{model_name} {dataset_name} Prediction vs Actual Values')
    plt.tight_layout()
    plt.savefig(EVALUATION_DIR / f'pred_vs_true_{model_name}_{dataset_name}.png')
    plt.close()

    # Time series plot of predicted and actual values
    plt.figure(figsize=(12, 6))
    plt.plot(y_true, label='Actual Values', alpha=0.7)
    plt.plot(y_pred, label='Predicted Values', alpha=0.7, linestyle='--')
    plt.xlabel('Sample Index')
    plt.ylabel('PM2.5 Difference (μg/m³)')
    plt.title(f'{model_name} {dataset_name} Prediction Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(EVALUATION_DIR / f'timeseries_{model_name}_{dataset_name}.png')
    plt.close()

def optimize_model(model_name, X_train, y_train, X_val, y_val):
    if model_name == 'xgboost':
        model = xgb.XGBRegressor(tree_method='gpu_hist' if torch.cuda.is_available() else 'auto')
        search = RandomizedSearchCV(
            model, PARAM_GRIDS[model_name], n_iter=15, cv=3,
            scoring='neg_mean_squared_error', n_jobs=-1, random_state=42
        )
    elif model_name == 'lightgbm':
        model = lgb.LGBMRegressor(device='gpu' if torch.cuda.is_available() else 'cpu')
        search = RandomizedSearchCV(
            model, PARAM_GRIDS[model_name], n_iter=15, cv=3,
            scoring='neg_mean_squared_error', n_jobs=-1, random_state=42
        )
    elif model_name == 'random_forest':
        model = RandomForestRegressor(n_jobs=-1)
        search = RandomizedSearchCV(
            model, PARAM_GRIDS[model_name], n_iter=15, cv=3,
            scoring='neg_mean_squared_error', n_jobs=-1, random_state=42
        )

    search.fit(X_train, y_train)
    print(f"\n🔧 {model_name} Best Parameters:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")
    best_model = search.best_estimator_

    # Evaluate on training and validation sets
    y_train_pred = best_model.predict(X_train)
    y_val_pred = best_model.predict(X_val)
    evaluate_model(y_train, y_train_pred, model_name, 'Training Set')
    evaluate_model(y_val, y_val_pred, model_name, 'Validation Set')

    return best_model

# 修改特征重要性分析函数
def analyze_feature_importance(models, feature_names, X_sample):
    plt.figure(figsize=(18, 12))

    # 传统模型特征重要性分析
    for idx, (name, model) in enumerate(models.items()):
        if name == 'deep_learning':
            continue

        plt.subplot(2, 2, idx+1)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            continue

        indices = np.argsort(importances)[::-1]
        sorted_names = [feature_names[i] for i in indices]
        sns.barplot(x=importances[indices], y=sorted_names)
        plt.title(f'{name} Feature Importance')
        plt.xlabel('Importance Score')

    # 修改后的深度学习SHAP分析
    plt.subplot(2, 2, 4)
    dl_model = models['deep_learning']
    
    # 使用更小的样本集并确保输入维度正确
    background = X_sample[:100]  # 减少样本量
    test_samples = X_sample[100:200]  # 使用固定大小的样本
    
    # 创建新的前向传播函数处理维度问题
    def model_forward(x):
        with torch.no_grad():
            return dl_model(torch.tensor(x, dtype=torch.float32))
    
    explainer = shap.Explainer(
        model_forward, 
        shap.sample(background, 100),  # 使用更小的背景样本
        feature_names=feature_names
    )
    shap_values = explainer(shap.sample(test_samples, 50))
    shap.summary_plot(shap_values, test_samples, feature_names=feature_names, plot_type='bar', show=False)
    plt.title('Deep Learning SHAP Feature Importance (Sampled)')

    plt.tight_layout()
    plt.savefig(EVALUATION_DIR / 'feature_importance.png')
    plt.close()

def create_model_ensemble(X_train, y_train, X_val, y_val, features):
    trained_models = {}

    # Optimize and train base models
    for model_name in ['xgboost', 'lightgbm', 'random_forest']:
        print(f"\n🚀 Optimizing {model_name}...")
        model = optimize_model(model_name, X_train, y_train, X_val, y_val)
        trained_models[model_name] = model

    # Optimize deep learning model
    print("\n🧠 Optimizing Deep Learning Model...")
    dl_model, dl_params = train_dl_model_with_cv(X_train, y_train, X_val, y_val, PARAM_GRIDS['deep_learning'])
    trained_models['deep_learning'] = dl_model
    
    # Feature importance analysis
    print("\n📊 Performing Feature Importance Analysis...")
    analyze_feature_importance(trained_models, features, X_train)

    # Meta-model training
    meta_X = np.column_stack([
        m.predict(X_val) if not isinstance(m, nn.Module) else
        m(torch.tensor(X_val, dtype=torch.float32)).detach().numpy().flatten()
        for m in trained_models.values()
    ])
    meta_model = Ridge(alpha=0.5).fit(meta_X, y_val)

    # Evaluate meta-model
    y_meta_pred = meta_model.predict(meta_X)
    evaluate_model(y_val, y_meta_pred, 'Meta-Model', 'Validation Set')

    return {
        'base_models': trained_models,
        'meta_model': meta_model,
        'features': features,
        'dl_params': dl_params
    }

def main():
    # Data preparation
    data = pd.read_csv(BACKEND_DIR / "data" / "model_input.csv")
    data = preprocess_data(data)

    # 使用英文特征名称
    features = ['U(m/s)', 'V(m/s)', 'TEMP(K)', 'RH(%)', 'PSFC(Pa)',
              'PM2.5_satellite(μg/m³)', 'elevation']  # 修改特征名称
    target = 'PM2.5_diff(μg/m³)'  # 修改目标变量名称

    # Data split (8:1:1)
    X = data[features].values
    y = data[target].values
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # Feature standardization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Model training
    print("🔨 Starting ensemble model training...")
    ensemble = create_model_ensemble(X_train_scaled, y_train, X_val_scaled, y_val, features)

    # Generate predictions
    print("\n🔮 Generating prediction results...")
    test_data = pd.DataFrame(X_test, columns=features)
    test_data[target] = y_test

    # Predictions from each model
    base_preds = {}
    for name, model in ensemble['base_models'].items():
        if name == 'deep_learning':
            with torch.no_grad():
                tensor_X = torch.tensor(X_test_scaled, dtype=torch.float32)
                preds = model(tensor_X).numpy().flatten()
        else:
            preds = model.predict(X_test_scaled)
        test_data[f'pred_{name}'] = preds
        base_preds[name] = preds

    # Ensemble prediction
    meta_X = np.column_stack(list(base_preds.values()))
    test_data['pred_ensemble'] = ensemble['meta_model'].predict(meta_X)

    # Save results
    test_data.to_csv(EVALUATION_DIR / 'test_predictions.csv', index=False)
    print("\n✅ Test predictions saved to results/training_evaluation/test_predictions.csv")

    # Final evaluation of all models on test set
    print("\n💯 Final Model Evaluation:")
    for name, model in ensemble['base_models'].items():
        if name == 'deep_learning':
            with torch.no_grad():
                tensor_X = torch.tensor(X_test_scaled, dtype=torch.float32)
                preds = model(tensor_X).numpy().flatten()
        else:
            preds = model.predict(X_test_scaled)

        evaluate_model(y_test, preds, name, 'Test Set')

    # Evaluate ensemble model
    evaluate_model(y_test, test_data['pred_ensemble'].values, 'Ensemble Model', 'Test Set')

    # Save scaler
    with open(MODEL_DIR / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    # Save base models
    base_models = ensemble['base_models']
    for name, model in base_models.items():
        if name == 'deep_learning':
            torch.save({
                'model_state': model.state_dict(),
                'input_dim': X_train_scaled.shape[1],
                'hidden_layers': ensemble['dl_params']['hidden_layers'],
                'dropout_rate': ensemble['dl_params']['dropout_rate'],
                'activation': ensemble['dl_params']['activation']
            }, MODEL_DIR / 'dl_model.pth')
        else:
            with open(MODEL_DIR / f'{name}_model.pkl', 'wb') as f:
                pickle.dump(model, f)
        print(f"✅ {name} model saved")

    # Save meta-model
    with open(MODEL_DIR / 'meta_model.pkl', 'wb') as f:
        pickle.dump(ensemble['meta_model'], f)
    print(f"✅ meta_model saved")

if __name__ == "__main__":
    main()
